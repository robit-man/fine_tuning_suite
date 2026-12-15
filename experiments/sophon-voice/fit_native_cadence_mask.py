"""Fit a causal native speech mask for learned word-duration control."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from audit_opening_breath import digest, read_pinned, words, write_json
from prepare_talker_word_alignment import anchors_on_reference


HOP_S = .020
MIN_POSTERIOR = .70
CONTEXT = (1, 3, 6)
CALIBRATION_FALSE_RATE = .05
MAX_FALSE_RATE = .10
MIN_RECALL = .65


def features(mel, variant="coarse"):
    """Coarse log energies and their changes from already available frames."""
    if mel.ndim != 2 or mel.shape[0] != 80 or not mel.shape[1] or not np.isfinite(mel).all():
        raise ValueError("Expected finite native 80-channel log mels")
    energy = np.logaddexp.reduce(2. * mel, axis=0) / 2.
    coarse = np.logaddexp.reduce((2. * mel).reshape(8, 10, -1), axis=1) / 2. - energy
    present = np.column_stack((energy, coarse.T))
    frames = np.arange(len(present))
    history = (present, *(present - present[np.maximum(0, frames - lag)] for lag in CONTEXT))
    if variant == "coarse":
        return np.column_stack(history)
    if variant != "reader-calibrated":
        raise ValueError("Unknown native speech mask feature set")
    bands = np.logaddexp.reduce((2. * mel).reshape(16, 5, -1), axis=1).T / 2. - energy[:, None]
    return np.column_stack((*history, bands, bands - bands[np.maximum(0, frames - 2)]))


def classify(mel, profile):
    if "agreement" in profile:
        first, second = profile["agreement"]
        first_weight, second_weight = classify(mel, first), classify(mel, second)
        return np.minimum(first_weight, second_weight)
    values = (features(mel, profile["variant"]) - profile["center"]) / profile["scale"]
    # Summation over features keeps each frame independent of the matrix packet size.
    logits = (values * profile["coefficients"]).sum(axis=-1) + profile["intercept"]
    return np.clip((logits - profile["threshold"]) / profile["ramp_logits"], 0., 1.)


def labels(reference, clock, count):
    anchors = anchors_on_reference(reference, clock)
    times = (np.arange(count) + .5) * HOP_S
    positive, near = np.zeros(count, dtype=bool), np.zeros(count, dtype=bool)
    for word in anchors.values():
        start, stop = word["start_s"], word["end_s"]
        near |= (times >= start - .04) & (times < stop + .04)
        if word["posterior_mean"] >= MIN_POSTERIOR:
            positive |= (times >= start + .02) & (times < stop - .02)
    supported = np.full(count, -1, dtype=np.int8)
    # Incomplete hypotheses never provide negative evidence about an omitted word.
    if words(clock["decoded"]) == list(reference) and len(anchors) == len(reference):
        supported[~near] = 0
    supported[positive] = 1
    return supported


def train(rows, variant, *, calibration_by_reader=False):
    values = np.concatenate([row["data"][row["labels"] >= 0] for row in rows])
    truth = np.concatenate([row["labels"][row["labels"] >= 0] for row in rows])
    if set(truth) != {0, 1}:
        raise ValueError("The calibration script group must contain both speech and protected frames")
    center, scale = values.mean(0), values.std(0).clip(.15)
    model = LogisticRegression(C=.2, max_iter=450, class_weight="balanced", solver="lbfgs")
    inputs = (values - center) / scale
    model.fit(inputs, truth)
    score = model.decision_function(inputs)
    threshold = np.quantile(score[truth == 0], 1. - CALIBRATION_FALSE_RATE, method="higher")
    if calibration_by_reader:
        readers = defaultdict(list)
        for row in rows:
            protected = row["data"][row["labels"] == 0]
            if len(protected):
                readers[row["actor"]].extend(model.decision_function((protected - center) / scale))
        threshold = max(np.quantile(values, 1. - CALIBRATION_FALSE_RATE, method="higher") for values in readers.values())
    return {"center": center.tolist(), "scale": scale.tolist(), "coefficients": model.coef_[0].tolist(),
            "intercept": float(model.intercept_[0]), "threshold": float(threshold), "ramp_logits": .65, "variant": variant}


def score(rows, profile):
    activated, expected = [], []
    for row in rows:
        valid = row["labels"] >= 0
        activated.append(classify(row["mel"], profile)[valid] > 0.)
        expected.append(row["labels"][valid])
    active, truth = np.concatenate(activated), np.concatenate(expected)
    if set(truth) != {0, 1}:
        raise ValueError("Held scripts need both speech and protected frame evidence")
    recall, false = float(active[truth == 1].mean()), float(active[truth == 0].mean())
    return {"recall": recall, "protected_false_action_rate": false, "speech_frames": int((truth == 1).sum()),
            "protected_frames": int((truth == 0).sum()), "passed": recall >= MIN_RECALL and false <= MAX_FALSE_RATE}


def run(args):
    fixed = read_pinned(args.source / "registration.json", args.registration_sha256)
    if fixed["mel_summary_sha256"] != args.mel_sha256:
        raise ValueError("The mel clock differs from the original fixed-frame capture")
    mels = read_pinned(args.anchors / "mels/summary.json", args.mel_sha256)
    clock = read_pinned(args.ctc, args.ctc_sha256)
    timing = read_pinned(args.timing, args.timing_sha256)
    if (clock["input_sha256"] != fixed["ctc_input_sha256"] or clock["device"] != "cpu"
            or clock["aligner_sha256"] != args.aligner_sha256 or timing["registration_sha256"] != args.registration_sha256
            or timing["ctc_sha256"] != args.ctc_sha256 or mels["fit_evidence_sha256"] != fixed["fit_evidence_sha256"]):
        raise ValueError("Use the same fitting and timing receipts from the independent word clocks")
    frames = {row["id"]: row for row in mels["rows"]}
    clocks = {row["parent"]: row for row in clock["rows"]}
    catalog = {entry["parent"]: entry for entry in read_pinned(args.source / "ctc-input.json", fixed["ctc_input_sha256"])["review"]}
    if clocks.keys() != catalog.keys() or len(clocks) != len(clock["rows"]):
        raise ValueError("The training word clock must account for all registered waveforms")
    native = defaultdict(list)
    for row in fixed["pairs"]:
        native[row["anchor"]].append(row)
    rows = []
    for key, matches in native.items():
        pair = matches[0]
        mel, row = frames[key], clocks[pair["native"]]
        if (mel["waveform_sha256"] != row["hash"] or len({item["actor"] for item in matches}) != 1
                or len({item["script_sha256"] for item in matches}) != 1):
            raise ValueError("The fixed mel and word clock differ on a training script")
        path = args.anchors / "mels" / mel["mel"]
        if digest(path) != mel["mel_sha256"]:
            raise ValueError("An original native mel changed")
        original = np.load(path, allow_pickle=False).astype(np.float64)
        data = features(original, args.variant)
        truth = labels(words(catalog[pair["native"]]["annotation"]), row, len(data))
        rows.append({**pair, "data": data, "labels": truth, "mel": original})
    folds = {}
    for actor in fixed["voices"]:
        held = [row for row in rows if row["actor"] == actor]
        excluded = {row["script_sha256"] for row in held}
        fit = [row for row in rows if row["actor"] != actor and row["script_sha256"] not in excluded]
        folds[actor] = score(held, train(fit, args.variant, calibration_by_reader=args.variant == "reader-calibrated")) | {
            "fitting_anchors": len(fit), "held_anchors": len(held)}
    passed = all(row["passed"] for row in folds.values())
    profile = train(rows, args.variant, calibration_by_reader=args.variant == "reader-calibrated") if passed else None
    cases = [row for row in fixed["pairs"] if row["style"] in timing["styles"] and timing["styles"][row["style"]]["fit_passed"]]
    write_json(args.out, {"registration_sha256": args.registration_sha256, "ctc_sha256": args.ctc_sha256,
                          "timing_sha256": args.timing_sha256, "mel_sha256": args.mel_sha256,
                          "source_evidence_sha256": fixed["fit_evidence_sha256"],
                          "folds": folds, "passed": passed, "profile": profile, "cases": cases, "variant": args.variant,
                          "training_anchors": len(rows), "maximum_false_rate": MAX_FALSE_RATE,
                          "minimum_speech_recall": MIN_RECALL})


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("source", "ctc", "timing", "anchors", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("registration", "ctc", "aligner", "timing", "mel"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--variant", choices=("coarse", "reader-calibrated"), default="coarse")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
