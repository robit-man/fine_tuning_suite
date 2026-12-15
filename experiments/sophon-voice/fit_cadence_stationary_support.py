"""Calibrate steady speech support for a cadence replay on disjoint readers and scripts."""

from argparse import ArgumentParser
import os
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, write_json
from fit_emitted_pause_boundary import PEAK_LIMIT_DB, RATE, RMS_LIMIT_DB, read_pcm
from fit_native_cadence_mask import CALIBRATION_FALSE_RATE, MAX_FALSE_RATE, classify, features
from render_cadence_voiced_interiors import GRADED, HOP, MAX_EXTRA, MEL_HOP, MIN_REGION, distribute
from score_native_cadence_mask import key


BOUNDARY_SECONDS = .020
AGREEMENT_SECONDS = .040
CALIBRATION_QUANTILES = np.linspace(.05, 1., 20)


def local_change(mel):
    """Measure the largest short-range change in spectral shape or level at each mel frame."""
    powers = np.logaddexp.reduce((2. * mel).reshape(16, 5, -1), axis=1)
    level = np.logaddexp.reduce(powers, axis=0)
    distribution = np.exp(.5 * (powers - level))
    shape = np.sqrt(.5 * np.square(np.diff(distribution, axis=1)).sum(axis=0))
    loudness = np.abs(np.diff(level)) / (4. * np.log(10.))
    changes = np.maximum(shape, loudness)
    return np.maximum(np.r_[np.inf, changes], np.r_[changes, np.inf])


def eligible_levels(pcm, mel, weights):
    """Use audio above both absolute quiet limits and the learned speech mask."""
    blocks = pcm.reshape(-1, MEL_HOP).astype(np.float64) / 32768.
    power = blocks ** 2
    rms = 10. * np.log10(np.mean(power, axis=1).clip(1e-12))
    peak = 10. * np.log10(np.max(power, axis=1).clip(1e-12))
    active = (rms > RMS_LIMIT_DB) & (peak > PEAK_LIMIT_DB) & (weights > 0.)
    return local_change(mel), active


def selection(change, active, threshold):
    stable = (change <= threshold) & active
    # The samples around a moving boundary do not receive an edit, even within an active word.
    stable &= np.r_[False, stable[:-1]] & np.r_[stable[1:], False]
    return stable


def intervals(stable, baseline):
    edges = np.flatnonzero(np.diff(np.r_[False, stable, False])) * MEL_HOP
    additions = [(int(left), int(right)) for left, right in edges.reshape(-1, 2) if right - left >= MIN_REGION]
    merged = []
    for left, right in sorted([*baseline, *additions]):
        if merged and merged[-1][1] >= left:
            merged[-1] = merged[-1][0], max(merged[-1][1], right)
        else:
            merged.append((left, right))
    return merged


def boundary_mask(spans, count):
    times = (np.arange(count) + .5) * MEL_HOP / RATE
    protected = np.zeros(count, dtype=bool)
    for span in spans.values():
        for name, column in (("start_s", 0), ("end_s", 1)):
            ctc, whisper = span["ctc"][name], span["whisper"][column]
            if abs(ctc - whisper) <= AGREEMENT_SECONDS:
                protected |= (times >= min(ctc, whisper) - BOUNDARY_SECONDS) & (times < max(ctc, whisper) + BOUNDARY_SECONDS)
    return protected


def masked_regions(row, frames):
    """Constrain both periodic and steady regions with a provided source-clock mask."""
    clock_ratio = MEL_HOP // HOP
    periodic = np.zeros(len(row["active"]) * clock_ratio, dtype=bool)
    for left, right in row["baseline"]:
        periodic[left // HOP:right // HOP] = True
    steady = selection(row["change"], row["active"], float("inf"))
    eligible = (periodic | steady.repeat(clock_ratio)) & frames.repeat(clock_ratio)
    edges = np.flatnonzero(np.diff(np.r_[False, eligible, False])) * HOP
    return [(int(left), int(right)) for left, right in edges.reshape(-1, 2) if right - left >= MIN_REGION]


def measure(rows, threshold, *, protected_by=None):
    results = []
    for row in rows:
        ranges = (intervals(selection(row["change"], row["active"], threshold), row["baseline"])
                  if protected_by is None else masked_regions(row, protected_by(row)))
        chosen = np.zeros(len(row["weights"]), dtype=bool)
        for left, right in ranges:
            chosen[left:right] = True
        frame_use = chosen.reshape(-1, MEL_HOP).any(axis=1)
        results.append({"id": row["id"], "protected_frames": int(row["protected"].sum()),
                        "protected_frames_touched": int((frame_use & row["protected"]).sum()),
                        "usable_samples": int(chosen.sum()),
                        "placed_extra_samples": {grade: int(distribute(ranges, row["weights"], target).sum())
                                                 for grade, target in row["requested"].items()}})
    protected = sum(row["protected_frames"] for row in results)
    touched = sum(row["protected_frames_touched"] for row in results)
    accuracy = {grade: sum(output["placed_extra_samples"][grade] == row["requested"][grade]
                           for row, output in zip(rows, results, strict=True)) for grade in GRADED}
    return {"cases": len(rows), "protected_frames": protected, "protected_frames_touched": touched,
            "false_action_rate": touched / protected if protected else None, "exact_duration_cases": accuracy,
            "placed_extra_samples": {grade: sum(row["placed_extra_samples"][grade] for row in results) for grade in GRADED},
            "rows": results}


def calibrate(rows):
    samples = np.concatenate([row["change"][row["active"] & np.isfinite(row["change"])] for row in rows])
    by_reader = [[row for row in rows if row["actor"] == actor] for actor in sorted({row["actor"] for row in rows})]
    chosen = None
    for threshold in np.quantile(samples, CALIBRATION_QUANTILES):
        measured = [measure(group, threshold) for group in by_reader]
        if not all(result["false_action_rate"] is not None and result["false_action_rate"] <= MAX_FALSE_RATE for result in measured):
            break
        chosen = float(threshold)
    return chosen


def boundary_profile(rows):
    data = np.concatenate([row["data"][row["known"]] for row in rows])
    labels = np.concatenate([row["protected"][row["known"]] for row in rows])
    if set(labels) != {False, True}:
        return None
    center, scale = data.mean(axis=0), data.std(axis=0).clip(.15)
    trained = LogisticRegression(C=.2, class_weight="balanced", solver="lbfgs", max_iter=450)
    trained.fit((data - center) / scale, labels)
    return {"center": center.tolist(), "scale": scale.tolist(), "weights": trained.coef_[0].tolist(),
            "intercept": float(trained.intercept_[0])}


def learned_partition(rows, calibration):
    """Fit a boundary readout and select a cutoff using the requested calibration split."""
    profile = boundary_profile(rows)
    if profile is None:
        return None
    groups = [[row for row in rows if row["actor"] == actor] for actor in sorted({row["actor"] for row in rows})]
    scores = {}
    for group in groups:
        if calibration != "in-sample":
            scripts = {row["script_sha256"] for row in group}
            split = [row for row in rows if row["actor"] != group[0]["actor"] and row["script_sha256"] not in scripts]
            local = boundary_profile(split) if split else None
            if local is None:
                return None
        else:
            local = profile
        scores.update({row["id"]: boundary_logits(row["data"], local) for row in group})
    limit = CALIBRATION_FALSE_RATE if calibration == "nested-reader" else MAX_FALSE_RATE
    thresholds = np.quantile(np.concatenate(list(scores.values())), CALIBRATION_QUANTILES)
    safe = None
    for threshold in thresholds:
        measured = [measure(group, None, protected_by=lambda row: scores[row["id"]] < threshold) for group in groups]
        if not all(result["false_action_rate"] is not None and result["false_action_rate"] <= limit for result in measured):
            break
        safe = float(threshold)
    return None if safe is None else {**profile, "threshold": safe}


def boundary_logits(values, profile):
    return ((values - profile["center"]) / profile["scale"]) @ profile["weights"] + profile["intercept"]


def boundary_features(mel, weights, change):
    return np.column_stack((features(mel, "reader-calibrated"), weights, np.minimum(change, 2.)))


def fit(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Use an explicit CPU scope for cadence support fitting")
    replay = read_pinned(args.replay, args.replay_sha256)
    baseline = read_pinned(args.baseline, args.baseline_sha256)
    mask = read_pinned(args.mask, replay["mask_fit_sha256"])
    mels = read_pinned(args.anchors / "mels/summary.json", mask["mel_sha256"])
    ctc = read_pinned(args.ctc, args.ctc_sha256)
    whisper = read_pinned(args.whisper, args.whisper_sha256)
    stock = {row["id"]: row for row in mels["rows"]}
    prior = {row["id"]: row for row in baseline["rows"]}
    by_ctc = {row["parent"]: row for row in ctc["rows"]}
    by_whisper = {row["id"]: row for row in whisper["rows"]}
    if (baseline["reference_render_sha256"] != args.replay_sha256 or replay["cases"] != len(replay["rows"])
            or len(prior) != replay["cases"] or len(by_ctc) != len(ctc["rows"]) or len(by_whisper) != len(whisper["rows"])
            or ctc["device"] != "cpu" or whisper["device"] != "cpu" or whisper["temperature_fallback"]):
        raise ValueError("Use all exact stock clips and both original word clocks from the sealed fitting replay")
    rows = []
    for case in replay["rows"]:
        original = case["arms"]["stock"]
        ident = key(case, "stock")
        anchor = stock[case["anchor"]]
        wav = args.replay.parent / original["file"]
        mel_path = args.anchors / "mels" / anchor["mel"]
        ctc_row, whisper_row = by_ctc[ident], by_whisper[ident]
        if (original["sha256"] != ctc_row["hash"] or original["sha256"] != whisper_row["input_sha256"]
                or original["sha256"] != anchor["waveform_sha256"] or digest(wav) != original["sha256"]
                or digest(mel_path) != anchor["mel_sha256"]):
            raise ValueError("The paired word clocks must describe the exact original PCM")
        pcm = read_pcm(wav)
        mel = np.load(mel_path, allow_pickle=False).astype(np.float64)
        weight = classify(mel, mask["profile"])
        change, active = eligible_levels(pcm, mel, weight)
        spans = supported_words(case["text"], ctc_row, whisper_row)
        protected = boundary_mask(spans, len(weight))
        times = (np.arange(len(weight)) + .5) * MEL_HOP / RATE
        interiors = np.zeros(len(weight), dtype=bool)
        for span in spans.values():
            interiors |= (times >= span["start_s"] + AGREEMENT_SECONDS) & (times < span["end_s"] - AGREEMENT_SECONDS)
        baseline_ranges = [tuple(e["source"]) for e in prior[case["id"]]["arms"]["150"]["edit_map"]]
        requested = {grade: case["arms"][grade]["samples"] - len(pcm) for grade in GRADED}
        rows.append({**case, "change": change, "active": active, "weights": weight.repeat(MEL_HOP),
                     "baseline": baseline_ranges, "protected": protected, "known": protected | interiors,
                     "data": boundary_features(mel, weight, change),
                     "requested": requested})
        print(f"Cadence stationary support {len(rows)}/{replay['cases']} {case['id']}", flush=True)
    folds = {}
    for actor in sorted({row["actor"] for row in rows}):
        held = [row for row in rows if row["actor"] == actor]
        scripts = {row["script_sha256"] for row in held}
        training = [row for row in rows if row["actor"] != actor and row["script_sha256"] not in scripts]
        threshold = calibrate(training)
        before = measure(held, -np.inf)
        after = measure(held, threshold) if threshold is not None else None
        protected_reference = measure(held, None, protected_by=lambda row: ~row["protected"])
        profile = learned_partition(training, args.calibration)
        predicted = measure(held, None, protected_by=lambda row: boundary_logits(row["data"], profile) < profile["threshold"]) if profile else None
        passed = (predicted is not None and predicted["false_action_rate"] is not None and predicted["false_action_rate"] <= MAX_FALSE_RATE
                  and all(predicted["placed_extra_samples"][grade] > before["placed_extra_samples"][grade] for grade in GRADED))
        folds[actor] = {"training_cases": len(training), "held_cases": len(held), "threshold": threshold,
                        "baseline": before, "stationary": after, "known_boundary_reference": protected_reference,
                        "learned_boundary": predicted, "learned_threshold": profile["threshold"] if profile else None,
                        "passed": passed}
        print(f"Cadence stationary fold {actor} {'pass' if passed else 'miss'}", flush=True)
    profile = learned_partition(rows, args.calibration) if all(fold["passed"] for fold in folds.values()) else None
    write_json(args.out, {"scope": "Cadence capacity and matched boundary protection on fitting stock audio",
                          "replay_sha256": args.replay_sha256, "baseline_sha256": args.baseline_sha256,
                          "clock_sha256": {"ctc": args.ctc_sha256, "whisper": args.whisper_sha256},
                          "local_expansion_cap": MAX_EXTRA, "cases": len(rows), "folds": folds,
                          "calibration": args.calibration,
                          "passed": profile is not None, "profile": profile})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("replay", "baseline", "mask", "anchors", "ctc", "whisper", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("replay", "baseline", "ctc", "whisper"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--calibration", choices=("in-sample", "nested-reader", "nested-gate"), default="in-sample")
    fit(parser.parse_args())
