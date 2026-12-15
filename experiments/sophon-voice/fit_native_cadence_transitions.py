"""Learn which adjacent native mel frames straddle a voicing transition."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

from audit_native_cadence_pitch import measure
from audit_opening_breath import digest, read_pinned, write_json
from fit_native_cadence_mask import features


VARIANT = "reader-calibrated"


def adjacent_features(mel):
    frames = features(mel, VARIANT)
    before, after = frames[:-1], frames[1:]
    return np.column_stack((after, after - before))


def transition_mask(mel, profile):
    values = adjacent_features(mel)
    logits = (((values - profile["center"]) / profile["scale"]) * profile["coefficients"]).sum(axis=1) + profile["intercept"]
    return np.r_[False, logits >= 0.]


def capture(task):
    row, anchor, pcm_dir, mel_dir = task
    take = row["arms"]["stock"]
    mel_file = mel_dir / anchor["mel"]
    if take["sha256"] != anchor["waveform_sha256"] or digest(mel_file) != anchor["mel_sha256"]:
        raise ValueError("Voicing transition targets need the matching original stock PCM and mel")
    mel = np.load(mel_file, allow_pickle=False).astype(np.float64)
    _, sampled = measure(pcm_dir / take["file"], take)
    voiced = sampled[1::2]
    if len(voiced) != mel.shape[-1]:
        raise ValueError("The independent stock voicing clock must cover every native mel frame")
    data = adjacent_features(mel)
    flux = np.linalg.norm(np.diff(mel, axis=1), axis=0)
    return {"actor": row["actor"], "script": row["script_sha256"], "mel": mel, "data": data,
            "truth": voiced[:-1] != voiced[1:], "flux": flux}


def train(rows):
    data = np.concatenate([row["data"] for row in rows])
    truth = np.concatenate([row["truth"] for row in rows])
    if not truth.any() or truth.all():
        raise ValueError("A fitting split needs both stable and changing original voicing")
    center, scale = data.mean(axis=0), data.std(axis=0).clip(.15)
    model = LogisticRegression(C=.2, max_iter=300, class_weight="balanced", solver="lbfgs")
    model.fit((data - center) / scale, truth)
    return {"center": center.tolist(), "scale": scale.tolist(), "coefficients": model.coef_[0].tolist(),
            "intercept": float(model.intercept_[0])}


def score(rows, profile):
    truth = np.concatenate([row["truth"] for row in rows])
    if not truth.any() or truth.all():
        raise ValueError("An omitted reader needs both stable and changing original voicing")
    values = np.concatenate([row["data"] for row in rows])
    logits = (((values - profile["center"]) / profile["scale"]) * profile["coefficients"]).sum(axis=1) + profile["intercept"]
    predicted = logits >= 0.
    flux = np.concatenate([row["flux"] for row in rows])
    return {"boundaries": int(len(truth)), "transitions": int(truth.sum()),
            "transition_recall": float(predicted[truth].mean()), "stable_false_action_rate": float(predicted[~truth].mean()),
            "average_precision": float(average_precision_score(truth, logits)),
            "spectral_flux_average_precision": float(average_precision_score(truth, flux))}


def fit(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not 1 <= args.workers <= 4:
        raise ValueError("Use an explicit bounded CPU scope for transition fitting")
    reference = read_pinned(args.render, args.render_sha256)
    mask = read_pinned(args.mask, reference["mask_fit_sha256"])
    anchors = read_pinned(args.anchors / "mels/summary.json", mask["mel_sha256"])
    original = {row["id"]: row for row in anchors["rows"]}
    cases = {row["id"]: row for row in reference["rows"]}
    if (not mask["passed"] or len(cases) != len(reference["rows"]) or len(cases) != reference["cases"]
            or cases.keys() != {row["id"] for row in mask["cases"]}):
        raise ValueError("Transition fitting uses the entire registered cadence fitting cohort")
    tasks = ((row, original[row["anchor"]], args.render.parent, args.anchors / "mels") for row in cases.values())
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for observation in workers.map(capture, tasks):
            rows.append(observation)
            print(f"Cadence transition labels {len(rows)}/{len(cases)}", flush=True)
    folds = {}
    for actor in sorted({row["actor"] for row in rows}):
        held = [row for row in rows if row["actor"] == actor]
        excluded = {row["script"] for row in held}
        training = [row for row in rows if row["actor"] != actor and row["script"] not in excluded]
        folds[actor] = score(held, train(training)) | {"fit_cases": len(training), "omitted_cases": len(held)}
    passed = all(row["average_precision"] > row["spectral_flux_average_precision"] for row in folds.values())
    write_json(args.out, {"render_sha256": args.render_sha256, "mask_fit_sha256": reference["mask_fit_sha256"],
                          "timing_fit_sha256": reference["timing_fit_sha256"], "voice_sha256": reference["voice_sha256"],
                          "cases": len(rows), "folds": folds, "passed": passed, "profile": train(rows) if passed else None})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("render", "mask", "anchors", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--render-sha256", required=True)
    parser.add_argument("--workers", type=int, default=3)
    fit(parser.parse_args())
