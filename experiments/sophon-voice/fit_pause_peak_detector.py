"""Fit gap selection to cover energetic pause peaks while protecting word boundaries."""

import os
from argparse import ArgumentParser
from pathlib import Path

import fit_pause_cursor as cursor
import fit_pause_phase as phase
import fit_pause_window as window
import numpy as np
from audit_opening_breath import digest, read_pinned, write_json
from audit_pause_context import energy, read_clip
from audit_pause_events import distance
from fit_pause_context import evidence, reference
from sklearn.ensemble import ExtraTreesClassifier


def target_importance(masks, levels):
    """Emphasize a site's high-energy frames and its nearest non-gap negatives."""
    weights = phase.importance(masks)
    peaks = []
    for utterance in np.unique(masks["utterance"]):
        indices = np.flatnonzero(masks["utterance"] == utterance)
        supported = masks["gap"][indices]
        near = (distance(supported) <= 4) & ~supported
        weights[indices[near]] *= 2
        eligible = indices[masks["target"][indices]]
        for site in np.unique(masks["sites"][eligible]):
            frames = eligible[masks["sites"][eligible] == site]
            peak = frames[np.argmax(levels[frames])]
            peaks.append(peak)
            weights[frames] += 2 * np.power(10, (levels[frames] - levels[peak]) / 10)
    return weights, np.asarray(peaks, dtype=int)


def emitted_features(pcm, frames):
    """Describe the first decode using audio available at each 20 ms frame end."""
    hop = 480
    width = 2 * hop
    if len(pcm) // hop != frames:
        raise ValueError("PCM disagrees with the native frame clock")
    prefix = np.pad(pcm[: frames * hop], (hop, 0))
    windows = np.lib.stride_tricks.sliding_window_view(prefix, width)[::hop]
    power = abs(np.fft.rfft(windows * np.hanning(width))) ** 2
    levels = np.column_stack(
        [
            np.log10(np.maximum(1e-15, power[:, a:b].sum(1)))
            for a, b in ((1, 6), (6, 12), (12, 18), (18, 40), (40, 160), (160, 481))
        ]
    )
    peak_hz = (power[:, 1:].argmax(1) + 1) * 25
    positions = np.arange(frames)
    history = levels[np.maximum(positions[:, None] - np.arange(4), 0)]
    return np.column_stack(
        [
            levels,
            levels[:, :1] - levels[:, 1:],
            levels - history[:, -1],
            history.mean(1),
            peak_hz,
        ]
    )


def cohort(plan, split, *, decoded=False):
    features, masks = phase.matrix(plan, split)
    levels, confirmed, decoded_features = [], [], []
    for record in evidence(plan, split):
        clip, pcm = read_clip(Path(plan["capture"]), record)
        levels.append(energy(pcm)["low"])
        confirmed.append(reference(clip, pcm)["target"])
        if decoded:
            decoded_features.append(emitted_features(pcm, len(confirmed[-1])))
    if not np.array_equal(np.concatenate(confirmed), masks["target"]):
        raise ValueError("Frame supervision differs from the source")
    weights, peaks = target_importance(masks, np.concatenate(levels))
    if decoded:
        features = np.column_stack([features, np.concatenate(decoded_features)])
    return features, masks, weights, peaks


def assessment(scores, threshold, masks, peaks):
    result = window.assess(scores, threshold, masks)
    if len(peaks) != result["sites"]:
        raise ValueError("Expected one original peak per eligible pause")
    result["covered_peaks"] = int((scores[peaks] > threshold).sum())
    result["checks"]["half_peaks"] = result["covered_peaks"] >= len(peaks) / 2 > 0
    return result


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Peak fitting must use the CPU")
    plan = read_pinned(args.plan, args.plan_sha256)
    phase_plan = read_pinned(Path(plan["source_plan"]), plan["source_sha256"])
    phase.registered(phase_plan)
    label = plan.get("label", "gap")
    if label not in {"gap", "target"}:
        raise ValueError("Specify gap support or eligible peaks as the fit outcome")
    args.out.mkdir(mode=0o700)
    decoded = plan.get("decoded_features", False)
    data, masks, weights, peaks = cohort(phase_plan, "train", decoded=decoded)
    scores = np.full(len(data), np.nan)
    folds = phase_plan["folds"]
    forest = None
    for fold in range(folds + 1):
        test = masks["utterance"] % folds == fold
        model = ExtraTreesClassifier(
            n_estimators=phase_plan["trees"],
            min_samples_leaf=4,
            max_depth=18,
            class_weight="balanced",
            n_jobs=2,
            random_state=phase_plan["seed"],
        ).fit(data[~test], masks[label][~test], sample_weight=weights[~test])
        forest = cursor.forest_state(model)
        if test.any():
            scores[test] = cursor.predict(forest, data[test])
        print(f"{fold + 1}/{folds + 1} trained peak selector", flush=True)
    threshold = window.calibrate(scores, masks)
    weight_path = args.out / "peak.npz"
    np.savez_compressed(weight_path, **forest)
    prediction_path = args.out / "training.npz"
    np.savez_compressed(prediction_path, peak=scores)
    crossfit = assessment(scores, threshold, masks, peaks)
    results = dict(crossfit=crossfit)
    if all(crossfit["checks"].values()):
        print("validation started", flush=True)
        data, masks, _, peaks = cohort(phase_plan, "validation", decoded=decoded)
        results["validation"] = assessment(
            cursor.predict(forest, data), threshold, masks, peaks
        )
    write_json(
        args.out / "fit.json",
        dict(
            code_sha256=digest(Path(__file__)),
            plan_sha256=args.plan_sha256,
            weights=digest(weight_path),
            predictions=digest(prediction_path),
            threshold=threshold,
            results=results,
            passes=all(all(result["checks"].values()) for result in results.values())
            and "validation" in results,
        ),
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args())
