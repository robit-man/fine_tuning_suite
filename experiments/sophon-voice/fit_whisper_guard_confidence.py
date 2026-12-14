"""Calibrate continuous spectral gain with training-only held-voice checks."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from compare_whisper_guard_history import samples
from fit_whisper_voicing_guard import MIN_VOICED_RECALL, fit_voicing_logits


FRACTIONS = (0., 0.125, 0.25, 0.5)


def gain(scores, start, width):
    if width == 0:
        return (scores >= start).astype(np.float64)
    return np.clip((scores - start) / width, 0., 1.)


def calibration(scores, labels, voices, fraction):
    positive = [np.sort(scores[labels & (voices == voice)]) for voice in np.unique(voices)]
    if any(not len(values) for values in positive):
        raise ValueError("Each training voice needs voiced rows for confidence calibration")
    if fraction == 0:
        return min(float(values[-int(np.ceil(MIN_VOICED_RECALL * len(values)))]) for values in positive), 0.
    width = float(np.median([np.quantile(values, .9) - np.quantile(values, .1) for values in positive])) * fraction
    if not np.isfinite(width) or width <= 0:
        raise ValueError("Confidence calibration needs a finite score range")
    low = min(values[0] - width for values in positive)
    high = max(values[-1] for values in positive)
    for _ in range(44):
        start = (low + high) / 2.
        if all(gain(values, start, width).mean() >= MIN_VOICED_RECALL for values in positive):
            low = start
        else:
            high = start
    return float(low), width


def measure(values, truth, stable):
    difference = np.r_[0., np.abs(np.diff(values))]
    return {
        "voiced_frames": int(truth.sum()),
        "unvoiced_frames": int((~truth).sum()),
        "voiced_gain": float(values[truth].mean()),
        "unvoiced_protection": float((1. - values[~truth]).mean()),
        "stable_pairs": int(stable.sum()),
        "stable_change_sum": float(difference[stable].sum()),
    }


def compare(args):
    registration = read_pinned(args.registration, args.registration_sha256)
    control = read_pinned(args.history, args.history_sha256)
    history = control["candidate_history_frames"]
    if control["registration_sha256"] != args.registration_sha256 or history is None:
        raise ValueError("The exact sealed history fit is required")
    banks, truth, groups, voices, stable = samples(registration)
    features = banks[history]
    if len(truth) != control["analysis_frames"]:
        raise ValueError("The active fitting-frame denominator changed")
    results = {fraction: {"omitted": {}} for fraction in FRACTIONS}
    scores, coefficients, intercept = fit_voicing_logits(features, truth, groups, voices)
    for fraction, result in results.items():
        start, width = calibration(scores, truth, voices, fraction)
        result["gate"] = {"start": start, "width": width}
        result["fitting_voiced_gain"] = {str(voice): float(gain(scores[truth & (voices == voice)], start, width).mean())
                                         for voice in np.unique(voices)}
    registered = control["results"][str(history)]
    hard = results[0.]["gate"]
    if (hard["start"] != registered["gate"]["threshold"] or coefficients.tolist() != registered["gate"]["coef"]
            or intercept != registered["gate"]["intercept"]):
        raise ValueError("The hard confidence control did not reproduce the registered history checkpoint")

    for name in np.unique(voices):
        test = voices == name
        trained, weights, bias = fit_voicing_logits(features[~test], truth[~test], groups[~test], voices[~test])
        held = np.einsum("fi,i->f", features[test], weights, dtype=np.float64) + bias
        for fraction, result in results.items():
            start, width = calibration(trained, truth[~test], voices[~test], fraction)
            result["omitted"][str(name)] = measure(gain(held, start, width), truth[test], stable[test])
        print(f"Completed omitted conditioning voice {name}", flush=True)

    for voice, row in results[0.]["omitted"].items():
        reference = registered["omitted"][voice]
        if (row["voiced_gain"] != reference["voiced_recall"]
                or row["unvoiced_protection"] != reference["unvoiced_protection"]
                or row["stable_change_sum"] != reference["guard_changes"] or row["stable_pairs"] != reference["stable_label_pairs"]):
            raise ValueError(f"The held hard-gate control changed for {voice}")
    for result in results.values():
        rows = result["omitted"].values()
        result.update(worst_voiced_gain=min(row["voiced_gain"] for row in rows),
                      worst_unvoiced_protection=min(row["unvoiced_protection"] for row in rows),
                      stable_change_rate=sum(row["stable_change_sum"] for row in rows) / sum(row["stable_pairs"] for row in rows))

    hard = results[0.]
    eligible = [fraction for fraction in FRACTIONS[1:]
                if results[fraction]["worst_voiced_gain"] >= hard["worst_voiced_gain"]
                and results[fraction]["worst_unvoiced_protection"] >= hard["worst_unvoiced_protection"]
                and results[fraction]["stable_change_rate"] < hard["stable_change_rate"]]
    selected = min(eligible, key=lambda fraction: (results[fraction]["stable_change_rate"], fraction), default=None)
    write_json(args.out, {
        "scope": "Continuous voicing gain on the exact fitting records. The omitted voice is excluded from training and calibration.",
        "selection": "Preserve the lowest omitted-voice mean voiced gain and unvoiced protection, then minimize stable-span gain changes.",
        "registration_sha256": args.registration_sha256, "history_sha256": args.history_sha256,
        "source_sha256": digest(Path(__file__)), "frames": len(truth), "history_frames": history,
        "selected_fraction": selected, "results": results,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("registration", "history", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("registration", "history"):
        cli.add_argument(f"--{name}-sha256", required=True)
    compare(cli.parse_args())
