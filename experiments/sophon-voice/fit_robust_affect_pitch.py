"""Select signed affect-pitch targets that account for disagreement across readers."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

from audit_opening_breath import read_pinned, write_json
from fit_human_affect_pitch import AXES


def robust_target(groups):
    """Minimize the worst fitting reader's error relative to leaving pitch unchanged."""
    if not groups:
        return None
    baseline = np.array([np.abs(values).mean() for values in groups])
    if np.any(baseline == 0.):
        return 0.
    bound = max(float(np.abs(values).max()) for values in groups)

    def loss(amount):
        errors = np.array([np.abs(values - amount).mean() for values in groups])
        return float(np.max(errors / baseline))

    result = minimize_scalar(loss, bounds=(-bound, bound), method="bounded", options={"xatol": 1e-7})
    if not result.success:
        raise RuntimeError("Could not fit a bounded common affect pitch target")
    return float(result.x) if loss(result.x) < loss(0.) else 0.


def fit_target(rows, axis):
    groups = defaultdict(list)
    for item in rows:
        if item[axis] is not None:
            groups[item["actor"]].append(item[axis])
    return robust_target([np.asarray(group) for group in groups.values()])


def review(rows, axis, original_folds):
    folds = {}
    for actor, original in sorted(original_folds.items()):
        held = [row for row in rows if row["actor"] == actor]
        scripts = {row["script_sha256"] for row in held}
        training = [row for row in rows if row["actor"] != actor and row["script_sha256"] not in scripts]
        check = np.asarray([row[axis] for row in held if row[axis] is not None])
        if len(check) != original["measured_pairs"] or sum(row[axis] is not None for row in training) != original["fit_pairs"]:
            raise ValueError("Robust calibration and the baseline must use the same held and fitting pairs")
        target = fit_target(training, axis)
        measured = target is not None and len(check) > 0
        error = float(np.abs(check - target).mean()) if measured else None
        unchanged = float(np.abs(check).mean()) if measured else None
        folds[actor] = {**original, "robust_target": target, "robust_mae": error,
                        "robust_passed": measured and target != 0. and error < unchanged}
    passed = all(row["robust_passed"] for row in folds.values())
    return {"passed": passed, "target": fit_target(rows, axis) if passed else None, "folds": folds}


def fit(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Use explicit CPU scope for pitch calibration")
    source = read_pinned(args.pitch, args.pitch_sha256)
    rows = source["rows"]
    if len(rows) != source["pairs"] or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Use the complete independent pitch-tracking receipt")
    by_style = {}
    for style, original in source["styles"].items():
        group = [row for row in rows if row["style"] == style]
        by_style[style] = {axis: review(group, axis, original[axis]["folds"]) for axis in AXES}
        print(f"Robust affect pitch {len(by_style)}/{len(source['styles'])} {style}", flush=True)
    write_json(args.out, {"scope": "Relative worst-reader absolute-error calibration on original human pitch",
                          "pitch_measurement_sha256": args.pitch_sha256, "registration_sha256": source["registration_sha256"],
                          "pairs": source["pairs"], "styles": by_style})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pitch", required=True, type=Path)
    parser.add_argument("--pitch-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    fit(parser.parse_args())
