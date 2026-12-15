"""Condition affect-level changes on the original neutral recording's dynamics."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_array

from audit_opening_breath import read_pinned, write_json
from fit_human_affect_dynamics import AXES


def rows_for(eligible, axis):
    return [row for row in eligible if row[axis] is not None and row["neutral_level_ranges_db"][axis] is not None]


def model(rows, axis):
    """Fit a monotone target curve with minimax relative absolute error over readers."""
    if not rows:
        return None
    observed = np.log([row["neutral_level_ranges_db"][axis] for row in rows])
    labels = np.array([row[axis] for row in rows])
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row["actor"]].append(index)
    if any(np.abs(labels[index]).sum() == 0. for index in groups.values()):
        return None
    center = float(np.median(observed))
    features = observed - center
    count = len(rows)
    # Position 0 is the target at the neutral median, 1 its slope, and 2 the worst relative reader loss.
    # The remaining variables bound absolute per-recording errors.
    matrix_rows, columns, values = [], [], []

    def put(row, terms):
        for column, amount in terms:
            matrix_rows.append(row)
            columns.append(column)
            values.append(amount)

    limits = []
    for index, (feature, label) in enumerate(zip(features, labels, strict=True)):
        for direction in (1., -1.):
            put(len(limits), [(0, direction), (1, feature * direction), (3 + index, -1.)])
            limits.append(label * direction)
    for group in groups.values():
        put(len(limits), [(2, -float(np.abs(labels[group]).sum())), *((3 + index, 1.) for index in group)])
        limits.append(0.)
    constraints = coo_array((values, (matrix_rows, columns)), shape=(len(limits), count + 3)).tocsr()
    bound = float(np.max(np.abs(labels)))
    objective = np.r_[0., 0., 1., np.zeros(count)]
    bounds = [(-bound, bound), (-1., 0.), (0., None), *[(0., None)] * count]
    result = linprog(objective, A_ub=constraints, b_ub=limits, bounds=bounds, method="highs")
    if not result.success:
        raise RuntimeError(f"Dynamics fitting stopped: {result.message}")
    return {"neutral_center_log_db": center, "offset": float(result.x[0]), "slope": float(result.x[1]),
            "max_target_magnitude": bound, "fitting_worst_relative_mae": float(result.x[2])}


def predict(rows, axis, fit):
    ratio = np.log([row["neutral_level_ranges_db"][axis] for row in rows])
    value = fit["offset"] + fit["slope"] * (ratio - fit["neutral_center_log_db"])
    return value.clip(-fit["max_target_magnitude"], fit["max_target_magnitude"])


def review(rows, axis, original):
    folds = {}
    for actor, baseline in original["folds"].items():
        held = [row for row in rows if row["actor"] == actor]
        scripts = {row["script_sha256"] for row in held}
        trained = rows_for([row for row in rows if row["actor"] != actor and row["script_sha256"] not in scripts], axis)
        gold = rows_for(held, axis)
        if len(gold) != baseline["measured_pairs"] or len(trained) != baseline["fit_pairs"]:
            raise ValueError("The contextual and constant fits must account for the same held and fitting takes")
        proposal = model(trained, axis)
        target = np.asarray([row[axis] for row in gold])
        baseline_error = float(np.abs(target).mean()) if len(gold) else None
        error = float(np.abs(predict(gold, axis, proposal) - target).mean()) if proposal and len(gold) else None
        folds[actor] = {"measured_pairs": len(gold), "fit_pairs": len(trained), "original_mae": baseline_error,
                        "constant_robust_mae": baseline["robust_mae"], "contextual_mae": error,
                        "passed": error is not None and error < baseline_error - 1e-9}
    passed = all(row["passed"] for row in folds.values())
    return {"passed": passed, "folds": folds, "model": model(rows_for(rows, axis), axis) if passed else None}


def fit(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Use an explicit CPU scope for dynamics calibration")
    source = read_pinned(args.dynamics, args.dynamics_sha256)
    styles = {}
    for style, controls in source["styles"].items():
        rows = [row for row in source["rows"] if row["style"] == style]
        styles[style] = {axis: review(rows, axis, controls[axis]) for axis in AXES}
        print(f"Contextual dynamics {len(styles)}/{len(source['styles'])} {style}", flush=True)
    write_json(args.out, {"scope": "Fit affect level variation from neutral dynamics on the same words",
                          "dynamics_sha256": args.dynamics_sha256, "pairs": source["pairs"], "styles": styles})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--dynamics", type=Path, required=True)
    parser.add_argument("--dynamics-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    fit(parser.parse_args())
