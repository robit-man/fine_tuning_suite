"""Pretrain relative stock level on ordinary words and check marked-word transfer."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_axis_targets import score
from fit_stock_mel_level import LEVEL, mel_features


def fit(args):
    ordinary = read_pinned(args.ordinary, args.ordinary_sha256)
    prior = read_pinned(args.marked_fit, args.marked_fit_sha256)
    marked = read_pinned(args.marked, prior["observations_sha256"])
    labels = read_pinned(args.labels, prior["labels_sha256"])
    if (ordinary["clock_sha256"] != marked["clock_sha256"] or ordinary["split_sha256"] != marked["split_sha256"]
            or prior["fit_source_sha256"] != ordinary["feature_source_sha256"]
            or digest(Path(__file__).with_name("fit_stock_mel_level.py")) != prior["fit_source_sha256"]):
        raise ValueError("Require both stock cohorts to use the frozen clock, features and split")
    receipt = read_pinned(args.ordinary.with_name("registration.json"), ordinary["registration_sha256"])
    ordinary_rows = {(row["id"], row["ordinal"]): row for row in ordinary["rows"]}
    if (len(ordinary_rows) != ordinary["registered"]
            or set(ordinary_rows) != {(row["id"], row["ordinal"]) for row in receipt["rows"]}):
        raise ValueError("Ordinary receipt must preserve the registered words and exclusions")
    qualified = [row for row in ordinary["rows"] if "features" in row]
    if len(qualified) != ordinary["observed"]:
        raise ValueError("Ordinary availability count disagrees with measured features")
    mel = np.asarray([row["features"] for row in qualified])
    stocks = np.array([row["stock_relative_db"] for row in qualified])
    ordinary_training = np.array([not row["optimizer_check"] for row in qualified])
    counts = Counter(row["script"] for row in qualified if not row["optimizer_check"])
    weight = np.array([1 / counts[row["script"]] for row in qualified if not row["optimizer_check"]])
    center = np.average(mel[ordinary_training], weights=weight, axis=0)
    variance = np.average(np.square(mel[ordinary_training] - center), weights=weight, axis=0)
    scale = np.maximum(np.sqrt(variance), 1e-6)
    bias = float(np.average(stocks[ordinary_training], weights=weight))
    limit = stocks[ordinary_training].min(), stocks[ordinary_training].max()
    rows = (mel[ordinary_training] - center) / scale
    root_weight = np.sqrt(weight / weight.mean())
    design = rows * root_weight[:, None]
    betas = np.linalg.solve(design.T @ design + 4 * np.eye(design.shape[1]),
                           design.T @ ((stocks[ordinary_training] - bias) * root_weight))

    def estimate(features):
        standardized = (np.asarray(features) - center) / scale
        return np.clip(bias + standardized @ betas, *limit)

    ordinary_check = ~ordinary_training
    ordinary_results = {"constant": score(np.full(ordinary_check.sum(), bias), stocks[ordinary_check]),
                        "pretrained": score(estimate(mel[ordinary_check]), stocks[ordinary_check])}
    observed = {row["id"]: row for row in marked["rows"]}
    original = {row["id"]: row for row in prior["rows"]}
    cases, features, targets, marked_stock, expected, baseline = [], [], [], [], [], []
    for label in labels["rows"]:
        name = label["directed"]
        snapshot, comparison = observed[name], original[name]
        actual = label["stock_acoustics"]["directed"]["contrast"][LEVEL]
        guesses = comparison["predicted_change_db"]
        available = "mel" in snapshot
        cases.append({"id": name, "optimizer_check": snapshot["optimizer_check"], "available": available})
        targets.append(comparison["desired_change_db"])
        marked_stock.append(actual)
        baseline.append(guesses["previous_signed_target"])
        expected.append(guesses["observed_stock_subtraction"] + actual)
        if available:
            path = args.marked.parent / snapshot["mel"]
            if digest(path) != snapshot["mel_sha256"]:
                raise ValueError(f"Marked stock mel snapshot changed for {name}")
            features.append(mel_features(np.load(path, allow_pickle=False), snapshot["first_control_frame"],
                                         snapshot["control_end_frame"]))
        else:
            features.append(center)
        if snapshot["optimizer_check"] and label["script_sha256"] in counts:
            raise ValueError(f"A marked check script appeared in the ordinary pretraining fit for {name}")
    marked_check = np.array([row["optimizer_check"] for row in cases])
    available = np.array([row["available"] for row in cases])
    marked_fit = ~marked_check & available
    marked_prediction = estimate(features)
    marked_stock, targets, expected, baseline = map(np.asarray, (marked_stock, targets, expected, baseline))
    offset = float(np.median((marked_stock - marked_prediction)[marked_fit]))
    centered_prediction = marked_prediction[marked_fit] - marked_prediction[marked_fit].mean()
    centered_stock = marked_stock[marked_fit] - marked_stock[marked_fit].mean()
    level_scale = max(0., float(centered_prediction @ centered_stock / (centered_prediction @ centered_prediction + 4.)))
    level_offset = float(np.median((marked_stock - level_scale * marked_prediction)[marked_fit]))
    level_calibrated = expected - (level_offset + level_scale * marked_prediction)
    residual = (expected - marked_prediction - offset) - baseline
    training_residual = residual[marked_fit]
    blend = float(np.clip(training_residual @ ((targets - baseline)[marked_fit])
                          / (training_residual @ training_residual + 4.), 0, 1))
    predictions = {"previous_signed_target": np.asarray(baseline),
                   "ordinary_pretrained": np.where(available, expected - marked_prediction, baseline),
                   "ordinary_pretrained_with_marked_bias": np.where(available, expected - marked_prediction - offset, baseline),
                   "ordinary_pretrained_with_marked_scale": np.where(available, level_calibrated, baseline),
                   "ordinary_pretrained_blended": np.where(available, baseline + blend * residual, baseline)}
    marked_results = {name: score(values[marked_check], targets[marked_check]) for name, values in predictions.items()}
    base = marked_results["previous_signed_target"]
    eligible = [name for name, result in marked_results.items()
                if result["mae"] < base["mae"] and result["direction_matches"] > base["direction_matches"]]
    selected = min(eligible, key=lambda name: (marked_results[name]["mae"], -marked_results[name]["direction_matches"]), default=None)
    for index, case in enumerate(cases):
        case.update(desired_change_db=targets[index], predicted_change_db={name: values[index] for name, values in predictions.items()})
    args.out.mkdir(mode=0o700)
    np.savez(args.out / "weights.npz", center=center, scale=scale, bias=bias, limit=limit, betas=betas,
             marked_offset=offset, level_offset=level_offset, level_scale=level_scale, blend=blend)
    write_json(args.out / "summary.json", {"scope": "Ordinary stock level pretraining and script-disjoint marked transfer",
                                           "fit_source_sha256": digest(Path(__file__)), "weights_sha256": digest(args.out / "weights.npz"),
                                           "ordinary_sha256": args.ordinary_sha256, "marked_fit_sha256": args.marked_fit_sha256,
                                           "clock_sha256": marked["clock_sha256"], "ordinary_registered": ordinary["registered"],
                                           "ordinary_train": int(ordinary_training.sum()), "ordinary_fit_scripts": len(counts),
                                           "ordinary_checks": ordinary_results, "marked_bias_db": offset,
                                           "marked_level_offset_db": level_offset, "marked_level_scale": level_scale, "marked_blend": blend,
                                           "marked_checks": marked_results, "selected": selected, "marked_cases": cases})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("ordinary", "marked", "marked-fit", "labels", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("ordinary", "marked-fit"):
        cli.add_argument(f"--{name}-sha256", required=True)
    fit(cli.parse_args())
