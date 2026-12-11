"""Fit and check signed word-control amounts across frozen script groups."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

from audit_opening_breath import digest, read_pinned, write_json
from fit_expanded_native_axis_targets import ridge
from fit_native_axis_targets import AXES, expression_features


METHODS = ("unbalanced_huber", "direction_balanced_huber", "direction_balanced_regression")


def design(numbers, embeddings, selected):
    center = numbers[selected].mean(axis=0)
    scale = np.maximum(numbers[selected].std(axis=0), 1e-6)
    return np.column_stack(((numbers - center) / scale / np.sqrt(numbers.shape[1]), embeddings)), center, scale


def train(method, values, outcomes, scripts, physical, penalty):
    counts = Counter(scripts)
    weight = np.array([1 / counts[script] for script in scripts])
    if method != METHODS[0]:
        sign = outcomes > 0
        weight[sign] /= weight[sign].sum()
        weight[~sign] /= weight[~sign].sum()
    weight /= weight.mean()
    if method == METHODS[2]:
        labels = np.sign(outcomes) * np.minimum(np.median(np.abs(outcomes)), physical)
        return ridge(values, labels, weight, penalty)
    return ridge(values, outcomes, weight, penalty, robust_delta=physical)


def metrics(predicted, actual, physical):
    up, down = actual > 0, actual < 0
    up_count, down_count = int(up.sum()), int(down.sum())
    up_matched, down_matched = int((predicted[up] > 0).sum()), int((predicted[down] < 0).sum())
    balanced = (up_matched / up_count + down_matched / down_count) / 2 if up_count and down_count else None
    return {"rows": len(actual), "rise": {"correct": up_matched, "total": up_count},
            "fall": {"correct": down_matched, "total": down_count}, "balanced_accuracy": balanced,
            "mean_absolute_error": float(np.mean(np.abs(predicted - actual))),
            "reachable_mean_absolute_error": float(np.mean(np.abs(np.clip(predicted, -physical, physical)
                                                                 - np.clip(actual, -physical, physical))))}


def cross_validate(method, selections, numbers, embeddings, target, scripts, physical, penalty):
    predictions = np.full(len(target), np.nan)
    for train_fold, check_fold in selections:
        matrix, _, _ = design(numbers, embeddings, train_fold)
        bias, beta = train(method, matrix[train_fold], target[train_fold], scripts[train_fold], physical, penalty)
        predictions[check_fold] = np.clip(bias + matrix[check_fold] @ beta, -physical, physical)
    return predictions


def fit(args):
    folds = read_pinned(args.folds, args.folds_sha256)
    original = read_pinned(args.original, folds["original_clocks_sha256"])
    expanded = read_pinned(args.expansion, folds["expanded_clocks_sha256"])
    split = read_pinned(args.split, folds["original_split_sha256"])
    evaluation = read_pinned(args.evaluation, folds["independent_evaluation_sha256"])
    prior = read_pinned(args.prior, args.prior_sha256)
    previous_weights = args.prior.with_name("weights.npz")
    feature_source = Path(__file__).with_name("fit_native_axis_targets.py")
    ridge_source = Path(__file__).with_name("fit_expanded_native_axis_targets.py")
    if (prior["labels_sha256"] != folds["original_clocks_sha256"]
            or prior["expansion_sha256"] != folds["expanded_clocks_sha256"]
            or prior["split_sha256"] != folds["original_split_sha256"]
            or prior["evaluation_sha256"] != folds["independent_evaluation_sha256"]
            or digest(previous_weights) != prior["weight_sha256"]
            or digest(feature_source) != prior["source_sha256"]
            or digest(ridge_source) != prior["fit_source_sha256"]):
        raise ValueError("Direction fit needs the unchanged expanded split, features and previous weights")
    held_scripts = set(split["optimizer_check_scripts"])
    protected_scripts = {row["text_sha256"] for row in evaluation["pairs"]}
    rows = original["rows"] + expanded["rows"]
    scripts = np.asarray([row["script_sha256"] for row in rows])
    cases = np.asarray([row["directed"] for row in rows])
    if (held_scripts != set(folds["reserved_optimizer_scripts"]) or not held_scripts <= set(scripts)
            or protected_scripts & set(scripts) or len(set(cases)) != len(cases)):
        raise ValueError("The direction fit would change or overlap a frozen validation cohort")
    numbers, embeddings, outcomes = [], [], []
    for index, row in enumerate(rows, 1):
        path = args.receipt / f"{row['directed']}.safetensors"
        if digest(path) != row["latent_sha256"]:
            raise ValueError(f"Native context changed for {row['directed']}")
        tensors = load_file(path)
        cursor = row["text_alignment"]
        memory, frames = (tensors[key].float().numpy() for key in ("text_memory", "frames"))
        if len(memory) != len(cursor["token_ids"]) or len(frames) != len(cursor["pre_step_cursors"]):
            raise ValueError("The native cursor must match the captured model features")
        numeric, embedding = expression_features(row["tagged_text"], row["marked_tokens"], memory, frames,
                                                  cursor["pre_step_cursors"])
        numbers.append(numeric)
        embeddings.append(embedding)
        sides = [(row["human_target"][axis], row["stock_target"][axis]) for axis in AXES]
        outcomes.append([human - stock if human is not None and stock is not None else np.nan for human, stock in sides])
        print(f"progress {index}/{len(rows)} direction context {row['directed']}", flush=True)
    numbers, embeddings, outcomes = map(np.asarray, (numbers, embeddings, outcomes))
    held = np.array([script in held_scripts for script in scripts])
    results, parameters, admitted = {}, {}, []
    with np.load(previous_weights, allow_pickle=False) as old:
        old_center, old_scale = old["center"], old["scale"]
        parameters.update(center=old_center, scale=old_scale)
        old_matrix = np.column_stack(((numbers - old_center) / old_scale / np.sqrt(numbers.shape[1]), embeddings))
        for index, axis in enumerate(AXES):
            target = outcomes[:, index]
            valid = np.isfinite(target) & (target != 0)
            training, legacy_check = valid & ~held, valid & held
            coverage = np.zeros(len(cases), dtype=int)
            selections = []
            for fold in folds["axes"][axis]:
                check_fold = training & np.isin(scripts, fold["validation_scripts"])
                fit_fold = training & ~check_fold
                coverage += check_fold
                if (set(cases[check_fold]) != set(fold["case_ids"]) or not fit_fold.any()
                        or not np.any(target[fit_fold] > 0) or not np.any(target[fit_fold] < 0)
                        or not np.any(target[check_fold] > 0) or not np.any(target[check_fold] < 0)):
                    raise ValueError(f"Direction fold registration differs for {axis}")
                selections.append((fit_fold, check_fold))
            if not np.array_equal(coverage, training) or not legacy_check.any():
                raise ValueError("Every training case must have one script-separated prediction")
            base = prior["axes"][axis]
            physical, penalty = base["physical_range"], prior["ridge_penalty"]
            predictions = {method: cross_validate(method, selections, numbers, embeddings, target, scripts, physical, penalty)
                           for method in METHODS}
            cv = {method: metrics(pred[training], target[training], physical) for method, pred in predictions.items()}
            majority = np.empty(len(cases))
            for train_fold, check_fold in selections:
                majority[check_fold] = physical * np.sign(np.median(target[train_fold]))
            cv["fold_majority"] = metrics(majority[training], target[training], physical)
            incumbent = cv[METHODS[0]]
            eligible = [name for name in METHODS[1:]
                        if cv[name]["balanced_accuracy"] > max(incumbent["balanced_accuracy"], .5)
                        and cv[name]["reachable_mean_absolute_error"] <= incumbent["reachable_mean_absolute_error"]
                        and cv[name]["fall"]["correct"] > 0 and cv[name]["rise"]["correct"] > 0]
            selected = min(eligible, key=lambda name: (-cv[name]["balanced_accuracy"],
                                                       cv[name]["reachable_mean_absolute_error"]), default=None)
            baseline = np.clip(base["selected_bias"] + old_matrix @ old[axis], -base["fit_absolute_maximum"],
                               base["fit_absolute_maximum"])
            legacy = {"previous": metrics(baseline[legacy_check], target[legacy_check], physical)}
            matrix, center, scale = design(numbers, embeddings, training)
            bias, beta, bound = base["selected_bias"], old[axis].copy(), base["fit_absolute_maximum"]
            for name in METHODS:
                next_bias, next_beta = train(name, matrix[training], target[training], scripts[training], physical, penalty)
                estimate = np.clip(next_bias + matrix[legacy_check] @ next_beta, -physical, physical)
                legacy[name] = metrics(estimate, target[legacy_check], physical)
                if name == selected:
                    # Express the new normalized fit in the archived feature basis so a retained axis stays exact.
                    width = numbers.shape[1]
                    bias = float(next_bias + next_beta[:width] @ ((old_center - center) / scale / np.sqrt(width)))
                    beta, bound = next_beta.copy(), physical
                    beta[:width] *= old_scale / scale
                    admitted.append(axis)
            parameters[axis] = beta
            results[axis] = {"selector": selected or "previous", "physical_range": physical,
                             "selected_bias": bias, "fit_absolute_maximum": bound,
                             "cross_validation": cv, "legacy_check": legacy,
                             "validation_cases": [{"id": str(case), "script": str(script), "target": actual,
                                                   "prediction": {key: prediction[pos] for key, prediction in predictions.items()}}
                                                  for pos, (case, script, actual) in enumerate(zip(cases, scripts, target, strict=True))
                                                  if training[pos]]}
    args.out.mkdir(mode=0o700)
    np.savez(args.out / "weights.npz", **parameters)
    write_json(args.out / "summary.json", {"scope": "Four script-separated optimizer folds with separate rise and fall errors",
                                           "folds_sha256": args.folds_sha256, "prior_sha256": args.prior_sha256,
                                           "labels_sha256": prior["labels_sha256"], "expansion_sha256": prior["expansion_sha256"],
                                           "split_sha256": prior["split_sha256"], "evaluation_sha256": prior["evaluation_sha256"],
                                           "calibration_sha256": prior["calibration_sha256"], "source_sha256": prior["source_sha256"],
                                           "fit_source_sha256": digest(Path(__file__)),
                                           "weight_sha256": digest(args.out / "weights.npz"), "admitted_axes": admitted, "axes": results})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("folds", "original", "expansion", "split", "evaluation", "prior", "receipt", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("folds-sha256", "prior-sha256"):
        cli.add_argument(f"--{name}", required=True)
    fit(cli.parse_args())
