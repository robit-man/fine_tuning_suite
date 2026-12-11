"""Refit level and pitch on additional marked recordings with the original checks reserved."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_axis_targets import AXES, expression_features, score


def ridge(design, target, weight, penalty, robust_delta=None):
    scale = weight.copy()
    for _ in range(6 if robust_delta else 1):
        intercept = float(np.average(target, weights=scale))
        center = np.average(design, axis=0, weights=scale)
        matrix = (design - center) * np.sqrt(scale[:, None])
        labels = (target - intercept) * np.sqrt(scale)
        beta = matrix.T @ np.linalg.solve(matrix @ matrix.T + penalty * np.eye(len(matrix)), labels)
        bias = float(intercept - center @ beta)
        if robust_delta:
            error = np.abs(target - (design @ beta + bias))
            scale = weight * np.minimum(1, robust_delta / np.maximum(error, 1e-9))
    return bias, beta


def fit(args):
    original = read_pinned(args.original, args.original_sha256)
    extra = read_pinned(args.expansion, args.expansion_sha256)
    split = read_pinned(args.split, args.split_sha256)
    holdout = read_pinned(args.evaluation, args.evaluation_sha256)
    prior = read_pinned(args.prior, args.prior_sha256)
    calibration = read_pinned(args.calibration, args.calibration_sha256)
    previous = args.prior.with_name("weights.npz")
    if (split["clocks_sha256"] != args.original_sha256 or holdout["training_clock_sha256"] != args.original_sha256
            or prior["labels_sha256"] != args.original_sha256 or prior["split_sha256"] != args.split_sha256
            or digest(previous) != prior["weight_sha256"]
            or digest(Path(__file__).with_name("fit_native_axis_targets.py")) != prior["source_sha256"]
            or calibration["bindings"]["split_sha256"] != args.split_sha256
            or calibration["bindings"]["clocks_sha256"] != args.original_sha256
            or any(extra[key] != original[key] for key in ("tokenizer_sha256", "tag_parser_sha256"))):
        raise ValueError("Expanded fit requires the original data, split, feature extraction and actuator calibration")
    orig_scripts = {row["script_sha256"] for row in original["rows"]}
    new_scripts = {row["script_sha256"] for row in extra["rows"]}
    reserved = {pair["text_sha256"] for pair in holdout["pairs"]}
    orig_actors = {row["actor"] for row in original["rows"]}
    if (orig_scripts & new_scripts or reserved & (orig_scripts | new_scripts)
            or {row["actor"] for row in extra["rows"]} - orig_actors
            or {pair["speaker_id"] for pair in holdout["pairs"]} & orig_actors):
        raise ValueError("Reserved speakers, scripts and the expansion must be disjoint as registered")
    held_scripts = set(split["optimizer_check_scripts"])
    if not held_scripts <= orig_scripts:
        raise ValueError("Every original optimizer-check script must still be present")
    rows = original["rows"] + extra["rows"]
    numbers, embeddings, targets = [], [], []
    for index, row in enumerate(rows, 1):
        source = args.receipt / f"{row['directed']}.safetensors"
        if digest(source) != row["latent_sha256"]:
            raise ValueError(f"Captured native context changed for {row['directed']}")
        native = load_file(source)
        memory, frames = (native[key].float().numpy() for key in ("text_memory", "frames"))
        clock = row["text_alignment"]
        if len(memory) != len(clock["token_ids"]) or len(frames) != len(clock["pre_step_cursors"]):
            raise ValueError("Expanded fit requires exact native context and cursor features")
        numeric, embedding = expression_features(row["tagged_text"], row["marked_tokens"], memory, frames,
                                                  clock["pre_step_cursors"])
        numbers.append(numeric)
        embeddings.append(embedding)
        pairs = ((row["human_target"][axis], row["stock_target"][axis]) for axis in AXES)
        targets.append([human - stock if human is not None and stock is not None else np.nan for human, stock in pairs])
        print(f"progress {index}/{len(rows)} signed native context {row['directed']}", flush=True)

    scripts = np.asarray([row["script_sha256"] for row in rows])
    held = np.asarray([script in held_scripts for script in scripts])
    design_values, responses = np.asarray(numbers), np.asarray(targets)
    limits = (calibration["level_gain"] * calibration["level_actuator_limit_db"],
              calibration["linear_pitch_response"] * min(abs(calibration["arms"][f"compensated-{sign}"][1])
                                                          for sign in ("down", "up")))
    report, parameters, admitted = {}, {}, []
    with np.load(previous, allow_pickle=False) as old:
        parameters.update(center=old["center"], scale=old["scale"])
        design = np.column_stack([(design_values - old["center"]) / old["scale"] / np.sqrt(len(numbers[0])), embeddings])
        for column, (axis, physical) in enumerate(zip(AXES, limits, strict=True)):
            response = responses[:, column]
            observed = np.isfinite(response)
            train, check = observed & ~held, observed & held
            if not train.any() or not check.any() or not np.isfinite(physical) or physical <= 0:
                raise ValueError(f"Both fit and check require finite {axis} targets and measured actuator range")
            X, y = design[train], response[train]
            counts = Counter(scripts[train])
            weight = np.array([1 / counts[script] for script in scripts[train]])
            weight /= weight.mean()
            prior_axis = prior["axes"][axis]
            raw_bound = float(np.max(np.abs(y)))
            fits = {"previous": (prior_axis["selected_bias"], old[axis].copy(), prior_axis["fit_absolute_maximum"])}
            settings = (("expanded_ridge", y, np.ones(len(y)), None, raw_bound),
                        ("script_balanced_robust", y, weight, physical, raw_bound),
                        ("actuator_bounded", np.clip(y, -physical, physical), weight, None, physical))
            for name, labels, weights, robust, bound in settings:
                bias, beta = ridge(X, labels, weights, prior["ridge_penalty"], robust_delta=robust)
                fits[name] = bias, beta, bound
            results = {}
            for name, (bias, beta, bound) in fits.items():
                predicted = np.clip(bias + design[check] @ beta, -bound, bound)
                results[name] = score(predicted, response[check])
            baseline = results["previous"]
            eligible = [name for name, result in results.items()
                        if result["mae"] < baseline["mae"] and result["direction_matches"] >= baseline["direction_matches"]]
            selected = min(eligible, key=lambda name: (results[name]["mae"], -results[name]["direction_matches"]), default="previous")
            if selected != "previous":
                admitted.append(axis)
            bias, parameters[axis], bound = fits[selected]
            report[axis] = {"fit_count": int(train.sum()), "optimizer_check_count": int(check.sum()),
                            "physical_range": physical, "checks": results, "selector": selected,
                            "selected_bias": bias, "fit_absolute_maximum": bound}

    args.out.mkdir(mode=0o700)
    np.savez(args.out / "weights.npz", **parameters)
    write_json(args.out / "summary.json", {"scope": "Expanded native acoustic amount fit with original optimizer checks",
                                           "labels_sha256": args.original_sha256, "expansion_sha256": args.expansion_sha256,
                                           "prior_sha256": args.prior_sha256, "split_sha256": args.split_sha256,
                                           "evaluation_sha256": args.evaluation_sha256, "calibration_sha256": args.calibration_sha256,
                                           "source_sha256": prior["source_sha256"], "fit_source_sha256": digest(Path(__file__)),
                                           "weight_sha256": digest(args.out / "weights.npz"), "ridge_penalty": prior["ridge_penalty"],
                                           "original_rows": len(original["rows"]), "additional_rows": len(extra["rows"]),
                                           "held_scripts": sorted(held_scripts), "added_scripts": len(new_scripts),
                                           "admitted_axes": admitted, "axes": report})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("original", "expansion", "split", "evaluation", "prior", "calibration", "receipt", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("original", "expansion", "split", "evaluation", "prior", "calibration"):
        cli.add_argument(f"--{name}-sha256", required=True)
    fit(cli.parse_args())
