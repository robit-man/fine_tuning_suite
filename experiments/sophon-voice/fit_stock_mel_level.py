"""Fit signed level corrections from stock mel frames available to the renderer."""

from argparse import ArgumentParser
import math
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_axis_targets import expression_features, score
from fit_stock_aware_word_targets import fit_output


LEVEL = "relative_power_db"


def mel_features(mel, first, end):
    """Summarize target and adjacent stock power in the available mel prefix."""
    if (mel.ndim != 2 or mel.shape[0] != 80 or not np.isfinite(mel).all()
            or not 0 <= first < min(mel.shape[1], end)):
        raise ValueError("Expected finite native log mels with at least one available target frame")
    right = min(mel.shape[1], end)
    surrounding = np.r_[max(0, first - 48):first, right:min(mel.shape[1], right + 16)]
    power = np.exp(2 * mel.astype(np.float64))
    features = [(right - first) / (end - first), math.log1p(first),
                math.log1p(end - first), math.log1p(len(surrounding))]
    for band in (power, *np.split(power, 4, axis=0)):
        per_frame = band.mean(axis=0)
        target = per_frame[first:right]
        level = 10 * np.log10(max(1e-12, float(target.mean())))
        peak = 10 * np.log10(max(1e-12, float(np.quantile(target, .8))))
        if surrounding.size:
            context = per_frame[surrounding]
            ambient = 10 * np.log10(max(1e-12, float(context.mean())))
            ambient_peak = 10 * np.log10(max(1e-12, float(np.quantile(context, .8))))
        else:
            ambient, ambient_peak = level, peak
        features.extend((level, peak - level, level - ambient, peak - ambient_peak))
    return features


def fit(args):
    labels = read_pinned(args.labels, args.labels_sha256)
    split = read_pinned(args.split, args.split_sha256)
    observations = read_pinned(args.observations, args.observations_sha256)
    prior = read_pinned(args.comparison, args.comparison_sha256)
    stock_aware = read_pinned(args.stock_aware, args.stock_aware_sha256)
    comparison_parameters = args.comparison.with_name("weights.npz")
    output_parameters = args.stock_aware.with_name("output-targets.npz")
    if (any(receipt["labels_sha256"] != args.labels_sha256 or receipt["split_sha256"] != args.split_sha256
            for receipt in (observations, prior, stock_aware))
            or split["clocks_sha256"] != args.labels_sha256
            or stock_aware["comparison_sha256"] != args.comparison_sha256
            or digest(comparison_parameters) != prior["weight_sha256"]
            or digest(output_parameters) != stock_aware["weights_sha256"]
            or digest(Path(__file__).with_name("fit_native_axis_targets.py")) != prior["source_sha256"]
            or digest(Path(__file__).with_name("capture_stock_mel_context.py")) != observations["capture_source_sha256"]):
        raise ValueError("Level fit requires the frozen mel capture and signed target inputs from the same split")
    by_name = {entry["id"]: entry for entry in observations["rows"]}
    if (len(by_name) != len(observations["rows"]) or len(by_name) != observations["replay_exact"]
            or set(by_name) != {label["directed"] for label in labels["rows"]}):
        raise ValueError("Ready mel capture must retain all original registered cases")
    held = set(split["optimizer_check_scripts"])
    rows, numbers, embeddings, acoustic, observed = [], [], [], [], []
    for label in labels["rows"]:
        name = label["directed"]
        entry = by_name[name]
        held_back = label["script_sha256"] in held
        stem = args.receipt / name
        latent = stem.with_suffix(".safetensors")
        if (entry["optimizer_check"] != held_back or entry["waveform_sha256"] != label["waveform_sha256"]
                or digest(latent) != label["latent_sha256"]):
            raise ValueError(f"Frozen stock and split differ for {name}")
        native = load_file(latent)
        clock = label["text_alignment"]
        numeric, embedding = expression_features(label["tagged_text"], label["marked_tokens"],
                                                  native["text_memory"].float().numpy(), native["frames"].float().numpy(),
                                                  clock["pre_step_cursors"])
        numbers.append(numeric)
        embeddings.append(embedding)
        row = {"id": name, "optimizer_check": held_back, "available": "mel" in entry}
        rows.append(row)
        marked = label["stock_acoustics"]["directed"]["contrast"][LEVEL]
        acoustic.append([label["human_target"][LEVEL] - label["stock_target"][LEVEL], marked])
        if "mel" not in entry:
            observed.append(None)
            continue
        path = args.observations.parent / entry["mel"]
        if digest(path) != entry["mel_sha256"]:
            raise ValueError(f"Ready mel snapshot changed for {name}")
        mel = np.load(path, allow_pickle=False)
        if mel.shape[-1] != entry["ready_frames"]:
            raise ValueError(f"Ready mel snapshot includes unexpected frame count for {name}")
        observed.append(mel_features(mel, entry["first_control_frame"], entry["control_end_frame"]))

    is_check = np.asarray([row["optimizer_check"] for row in rows])
    available = np.asarray([features is not None for features in observed])
    train = available & ~is_check
    if not train.any() or not (available & is_check).any() or not np.isfinite(acoustic).all():
        raise ValueError("Finite acoustic targets and distinct fit and held scripts are required")
    feature_count = len(next(features for features in observed if features is not None))
    mel_design = np.asarray([features if features is not None else [0.] * feature_count for features in observed])
    mel_center = mel_design[train].mean(axis=0)
    mel_scale = np.maximum(mel_design[train].std(axis=0), 1e-6)
    normalized = (mel_design - mel_center) / mel_scale / np.sqrt(feature_count)
    truth, stock = np.asarray(acoustic).T
    with np.load(comparison_parameters, allow_pickle=False) as frozen, np.load(output_parameters, allow_pickle=False) as expected:
        numeric = (np.asarray(numbers) - frozen["center"]) / frozen["scale"] / np.sqrt(len(numbers[0]))
        text_design = np.column_stack([numeric, embeddings])
        previous = prior["axes"][LEVEL]
        limit = previous["fit_absolute_maximum"]
        baseline = np.clip(previous["selected_bias"] + text_design @ frozen[LEVEL], -limit, limit)
        profile = stock_aware["axes"][LEVEL]["output_fit"]
        expected_level = np.clip(profile["bias"] + text_design @ expected[LEVEL],
                                 profile["fit_minimum"], profile["fit_maximum"])
    joint = np.column_stack([text_design, normalized])
    penalty = prior["ridge_penalty"]
    direct, direct_weights, direct_profile = fit_output(joint, truth, ~train, penalty)
    stock_estimate, stock_weights, stock_profile = fit_output(joint, stock, ~train, penalty)
    predictions = {"previous_signed_target": baseline,
                   "direct_with_ready_mels": np.where(available, direct, baseline),
                   "estimated_stock_subtraction": np.where(available, np.clip(expected_level - stock_estimate, -limit, limit), baseline),
                   "observed_stock_subtraction": np.where(available, expected_level - stock, baseline)}
    results = {name: score(values[is_check], truth[is_check]) for name, values in predictions.items()}
    base_score = results["previous_signed_target"]
    candidates = [name for name in ("direct_with_ready_mels", "estimated_stock_subtraction")
                  if results[name]["mae"] < base_score["mae"] and results[name]["direction_matches"] > base_score["direction_matches"]]
    selected = min(candidates, key=lambda name: (results[name]["mae"], -results[name]["direction_matches"]), default=None)
    for index, row in enumerate(rows):
        row["desired_change_db"] = truth[index]
        row["predicted_change_db"] = {name: values[index] for name, values in predictions.items()}

    args.out.mkdir(mode=0o700)
    np.savez(args.out / "weights.npz", mel_center=mel_center, mel_scale=mel_scale,
             direct=direct_weights, stock=stock_weights)
    write_json(args.out / "summary.json", {"scope": "Script-disjoint stock level correction using only mel frames ready before vocoding",
                                           "fit_source_sha256": digest(Path(__file__)), "weights_sha256": digest(args.out / "weights.npz"),
                                           "observations_sha256": args.observations_sha256, "clock_sha256": observations["clock_sha256"],
                                           "labels_sha256": args.labels_sha256, "split_sha256": args.split_sha256,
                                           "comparison_sha256": args.comparison_sha256, "stock_aware_sha256": args.stock_aware_sha256,
                                           "registered": len(rows), "fit": int(train.sum()), "optimizer_checks": int(is_check.sum()),
                                           "available_checks": int((is_check & available).sum()), "checks": results, "selected": selected,
                                           "stock_level_mae_db": score(stock_estimate[is_check & available], stock[is_check & available])["mae"],
                                           "direct_fit": direct_profile, "stock_fit": stock_profile, "rows": rows})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("labels", "split", "comparison", "stock-aware", "observations", "receipt", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("labels", "split", "comparison", "stock-aware", "observations"):
        cli.add_argument(f"--{name}-sha256", required=True)
    fit(cli.parse_args())
