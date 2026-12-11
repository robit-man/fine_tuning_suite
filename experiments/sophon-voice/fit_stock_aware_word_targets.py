"""Test whether observing stock prosody fixes the signed target prediction."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from safetensors.torch import load_file

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_axis_targets import AXES, expression_features, score


def fit_output(design, target, held, penalty):
    train = np.isfinite(target) & ~held
    features, labels = design[train], target[train]
    center = float(np.median(labels))
    lower, upper = float(labels.min()), float(labels.max())
    dual = np.linalg.solve(features @ features.T + penalty * np.eye(len(labels)), labels - center)
    weights = features.T @ dual
    predictions = np.clip(center + design @ weights, lower, upper)
    return predictions, weights, {"bias": center, "fit_minimum": lower, "fit_maximum": upper, "fit_rows": len(labels)}


def fit(args):
    labels = read_pinned(args.labels, args.labels_sha256)
    split = read_pinned(args.split, args.split_sha256)
    comparison = read_pinned(args.comparison, args.comparison_sha256)
    previous = args.comparison.with_name("weights.npz")
    if (split["clocks_sha256"] != args.labels_sha256 or comparison["labels_sha256"] != args.labels_sha256
            or comparison["split_sha256"] != args.split_sha256 or digest(previous) != comparison["weight_sha256"]
            or digest(Path(__file__).with_name("fit_native_axis_targets.py")) != comparison["source_sha256"]):
        raise ValueError("A stock-aware fit must use the previous signed target split and feature source")

    held_scripts = set(split["optimizer_check_scripts"])
    numbers, embeddings, held, acoustics = [], [], [], []
    for index, row in enumerate(labels["rows"], 1):
        path = args.receipt / f"{row['directed']}.safetensors"
        if digest(path) != row["latent_sha256"]:
            raise ValueError(f"Native frame provenance changed for {row['directed']}")
        native = load_file(path)
        memory, frames = (native[key].float().numpy() for key in ("text_memory", "frames"))
        clock = row["text_alignment"]
        if len(memory) != len(clock["token_ids"]) or len(frames) != len(clock["pre_step_cursors"]):
            raise ValueError("Incomplete native context capture")
        numeric, embedding = expression_features(row["tagged_text"], row["marked_tokens"], memory, frames,
                                                  clock["pre_step_cursors"])
        numbers.append(numeric)
        embeddings.append(embedding)
        held.append(row["script_sha256"] in held_scripts)
        acoustics.append([[row["human_target"][axis], row["stock_target"][axis],
                           row["stock_acoustics"]["neutral"]["contrast"][axis],
                           row["stock_acoustics"]["directed"]["contrast"][axis]] for axis in AXES])
        print(f"progress {index}/{len(labels['rows'])} stock context {row['directed']}", flush=True)

    numeric, held, values = np.asarray(numbers), np.asarray(held), np.asarray(acoustics, dtype=np.float64)
    results, parameters = {}, {}
    with np.load(previous, allow_pickle=False) as frozen:
        design = np.column_stack([(numeric - frozen["center"]) / frozen["scale"] / np.sqrt(numeric.shape[1]), embeddings])
        parameters.update(center=frozen["center"], scale=frozen["scale"])
        for index, axis in enumerate(AXES):
            human, native, neutral, directed = values[:, index].T
            target = human - native
            check = held & np.isfinite(target) & np.isfinite(neutral) & np.isfinite(directed)
            prior = comparison["axes"][axis]
            limit = prior["fit_absolute_maximum"]
            baseline = np.clip(prior["selected_bias"] + design @ frozen[axis], -limit, limit)
            estimated_output, output_weights, profile = fit_output(design, human + neutral, held, comparison["ridge_penalty"])
            estimated_human, _, _ = fit_output(design, human, held, comparison["ridge_penalty"])
            results[axis] = {"previous_signed_target": score(baseline[check], target[check]),
                             "observed_directed_stock": score((estimated_output - directed)[check], target[check]),
                             "observed_paired_stock": score((estimated_human - native)[check], target[check]),
                             "output_fit": profile}
            parameters[axis] = output_weights

    args.out.mkdir(mode=0o700)
    np.savez(args.out / "output-targets.npz", **parameters)
    write_json(args.out / "summary.json", {"scope": "Optimizer-only diagnostic using exact archived stock acoustics",
                                           "labels_sha256": args.labels_sha256, "split_sha256": args.split_sha256,
                                           "comparison_sha256": args.comparison_sha256,
                                           "weights_sha256": digest(args.out / "output-targets.npz"),
                                           "fit_source_sha256": digest(Path(__file__)), "axes": results})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("labels", "split", "comparison", "receipt", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("labels", "split", "comparison"):
        cli.add_argument(f"--{name}-sha256", required=True)
    fit(cli.parse_args())
