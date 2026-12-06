"""Preserve the parent acoustic map on principal speech directions during auditory transfer."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

from fit_prism_paired_auditory import build_examples
from select_prism_acoustic_blend import AUDITORY, RETENTION, group_losses, save, sha
from training_suite.sophon_native_server import _load_backplane, configure_scoped_cuda, read_profile
from training_suite.training.acoustic_interpolation import CheckpointPin, NativeRecipePin, _read_native_pair
from training_suite.training.acoustic_projection import load_acoustic_connector
from training_suite.training.omni_encoder_bridge import save_bridge_checkpoint


SCHEMA = "robit.prism-acoustic-subspace-control.v1"
PROTECTED_VARIANCE = (0.80, 0.95, 0.99)


def principal_speech_directions(features):
    """Give each distinct spoken recording equal influence on the protected subspace."""
    unique = {}
    for item in features:
        rows = np.ascontiguousarray(item, dtype=np.float32)
        if not rows.size or rows.ndim != 2 or not np.isfinite(rows).all():
            raise ValueError("expected nonempty finite speech features")
        key = sha256(rows.tobytes()).hexdigest()
        unique.setdefault(key, rows)
    if not unique or len({rows.shape[1] for rows in unique.values()}) != 1:
        raise ValueError("expected one common speech-feature width")
    center = np.mean([rows.mean(axis=0, dtype=np.float64) for rows in unique.values()], axis=0)
    weighted = np.concatenate([(rows - center) / np.sqrt(len(rows)) for rows in unique.values()])
    values, basis = np.linalg.eigh(weighted.T @ weighted / len(unique))
    values = values[::-1].clip(min=0)
    if not values.sum() > 0:
        raise ValueError("speech anchors have no centered variance")
    return center, basis[:, ::-1], np.cumsum(values) / values.sum(), sorted(unique), len(weighted)


def preserve_subspace(parent_weight, parent_bias, continuation_weight, center, basis):
    delta = continuation_weight.astype(np.float64) - parent_weight
    residual = delta - (delta @ basis) @ basis.T
    weight = (parent_weight + residual).astype(np.float32)
    bias = (parent_bias - residual @ center).astype(np.float32)
    return weight, bias


def endpoint_pin(path, record):
    return CheckpointPin(path, record["weights_sha256"], record["config_sha256"])


def build(args, data, profile_path):
    import torch

    if sha(args.lineage) != args.lineage_sha256:
        raise ValueError("Prism source interpolation receipt changed")
    lineage = json.loads(args.lineage.read_text())
    profile = read_profile(profile_path)
    parent = endpoint_pin(profile["connector"], lineage["parent"])
    continuation = endpoint_pin(args.continuation, lineage["continuation"])
    recipe = NativeRecipePin(args.recipe, sha(args.recipe))
    _, abi, left, right, base, candidate = _read_native_pair(parent, continuation, recipe)
    if (abi, left, right) != (lineage["abi"], lineage["parent"], lineage["continuation"]):
        raise ValueError("Prism source endpoints differ from the interpolation receipt")

    speech = [row for row in data[1] if row.target_kind not in AUDITORY] + data[3]
    center, basis, explained, anchor_hashes, frame_count = principal_speech_directions(
        row.features.to(dtype=torch.float32).numpy() for row in speech
    )
    args.out.mkdir(mode=0o700)
    result = {
        "schema": SCHEMA, "recipe_sha256": recipe.sha256, "profile_sha256": sha(profile_path),
        "parent": left, "continuation": right, "source_lineage_sha256": args.lineage_sha256,
        "training_feature_sha256": anchor_hashes, "training_frames": frame_count, "candidates": [],
    }
    base_weight, base_bias = base["projection.weight"], base["projection.bias"]
    unrestricted_norm = np.linalg.norm(candidate["projection.weight"] - base_weight)
    if not unrestricted_norm > 0:
        raise ValueError("speech-subspace control requires a nonzero weight update")
    connector = load_acoustic_connector(parent.path, device="cpu", dtype=torch.float32)
    for variance in PROTECTED_VARIANCE:
        rank = int(np.searchsorted(explained, variance)) + 1
        protected = basis[:, :rank]
        weight, bias = preserve_subspace(base_weight, base_bias, candidate["projection.weight"], center, protected)
        drift = weight.astype(np.float64) - base_weight
        subspace_error = float(np.max(np.abs(drift @ protected)))
        center_error = float(np.max(np.abs(drift @ center + bias - base_bias)))
        if not np.isfinite(weight).all() or not np.isfinite(bias).all() or max(subspace_error, center_error) > 1e-5:
            raise ValueError("exported affine weights do not preserve the anchored speech subspace")
        with torch.no_grad():
            connector.projection.weight.copy_(torch.from_numpy(weight))
            connector.projection.bias.copy_(torch.from_numpy(bias))
        name = f"speech-pca-{int(variance * 100)}"
        arm = {"directory": name, "protected_variance": variance, "rank": rank,
               "actual_variance": float(explained[rank - 1]),
               "protected_direction_max_error": subspace_error, "speech_mean_max_error": center_error,
               "fraction_of_unrestricted_weight_delta": float(np.linalg.norm(drift) / unrestricted_norm)}
        destination = args.out / name
        save_bridge_checkpoint(destination, connector, manifest={
            "schema": SCHEMA, "recipe_sha256": recipe.sha256, "parent": left, "continuation": right, **arm,
        })
        result["candidates"].append({**arm, "weights_sha256": sha(destination / "bridge.safetensors"),
                                     "config_sha256": sha(destination / "bridge_config.json")})
    save(args.out / "receipt.json", result)


def calibrate(args, groups, profile_path):
    import torch

    if sha(args.receipt) != args.receipt_sha256:
        raise ValueError("projected connector receipt changed")
    manifest = json.loads(args.receipt.read_text())
    if (manifest["schema"] != SCHEMA or manifest["recipe_sha256"] != sha(args.recipe)
            or manifest["profile_sha256"] != sha(profile_path)
            or tuple(row["protected_variance"] for row in manifest["candidates"]) != PROTECTED_VARIANCE):
        raise ValueError("projected connector receipt does not match the calibration inputs")
    if set(groups) != set(RETENTION + AUDITORY) or any(not items for items in groups.values()):
        raise ValueError("calibration requires all six protected and auditory groups")
    profile = read_profile(profile_path)
    arms = [
        ("parent", endpoint_pin(profile["connector"], manifest["parent"])),
        ("continuation", endpoint_pin(args.continuation, manifest["continuation"])),
        *((row["directory"], endpoint_pin(args.receipt.parent / row["directory"], row))
          for row in manifest["candidates"]),
    ]
    for _, pin in arms:
        if (sha(pin.path / "bridge.safetensors") != pin.weights_sha256
                or sha(pin.path / "bridge_config.json") != pin.config_sha256):
            raise ValueError("calibration connector weights or configuration changed")
    args.out.mkdir(mode=0o700)
    profile["qwen4"] = {**profile["qwen4"], "host_expert_layers": 0}
    configure_scoped_cuda(args.cuda_memory_limit_mib)
    backplane, runtime = _load_backplane(profile, None)
    save(args.out / "ready.json", runtime)
    reports = []
    for name, pin in arms:
        start = perf_counter()
        bridge = load_acoustic_connector(pin.path, device="cuda:0", dtype=torch.float32)
        scores = {}
        with torch.inference_mode():
            for group, rows in groups.items():
                scores[group] = group_losses(backplane, bridge, rows)
                print(json.dumps({"arm": name, "group": group, "mean_loss": mean(scores[group])}), flush=True)
        arm = {"id": name, "weights_sha256": pin.weights_sha256, "mean_loss": {key: mean(x) for key, x in scores.items()},
               "per_example_loss": scores, "elapsed_s": perf_counter() - start}
        save(args.out / f"{name}.json", arm)
        reports.append(arm)
    baseline = reports[0]["mean_loss"]
    eligible = [arm for arm in reports[2:] if
                all(arm["mean_loss"][name] <= baseline[name] for name in RETENTION) and
                all(arm["mean_loss"][name] < baseline[name] for name in AUDITORY)]
    chosen = min(eligible, default=None, key=lambda arm: mean(arm["mean_loss"][name] for name in AUDITORY))
    save(args.out / "summary.json", {
        "scope": "supervised loss on the original pinned calibration groups with full expert residency",
        "receipt_sha256": args.receipt_sha256, "runtime": runtime,
        "group_sources": {name: [row.source_id for row in items] for name, items in groups.items()},
        "selection": "Both auditory losses improve, all four retention losses must stay at or below the parent.",
        "selected": chosen["id"] if chosen else None, "arms": reports,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    export = modes.add_parser("prepare", help="Export the speech-anchored affine controls")
    evaluate = modes.add_parser("calibrate", help="Run all pinned controls on one broker-scoped CUDA device")
    for mode in (export, evaluate):
        for arg in ("recipe", "continuation", "esc50", "fsdd", "out"):
            mode.add_argument(f"--{arg}", type=Path, required=True)
    export.add_argument("--lineage", type=Path, required=True)
    export.add_argument("--lineage-sha256", required=True)
    evaluate.add_argument("--receipt", type=Path, required=True)
    evaluate.add_argument("--receipt-sha256", required=True)
    evaluate.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    args = parser.parse_args()
    data, inputs = build_examples(args.recipe, args.esc50, args.fsdd)
    if args.mode == "prepare":
        build(args, data, inputs["profile"])
    else:
        calibrate(args, data[4], inputs["profile"])


if __name__ == "__main__":
    main()
