"""Compare pinned Prism connector blends on the original calibration groups."""

from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from math import isfinite
from pathlib import Path
from statistics import mean
from time import perf_counter

from fit_prism_paired_auditory import build_examples
from training_suite.sophon_native_server import _load_backplane, configure_scoped_cuda, read_profile
from training_suite.training.acoustic_projection import load_acoustic_connector


AUDITORY = ("esc50", "fsdd")
RETENTION = ("entity_first_response", "entity_transcript", "entity_tool_continuation", "acoustic_abstention")


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def save(path, report):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def verify_input(recipe, receipt, expected, continuation, roots):
    if sha(receipt) != expected:
        raise ValueError("connector comparison receipt changed")
    export = json.loads(receipt.read_text())
    if export["continuation"]["training_input_sha256"] != sha(recipe):
        raise ValueError("connector continuation and calibration recipe differ")
    data, inputs = build_examples(recipe, *roots)
    groups = data[4]
    if set(groups) != set(RETENTION + AUDITORY) or any(not rows for rows in groups.values()):
        raise ValueError("connector comparison requires all six fixed calibration groups")
    if sha(inputs["profile"]) != export["abi"]["native_profile_sha256"]:
        raise ValueError("connector calibration profile differs from the archived lineage")
    profile = read_profile(inputs["profile"])
    if sha(profile["model"] / "config.json") != export["abi"]["model_config_sha256"]:
        raise ValueError("calibration model configuration changed")
    candidates = [
        (0.0, profile["connector"], export["parent"]),
        *((row["continuation_fraction_float32"], receipt.parent / row["directory"], row)
          for row in export["candidates"]),
        (1.0, continuation, export["continuation"]),
    ]
    if [alpha for alpha, _, _ in candidates] != [0.0, 0.25, 0.5, 0.75, 1.0]:
        raise ValueError("connector calibration requires the three predefined blends and both endpoints")
    for _, directory, pin in candidates:
        if sha(directory / "bridge.safetensors") != pin["weights_sha256"]:
            raise ValueError("connector weights changed")
        if sha(directory / "bridge_config.json") != pin["config_sha256"]:
            raise ValueError("connector configuration changed")
    return profile, groups, candidates


def group_losses(backplane, connector, cases):
    values = []
    for case in cases:
        features = case.features.to(device="cuda:0", dtype=next(connector.parameters()).dtype)[None]
        span = connector(features)
        packed = backplane.pack(case.messages, span, tools=case.tools,
                                audio_index=case.audio_index, response=case.response)
        value = float(backplane.supervised_loss(packed))
        if not isfinite(value):
            raise ValueError("nonfinite calibration loss")
        values.append(value)
    return values


def select(reports):
    baseline = reports[0]["mean_loss"]
    eligible = [
        arm for arm in reports[1:-1]
        if all(arm["mean_loss"][name] <= baseline[name] for name in RETENTION)
        and all(arm["mean_loss"][name] < baseline[name] for name in AUDITORY)
    ]
    if not eligible:
        return None
    best = min(eligible, key=lambda arm: (mean(arm["mean_loss"][name] for name in AUDITORY), arm["alpha"]))
    return best["alpha"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("recipe", "receipt", "continuation", "esc50", "fsdd", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--receipt-sha256", required=True)
    parser.add_argument("--cuda-memory-limit-mib", type=int)
    parser.add_argument("--resident", action="store_true", help="Keep all frozen experts on the leased device")
    args = parser.parse_args()
    profile, groups, candidates = verify_input(
        args.recipe, args.receipt, args.receipt_sha256, args.continuation, (args.esc50, args.fsdd),
    )
    args.out.mkdir(mode=0o700, exist_ok=False)
    report = {"scope": "validation supervised loss on pinned cached audio features",
              "selection": "Require no loss increase in any retention group and a decrease in each auditory group.",
              "recipe_sha256": sha(args.recipe), "export_sha256": args.receipt_sha256,
              "group_sources": {name: [row.source_id for row in rows] for name, rows in groups.items()},
              "candidates": [alpha for alpha, _, _ in candidates]}
    save(args.out / "preflight.json", report)
    if args.cuda_memory_limit_mib is None:
        return

    import torch

    if args.resident:
        profile["qwen4"] = {**profile["qwen4"], "host_expert_layers": 0}
    configure_scoped_cuda(args.cuda_memory_limit_mib)
    backplane, runtime = _load_backplane(profile, None)
    report["runtime"] = runtime
    save(args.out / "ready.json", runtime)
    results = []
    for alpha, directory, pin in candidates:
        start = perf_counter()
        connector = load_acoustic_connector(directory, device="cuda:0", dtype=torch.float32)
        losses = {}
        with torch.inference_mode():
            for group, rows in groups.items():
                losses[group] = group_losses(backplane, connector, rows)
                print(json.dumps({"alpha": alpha, "group": group, "cases": len(rows),
                                  "mean_loss": mean(losses[group])}), flush=True)
        arm = {"alpha": alpha, "weights_sha256": pin["weights_sha256"], "per_example_loss": losses,
               "mean_loss": {name: mean(values) for name, values in losses.items()},
               "elapsed_s": perf_counter() - start}
        save(args.out / f"arm-{alpha}.json", arm)
        results.append(arm)
    save(args.out / "summary.json", {**report, "arms": results, "selected_alpha": select(results)})


if __name__ == "__main__":
    main()
