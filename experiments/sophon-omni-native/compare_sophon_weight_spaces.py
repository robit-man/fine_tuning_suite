"""Audit exact tensor identity and sampled LoRA reconstruction on CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open


def open_shards(stack: ExitStack, root: Path, index: Path):
    mapping = json.loads(index.read_text())["weight_map"]
    readers = {}
    for name in sorted(set(mapping.values())):
        path = root / name.removeprefix("./")
        if path.is_file():
            readers[name] = stack.enter_context(safe_open(path, framework="pt", device="cpu"))
    return mapping, readers


def sampled_delta(base, adapted):
    """Scale-independent sampled difference for matching storage layouts."""
    indices = torch.linspace(0, base.numel() - 1, min(base.numel(), 8192), dtype=torch.int64)
    old = base.reshape(-1)[indices].float()
    new = adapted.reshape(-1)[indices].float()
    relative = (new - old).norm() / old.norm().clamp_min(1e-12)
    return indices, old, new, float(relative)


def compare_adapter_target(adapter, name, base, adapted, indices, old, *, rank: int, scaling: float):
    if adapter is None or base.ndim != 2 or not name.endswith(".weight"):
        return None
    member = "base_model.model." + name.removesuffix(".weight")
    key_a, key_b = member + ".lora_A.weight", member + ".lora_B.weight"
    keys = adapter.keys()
    if key_a not in keys or key_b not in keys:
        return None
    a, b = adapter.get_tensor(key_a).float(), adapter.get_tensor(key_b).float()
    rows, columns = base.shape
    if a.shape != (rank, columns) or b.shape != (rows, rank):
        raise ValueError(f"LoRA shape disagrees with its declared base target: {name}")
    row_index = indices // columns
    column_index = indices % columns
    update = (b[row_index] * a[:, column_index].T).sum(dim=1) * scaling
    predicted = (old + update).to(adapted.dtype).float()
    observed = adapted.reshape(-1)[indices].float()
    return {
        "exact_sample_fraction": float((predicted == observed).float().mean()),
        "max_absolute_error": float((predicted - observed).abs().max()),
        "relative_error": float((predicted - observed).norm() / (observed - old).norm().clamp_min(1e-12)),
    }


def reconstruct_fp8(adapter, name, base, compressed, row_scales, scaling: float) -> dict:
    """Compare a documented LoRA merge against the released per-output-channel FP8 weights."""
    if base.shape != compressed.shape or base.ndim != 2 or compressed.dtype != torch.float8_e4m3fn:
        raise ValueError(f"unexpected compressed tensor layout: {name}")
    rows, columns = base.shape
    if row_scales.shape != (rows, 1) or not bool((row_scales > 0).all()):
        raise ValueError(f"invalid compressed tensor scale: {name}")
    key = "base_model.model." + name.removesuffix(".weight")
    a = adapter.get_tensor(key + ".lora_A.weight").float()
    b = adapter.get_tensor(key + ".lora_B.weight").float()
    rank = a.shape[0]
    if a.shape != (rank, columns) or b.shape != (rows, rank):
        raise ValueError(f"incompatible adapter target: {name}")
    sample = torch.linspace(0, rows * columns - 1, 1024, dtype=torch.int64)
    r, c = sample // columns, sample % columns
    old = base[r, c].float()
    scale = row_scales[r, 0].float()
    observed = compressed.view(torch.uint8)[r, c].view(compressed.dtype).float()
    merged = (old + scaling * (b[r] * a[:, c].T).sum(dim=1)).to(base.dtype).float()
    limit = torch.finfo(compressed.dtype).max
    baseline = (old / scale).clamp(-limit, limit).to(compressed.dtype).float()
    candidate = (merged / scale).clamp(-limit, limit).to(compressed.dtype).float()
    normalization = (observed * scale).norm().clamp_min(1e-12)
    return {
        "name": name, "adapter_rank": rank, "sample_count": sample.numel(),
        "base_fp8_exact_fraction": float((baseline == observed).float().mean()),
        "merged_fp8_exact_fraction": float((candidate == observed).float().mean()),
        "base_relative_dequantized_l2": float(((baseline - observed) * scale).norm() / normalization),
        "merged_relative_dequantized_l2": float(((candidate - observed) * scale).norm() / normalization),
    }


def compare(args) -> dict:
    groups = defaultdict(Counter)
    with ExitStack() as stack:
        base, base_shards = open_shards(stack, args.base, args.base_index)
        adapted, adapted_shards = open_shards(stack, args.adapted, args.adapted_index)
        adapter = stack.enter_context(safe_open(args.adapter, framework="pt", device="cpu")) if args.adapter else None
        rank = 0
        scaling = 0.0
        if args.fp8_scale is not None:
            config = json.loads((args.adapted / "config.json").read_text())["quantization_config"]
            quant = config["config_groups"]["group_0"]["weights"]
            if config["format"] != "float-quantized" or quant != {
                "num_bits": 8, "type": "float", "strategy": "channel", "symmetric": True, "dynamic": False,
            }:
                raise ValueError("expected per-output-channel symmetric FP8 weights")
        elif adapter is not None:
            config = json.loads(args.adapter_config.read_text())
            rank = int(config["r"])
            if rank <= 0 or config.get("use_rslora") or config.get("use_dora") or config.get("rank_pattern"):
                raise ValueError("this audit supports uniform rank and standard LoRA only")
            scaling = float(config["lora_alpha"]) / rank
        changes = []
        reconstructed = []
        fp8 = []
        for name in sorted(base.keys() | adapted.keys()):
            group = groups[name.split(".", 1)[0]]
            if name not in base:
                group["adapted_only"] += 1
                continue
            if name not in adapted:
                group["base_only"] += 1
                continue
            old_reader, new_reader = base_shards.get(base[name]), adapted_shards.get(adapted[name])
            if old_reader is None or new_reader is None:
                group["shard_unavailable"] += 1
                continue
            a, b = old_reader.get_slice(name), new_reader.get_slice(name)
            if a.get_shape() != b.get_shape() or a.get_dtype() != b.get_dtype():
                group["shape_or_dtype_mismatch"] += 1
                if args.fp8_scale is not None and b.get_dtype() == "F8_E4M3":
                    scale_key = name.removesuffix(".weight") + ".weight_scale"
                    fp8.append(reconstruct_fp8(
                        adapter, name, old_reader.get_tensor(name), new_reader.get_tensor(name),
                        adapted_shards[adapted[scale_key]].get_tensor(scale_key), args.fp8_scale,
                    ))
                continue
            old, new = old_reader.get_tensor(name), new_reader.get_tensor(name)
            if torch.equal(old.reshape(-1).view(torch.uint8), new.reshape(-1).view(torch.uint8)):
                group["byte_identical"] += 1
            else:
                group["changed"] += 1
                if old.is_floating_point() and old.numel():
                    indices, samples, _, relative = sampled_delta(old, new)
                    changes.append({"name": name, "dtype": a.get_dtype(), "relative_sampled_l2": relative})
                    reconstructed_delta = compare_adapter_target(
                        adapter, name, old, new, indices, samples, rank=rank, scaling=scaling,
                    )
                    if reconstructed_delta is not None:
                        reconstructed.append({"name": name, **reconstructed_delta})
        return {
            "schema": "robit.sophon-weight-space-audit.v1", "mode": "offline_cpu",
            "base_index_sha256": hashlib.sha256(args.base_index.read_bytes()).hexdigest(),
            "adapted_index_sha256": hashlib.sha256(args.adapted_index.read_bytes()).hexdigest(),
            "base_shards_available": len(base_shards), "base_shards_in_index": len(set(base.values())),
            "adapted_shards_available": len(adapted_shards), "adapted_shards_in_index": len(set(adapted.values())),
            "tensor_counts_by_prefix": dict(groups),
            "largest_sampled_deltas": sorted(changes, key=lambda row: row["relative_sampled_l2"], reverse=True)[:20],
            "adapter_targets_tested": len(reconstructed), "sampled_adapter_reconstruction": reconstructed,
            "fp8_reconstruction": {
                "documented_scale": args.fp8_scale,
                "documentation_sha256": hashlib.sha256(args.merge_evidence.read_bytes()).hexdigest(),
                "targets": fp8,
            } if fp8 else None,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for asset in ("base", "base-index", "adapted", "adapted-index", "out"):
        parser.add_argument(f"--{asset}", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--adapter-config", type=Path)
    parser.add_argument("--fp8-scale", type=float, help="LoRA multiplier documented by the upstream release")
    parser.add_argument("--merge-evidence", type=Path, help="Upstream document establishing the LoRA multiplier")
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if args.fp8_scale is not None:
        if not args.adapter or args.adapter_config or not args.merge_evidence or not 0 < args.fp8_scale < 1_000:
            parser.error("FP8 audit requires adapter tensors, a positive scale and merge evidence")
    elif (args.adapter is None) != (args.adapter_config is None) or args.merge_evidence is not None:
        parser.error("choose both an adapter and its configuration")
    if args.out.exists():
        parser.error("comparison receipt already exists")
    torch.set_num_threads(args.cpu_threads)
    result = compare(args)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({
        **{key: value for key, value in result.items() if key not in {"sampled_adapter_reconstruction", "fp8_reconstruction"}},
        "fp8_targets_tested": len((result["fp8_reconstruction"] or {}).get("targets", [])),
    }))


if __name__ == "__main__":
    main()
