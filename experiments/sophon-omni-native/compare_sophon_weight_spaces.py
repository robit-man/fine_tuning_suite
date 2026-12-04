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


def compare(args) -> dict:
    groups = defaultdict(Counter)
    with ExitStack() as stack:
        base, base_shards = open_shards(stack, args.base, args.base_index)
        adapted, adapted_shards = open_shards(stack, args.adapted, args.adapted_index)
        adapter = stack.enter_context(safe_open(args.adapter, framework="pt", device="cpu")) if args.adapter else None
        rank = 0
        scaling = 0.0
        if adapter is not None:
            config = json.loads(args.adapter_config.read_text())
            rank = int(config["r"])
            if rank <= 0 or config.get("use_rslora") or config.get("use_dora") or config.get("rank_pattern"):
                raise ValueError("this audit supports uniform rank and standard LoRA only")
            scaling = float(config["lora_alpha"]) / rank
        changes = []
        reconstructed = []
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
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for asset in ("base", "base-index", "adapted", "adapted-index", "out"):
        parser.add_argument(f"--{asset}", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--adapter-config", type=Path)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if (args.adapter is None) != (args.adapter_config is None):
        parser.error("choose both an adapter and its configuration")
    if args.out.exists():
        parser.error("comparison receipt already exists")
    torch.set_num_threads(args.cpu_threads)
    result = compare(args)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "sampled_adapter_reconstruction"}))


if __name__ == "__main__":
    main()
