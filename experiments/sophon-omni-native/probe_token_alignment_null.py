"""Measure held-out token-space alignment against shuffled fit and CKA controls."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from gguf import GGUFReader, dequantize

from training_suite.training.bridge_initialization import (
    _fit_affine_ridge,
    _score,
    _selected_embeddings,
    aligned_token_ids,
)


def compare(source: Path, target: Path, *, train_count: int, test_count: int, seed: int, ridge: float) -> dict:
    started = time.monotonic()
    source_gguf, target_gguf = GGUFReader(str(source)), GGUFReader(str(target))
    source_ids, target_ids, shared = aligned_token_ids(
        source_gguf, target_gguf, max_tokens=train_count, holdout_tokens=test_count, seed=seed,
    )
    if len(source_ids) != train_count + test_count:
        raise ValueError("the two token tables do not contain enough matched rows")
    x = torch.from_numpy(_selected_embeddings(source_gguf, source_ids, dequantize, np))
    y = torch.from_numpy(_selected_embeddings(target_gguf, target_ids, dequantize, np))
    loaded_s = time.monotonic() - started
    x_train, x_test = x.split([train_count, test_count])
    y_train, y_test = y.split([train_count, test_count])
    generator = torch.Generator(device="cpu").manual_seed(seed)
    shuffled_y = y_train[torch.randperm(train_count, generator=generator)]
    mapping, offset = _fit_affine_ridge(x_train, y_train, ridge=ridge, torch=torch)
    shuffled_map, shuffled_offset = _fit_affine_ridge(x_train, shuffled_y, ridge=ridge, torch=torch)
    source_centered = x_test - x_test.mean(dim=0)
    target_centered = y_test - y_test.mean(dim=0)
    kx, ky = source_centered @ source_centered.T, target_centered @ target_centered.T
    denominator = kx.norm() * ky.norm()
    alignment = float((kx * ky).sum() / denominator)
    shuffled_cka = []
    for _ in range(8):
        permutation = torch.randperm(test_count, generator=generator)
        shuffled_cka.append(float((kx * ky[permutation][:, permutation]).sum() / denominator))
    return {
        "schema": "robit.sophon-token-space-alignment-null.v1", "device": "cpu",
        "seed": seed, "ridge": ridge, "shared_tokens": shared,
        "training_tokens": train_count, "heldout_tokens": test_count,
        "selected_row_load_s": loaded_s, "elapsed_s": time.monotonic() - started,
        "paired_fit_holdout": _score(x_test, y_test, mapping, offset, torch=torch),
        "shuffled_fit_holdout": _score(x_test, y_test, shuffled_map, shuffled_offset, torch=torch),
        "mean_baseline_holdout": _score(x_test, y_test, torch.zeros_like(mapping), y_train.mean(dim=0), torch=torch),
        "paired_linear_cka": alignment, "shuffled_linear_cka": shuffled_cka,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cpu-threads", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.cpu_threads)
    report = compare(args.source, args.target, train_count=16_384, test_count=2_048, seed=42, ridge=1e-3)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
