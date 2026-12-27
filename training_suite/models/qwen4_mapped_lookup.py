"""Retain native Qwen4 PLE lookups in their file-backed BF16 shards during fitting."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn


class MappedLookup(nn.Module):
    def __init__(self, shards):
        super().__init__()
        if not shards or any(s.ndim != 2 or s.shape != shards[0].shape or s.dtype != shards[0].dtype
                             or s.device.type != "cpu" or s.requires_grad for s in shards):
            raise ValueError("expected equally sized frozen host embedding shards")
        self.shards = tuple(shards)
        self.rows, self.width = shards[0].shape

    @property
    def weight(self):
        # The original NGramEmbedding uses weight.device to route the indices.
        return self.shards[0]

    def forward(self, ids):
        flat = ids.reshape(-1)
        index = torch.div(flat, self.rows, rounding_mode="floor")
        result = self.weight.new_empty((flat.numel(), self.width))
        for shard in index.unique().tolist():
            if not 0 <= shard < len(self.shards):
                raise IndexError("invalid native ngram index")
            positions = (index == shard).nonzero(as_tuple=True)[0]
            source = flat[positions] - shard * self.rows
            result[positions] = self.shards[shard].index_select(0, source)
        return result.view(*ids.shape, self.width)


def map_frozen_lookups(model, snapshot: Path):
    """Replace only the frozen CPU table, preserving the native indexing and all gradients."""
    from safetensors import safe_open

    index = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    count = model.config.split_ngram_parts
    total = 0
    for layer in model.config.ple_layer_ids:
        module = model.model.layers[layer - 1].ple.ple_embedding
        original = module.ngram_embedding.weight
        if original.device.type != "cpu" or original.requires_grad:
            raise ValueError("expected a frozen CPU ngram table")
        prefix = f"model.language_model.layers.{layer - 1}.ple.ple_embedding.ngram_embedding"
        keys = [f"{prefix}.shard_{i}.weight" for i in range(count)]
        shards = [None] * count
        for filename in sorted({index[k] for k in keys}):
            with safe_open(snapshot / filename, framework="pt", device="cpu") as source:
                for i, key in enumerate(keys):
                    if index[key] == filename:
                        shards[i] = source.get_tensor(key)
        lookup = MappedLookup(shards)
        if (count * lookup.rows, lookup.width) != original.shape or lookup.weight.dtype != original.dtype:
            raise ValueError("mapped table differs from the loaded native shape")
        # Confirm the order used by the checkpoint converter before replacing
        # the contiguous table. Compare across every shard boundary.
        positions = torch.arange(count) * lookup.rows
        positions = torch.cat([positions, positions + lookup.rows // 2, positions + lookup.rows - 1])
        if not torch.equal(lookup(positions), original.index_select(0, positions)):
            raise ValueError("mapped native ngram values differ from the loaded table")
        total += original.nbytes
        module.ngram_embedding = lookup
        del original
    return total
