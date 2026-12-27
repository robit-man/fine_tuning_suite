"""Load a bounded low-rank update into Qwen4's own attention projections."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from training_suite.models.qwen4_video_backplane import check_digest


SCHEMA = "robit.qwen4.attention-lora.v1"


class Qwen4LowRankLinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.gain = alpha / rank
        self.enabled = True
        self.reference = None
        self.down = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device, dtype=torch.float32))
        self.up = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.down, a=5 ** 0.5)

    def forward(self, values):
        base = self.base(values)
        if not self.enabled:
            return base
        down, up = self.reference if self.reference is not None else (self.down, self.up)
        update = F.linear(F.linear(values.float(), down), up)
        return base + (update * self.gain).to(dtype=base.dtype)


def attention_output_targets(model, depth: int) -> list[str]:
    layers = model.config.layer_types
    if type(depth) is not int or not 0 < depth <= len(layers):
        raise ValueError("invalid Qwen4 adapter depth")
    output_layers = {"linear_attention": "linear_attn.out_proj", "indexed_attention": "self_attn.o_proj"}
    return [f"model.layers.{i}.{output_layers[layers[i]]}" for i in range(len(layers) - depth, len(layers))]


def install_adapter(model, depth: int, rank: int, alpha: float, *, full_attention_only=False) -> dict[str, Qwen4LowRankLinear]:
    if type(rank) is not int or not 0 < rank <= 256 or not 0 < alpha <= 512:
        raise ValueError("invalid Qwen4 low-rank adapter scale")
    if full_attention_only:
        # Qwen3.5 linear attention uses an additional value-head permutation
        # in GGUF. Only full attention outputs have identical tensor layouts.
        indices = [i for i, kind in enumerate(model.config.layer_types) if kind == "full_attention"]
        if not 0 < depth <= len(indices):
            raise ValueError("invalid full attention adapter depth")
        targets = [f"model.layers.{i}.self_attn.o_proj" for i in indices[-depth:]]
    else:
        targets = attention_output_targets(model, depth)
    originals = {name: model.get_submodule(name) for name in targets}
    if any(type(layer) is not nn.Linear or layer.weight.requires_grad for layer in originals.values()):
        raise ValueError("the Qwen4 adapter requires the original frozen linear outputs")
    adapters = {name: Qwen4LowRankLinear(layer, rank, alpha) for name, layer in originals.items()}
    for name, adapter in adapters.items():
        owner, _, field = name.rpartition(".")
        setattr(model.get_submodule(owner), field, adapter)
    return adapters


def adapter_parameters(adapters):
    return {f"{name}.{part}": getattr(layer, part) for name, layer in adapters.items() for part in ("down", "up")}


def load_attention_adapter(model, model_dir: Path, path: Path, digest: str, *, replace_targets=None):
    """Load a verified adapter or replace the tensors of a matching loaded adapter."""
    from safetensors import safe_open

    check_digest(path, digest, artifact="Qwen4 adapter")
    with safe_open(path, framework="pt", device="cpu") as weights:
        metadata = weights.metadata() or {}
        if metadata.get("schema") != SCHEMA:
            raise ValueError("unsupported Qwen4 adapter artifact")
        check_digest(model_dir / "model.safetensors.index.json", metadata["base_index_sha256"], artifact="Qwen4 base index")
        check_digest(model_dir / "config.json", metadata["base_config_sha256"], artifact="Qwen4 base config")
        depth, rank, alpha = (json.loads(metadata[field]) for field in ("depth", "rank", "alpha"))
        targets = attention_output_targets(model, depth)
        if replace_targets is not None and list(replace_targets) != targets:
            raise ValueError("replacement adapter must cover exactly the loaded targets")
        if set(weights.keys()) != {f"{name}.{part}" for name in targets for part in ("down", "up")}:
            raise ValueError("Qwen4 adapter target tensors differ from the configured depth")
        if type(rank) is not int or not 0 < rank <= 256:
            raise ValueError("invalid Qwen4 low-rank adapter")
        if type(alpha) not in (int, float) or not 0 < alpha <= 512:
            raise ValueError("invalid Qwen4 low-rank adapter scale")
        tensors = {name: weights.get_tensor(name) for name in weights.keys()}
    adapters = {}
    for name in targets:
        layer = model.get_submodule(name)
        if replace_targets is not None:
            if (type(layer) is not Qwen4LowRankLinear or layer.down.shape[0] != rank
                    or layer.gain != alpha / rank or not layer.enabled):
                raise ValueError(f"replacement adapter must match the enabled rank and scale at {name}")
            adapters[name] = layer
            layer = layer.base
        if type(layer) is not nn.Linear or layer.weight.requires_grad:
            raise ValueError("the Qwen4 adapter requires the original frozen linear outputs")
        expected = {"down": (rank, layer.in_features), "up": (layer.out_features, rank)}
        for part, shape in expected.items():
            value = tensors[f"{name}.{part}"]
            if value.dtype != torch.float32 or value.shape != shape or not torch.isfinite(value).all():
                raise ValueError(f"invalid Qwen4 adapter tensor: {name}.{part}")
    if replace_targets is None:
        adapters = install_adapter(model, depth, rank, alpha)
    with torch.no_grad():
        for name, parameter in adapter_parameters(adapters).items():
            parameter.copy_(tensors[name])
    for layer in adapters.values():
        layer.requires_grad_(False)
    return targets
