"""Load frozen native Qwen3-Omni towers from a local sharded snapshot."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from pathlib import Path


def load_bf16_tower(snapshot: Path, weight_map: dict, prefix: str, tower):
    import torch
    from safetensors import safe_open

    by_shard = defaultdict(list)
    for key, shard in weight_map.items():
        if key.startswith(prefix):
            by_shard[shard].append(key)
    tensors = {}
    for shard, keys in by_shard.items():
        if Path(shard).name != shard:
            raise ValueError(f"invalid native tower shard name {shard!r}")
        with safe_open(snapshot / shard, framework="pt", device="cpu") as reader:
            for key in keys:
                tensor = reader.get_tensor(key)
                if tensor.dtype != torch.bfloat16:
                    raise ValueError(f"unexpected donor dtype for {key}: {tensor.dtype}")
                tensors[key.removeprefix(prefix)] = tensor
    tower.load_state_dict(tensors, strict=True)
    return tower.eval().requires_grad_(False), len(tensors)


def load_pinned_omni_audio_tower(snapshot: Path, pins: dict, *, device):
    import torch
    from transformers import AutoConfig
    from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import Qwen3OmniMoeAudioEncoder

    index = snapshot / "model.safetensors.index.json"
    for path, expected in ((index, pins["index_sha256"]), (snapshot / "config.json", pins["config_sha256"]),
                           (snapshot / "preprocessor_config.json", pins["preprocessor_sha256"])):
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"pinned native Qwen3-Omni source mismatch for {path.name}")
    weight_map = json.loads(index.read_text())["weight_map"]
    prefix = "thinker.audio_tower."
    shards = {shard for key, shard in weight_map.items() if key.startswith(prefix)}
    if not shards or shards != pins["shards"].keys() or any(Path(shard).name != shard for shard in shards):
        raise ValueError("the Qwen3-Omni audio tensor index and explicit shard pins differ")
    for shard, expected in pins["shards"].items():
        with (snapshot / shard).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"pinned native Qwen3-Omni audio shard mismatch for {shard}")
    config = AutoConfig.from_pretrained(snapshot, local_files_only=True)
    if config.model_type != "qwen3_omni_moe":
        raise ValueError("the pinned snapshot is not a native Qwen3-Omni model")
    config = config.thinker_config.audio_config
    config._attn_implementation = "eager"
    tower = Qwen3OmniMoeAudioEncoder(config).to(device, torch.bfloat16)
    return load_bf16_tower(snapshot, weight_map, prefix, tower)
