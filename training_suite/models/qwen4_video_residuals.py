"""Low-rank projection of the three Omni DeepStack taps used by Prism."""

from __future__ import annotations

import json

import torch
from torch import nn

from training_suite.models.qwen4_video_backplane import check_digest


SCHEMA = "robit.prism.video-layerwise.v1"
NATIVE_BASE_SCHEMA = "robit.prism.video-native-base-layerwise.v1"


class VideoResidualProjector(nn.Module):
    def __init__(self, tap_width, output_width, rank, *, device):
        super().__init__()
        if type(rank) is not int or not 0 < rank <= min(256, tap_width, output_width):
            raise ValueError("invalid rank for the Prism video residual projector")
        self.tap_width = tap_width
        self.taps = nn.ModuleList(nn.Sequential(
            nn.Linear(tap_width, rank, bias=False, device=device),
            nn.Linear(rank, output_width, bias=False, device=device),
        ) for _ in range(3))
        for tap in self.taps:
            nn.init.zeros_(tap[1].weight)

    def forward(self, features):
        pooled, *taps = features.split(self.tap_width, dim=-1)
        if len(taps) != 3 or any(tap.shape != pooled.shape for tap in taps):
            raise ValueError("layerwise vision requires pooled rows and three aligned visual taps")
        return tuple(project(values.float()) for project, values in zip(self.taps, taps, strict=True))


def load_layerwise_projector(settings, model_root, donor_pins, *, tap_width, output_width, device):
    from safetensors import safe_open

    path = settings["layerwise_projector"]
    check_digest(path, settings["layerwise_projector_sha256"], artifact="Prism layerwise video projector")
    with safe_open(path, framework="pt", device="cpu") as file:
        metadata = file.metadata() or {}
        native_base = settings.get("source") == "qwen4_with_omni_residuals"
        required = {"schema": NATIVE_BASE_SCHEMA if native_base else SCHEMA,
                    "frame_size": str(settings["frame_size"]), "donor_index_sha256": donor_pins["index_sha256"],
                    "vision_shards": json.dumps(settings["shards"], sort_keys=True)}
        if native_base:
            required.update(processor_sha256=settings["processor_sha256"],
                            preprocessor_sha256=settings["preprocessor_sha256"])
        else:
            required["projector_sha256"] = settings["projector_sha256"]
        if any(metadata.get(key) != value for key, value in required.items()):
            raise ValueError("layerwise video artifact differs from the pinned input projection, raster or donor")
        for name, field in (("config.json", "base_config_sha256"),
                            ("model.safetensors.index.json", "base_index_sha256")):
            check_digest(model_root / name, metadata.get(field), artifact="Qwen4 layerwise video base")
        module = VideoResidualProjector(tap_width, output_width, json.loads(metadata["rank"]), device=device)
        expected = module.state_dict()
        if set(file.keys()) != expected.keys():
            raise ValueError("unexpected layerwise video artifact tensor keys")
        state = {name: file.get_tensor(name) for name in expected}
    if any(value.dtype != torch.float32 or value.shape != expected[name].shape or not torch.isfinite(value).all()
           for name, value in state.items()):
        raise ValueError("invalid layerwise video artifact tensor")
    module.load_state_dict(state)
    return module.requires_grad_(False).eval()
