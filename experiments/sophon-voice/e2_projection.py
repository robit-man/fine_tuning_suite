"""Low-band corrections to the native E2 velocity projection."""

import torch
from torch import nn
from torch.nn import functional as F


PACKET_FRAMES = 16


class ProjectionCorrection(nn.Module):
    """Apply a shared correction and an optional term near a full packet's trailing edge."""

    def __init__(self, original, delta, strength, *, edge_frames=0):
        super().__init__()
        self.original = original.requires_grad_(False)
        weight = delta["weight_delta"]
        bias = delta["bias_delta"]
        if (weight.ndim != 2 or bias.shape != weight.shape[:1] or not 0 < len(bias) <= original.out_features
                or weight.shape[1] != original.in_features):
            raise ValueError("Correction must match the native projection's low-band geometry")
        if not isinstance(edge_frames, int) or not 0 <= edge_frames < PACKET_FRAMES:
            raise ValueError("Trailing-edge support must fit within a full native packet")
        self.weight_delta = nn.Parameter(weight * strength)
        self.bias_delta = nn.Parameter(bias * strength)
        self.edge_frames = edge_frames
        if self.edge_frames:
            edge_weight = delta.get("edge_weight_delta", torch.zeros_like(weight))
            edge_bias = delta.get("edge_bias_delta", torch.zeros_like(bias))
            if edge_weight.shape != weight.shape or edge_bias.shape != bias.shape:
                raise ValueError("Trailing-edge correction must match the shared projection geometry")
            self.edge_weight_delta = nn.Parameter(edge_weight * strength)
            self.edge_bias_delta = nn.Parameter(edge_bias * strength)
            position = torch.arange(1, edge_frames + 1, device=weight.device, dtype=weight.dtype)
            taper = (1. - torch.cos(torch.pi * position / edge_frames)) / 2.
            self.register_buffer("edge_taper", F.pad(taper, (PACKET_FRAMES - edge_frames, 0))[:, None],
                                 persistent=False)

    def forward(self, inputs):
        original = self.original(inputs)
        correction = F.linear(inputs, self.weight_delta, self.bias_delta)
        if self.edge_frames and inputs.shape[-2] == PACKET_FRAMES:
            edge = F.linear(inputs, self.edge_weight_delta, self.edge_bias_delta)
            correction = correction + edge * self.edge_taper
        bands = correction.shape[-1]
        return torch.cat((original[..., :bands] + correction, original[..., bands:]), dim=-1)
