"""Learn native timing and acoustic frame corrections on actual retimed history."""

import torch
from torch import nn

from .duration_readout import DurationReadout


class JointDurationReadout(nn.Module):
    """Shared style-conditioned timing and native latent readouts."""

    def __init__(self, width: int, channels: int, controls: int, rank: int, advance_classes: int = 4, *, frame_context: bool = False):
        super().__init__()
        self.duration = DurationReadout(width, controls, rank, advance_classes)
        self.down = nn.Linear(width + 3, rank, bias=False)
        self.style = nn.Linear(controls, rank, bias=False)
        self.up = nn.Linear(rank, channels, bias=False)
        self.frame_down = nn.Linear(channels, rank, bias=False) if frame_context else None
        nn.init.zeros_(self.up.weight)

    def frames(self, hidden, state, control, original, scale, center=None):
        features = torch.cat((hidden.float(), state.float()), dim=-1)
        projected = self.down(features)
        if self.frame_down is not None:
            if center is None:
                raise ValueError("Native frame context requires its original normalization center")
            projected = projected + self.frame_down((original.float() - center) / scale)
        correction = self.up(projected.tanh() * self.style(control.float()))
        return torch.where(control.ne(0).any(dim=-1, keepdim=True),
                           original.float() + correction * scale, original.float())
