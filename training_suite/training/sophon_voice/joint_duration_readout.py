"""Learn native timing and acoustic frame corrections on actual retimed history."""

import torch
from torch import nn

from .duration_readout import DurationReadout


class JointDurationReadout(nn.Module):
    """Shared style-conditioned timing and native latent readouts."""

    def __init__(self, width: int, channels: int, controls: int, rank: int, advance_classes: int = 4):
        super().__init__()
        self.duration = DurationReadout(width, controls, rank, advance_classes)
        self.down = nn.Linear(width + 3, rank, bias=False)
        self.style = nn.Linear(controls, rank, bias=False)
        self.up = nn.Linear(rank, channels, bias=False)
        nn.init.zeros_(self.up.weight)

    def frames(self, hidden, state, control, original, scale):
        features = torch.cat((hidden.float(), state.float()), dim=-1)
        correction = self.up(self.down(features).tanh() * self.style(control.float()))
        return torch.where(control.ne(0).any(dim=-1, keepdim=True),
                           original.float() + correction * scale, original.float())
