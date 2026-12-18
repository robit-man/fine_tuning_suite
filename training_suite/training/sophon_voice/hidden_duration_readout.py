"""Conditional native hidden-state residual with the original acoustic readout."""

import torch
from torch import nn

from .duration_readout import DurationReadout


class HiddenDurationReadout(nn.Module):
    def __init__(self, width: int, controls: int, rank: int, advance_classes: int = 4):
        super().__init__()
        self.duration = DurationReadout(width, controls, rank, advance_classes)
        self.down = nn.Linear(width + 3, rank, bias=False)
        self.style = nn.Linear(controls, rank, bias=False)
        self.up = nn.Linear(rank, width, bias=False)
        nn.init.zeros_(self.up.weight)

    def hidden(self, original, state, control):
        features = torch.cat((original.float(), state.float()), dim=-1)
        residual = self.up(self.down(features).tanh() * self.style(control.float()))
        return torch.where(control.ne(0).any(dim=-1, keepdim=True),
                           (original.float() + residual).to(original.dtype), original)
