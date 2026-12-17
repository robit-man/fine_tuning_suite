"""Causal learned pitch commands from acoustic features and explicit affect cues."""

import torch
from torch import nn
from torch.nn import functional as F


class GradePitchPolicy(nn.Module):
    """Predict a bounded semitone trajectory at light, strong and intermediate grades.

    The final input columns represent the explicit cue and its strength. The
    optional acoustic branch reads only the current and previous two frames.
    Both branches have the same exact zero-strength endpoint.
    """

    def __init__(self, mean, scale, cue_channels, hidden=0):
        super().__init__()
        self.register_buffer('mean', torch.as_tensor(mean, dtype=torch.float32).reshape(1, -1, 1))
        self.register_buffer('scale', torch.as_tensor(scale, dtype=torch.float32).reshape(1, -1, 1))
        self.cue_channels = cue_channels
        self.history = 3 if hidden else 1
        self.cue = nn.Conv1d(cue_channels, 1, 1)
        nn.init.zeros_(self.cue.weight)
        nn.init.zeros_(self.cue.bias)
        self.acoustic = None
        if hidden:
            self.acoustic = nn.Sequential(
                nn.Conv1d(self.mean.shape[1], hidden, 3),
                nn.SiLU(),
                nn.Conv1d(hidden, 1, 1),
            )
            nn.init.zeros_(self.acoustic[-1].weight)
            nn.init.zeros_(self.acoustic[-1].bias)

    def forward(self, features):
        strength = features[:, -1:, :].clamp(0., 1.)
        normalized = ((features - self.mean) / self.scale).clamp(-5., 5.)
        raw = self.cue(normalized[:, -self.cue_channels:, :])
        if self.acoustic is not None:
            raw = raw + self.acoustic(F.pad(normalized, (self.history - 1, 0)))
        return 8. * torch.tanh(raw) * (strength * 2.).clamp(max=1.)
