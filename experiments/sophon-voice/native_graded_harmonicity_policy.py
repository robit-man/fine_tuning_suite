"""Learn continuous harmonicity controls from measured native route responses."""

import torch
from torch import nn
from torch.nn import functional as F


class GradeHarmonicityPolicy(nn.Module):
    """Causal distribution over signed, measured harmonicity commands in dB."""

    def __init__(self, mean, scale, cue_channels, commands, hidden=0):
        super().__init__()
        self.register_buffer('mean', torch.as_tensor(mean, dtype=torch.float32).reshape(1, -1, 1))
        self.register_buffer('scale', torch.as_tensor(scale, dtype=torch.float32).reshape(1, -1, 1))
        self.register_buffer('commands', torch.as_tensor(commands, dtype=torch.float32).reshape(1, -1, 1))
        self.cue_channels = cue_channels
        self.history = 3 if hidden else 1
        self.cue = nn.Conv1d(cue_channels, len(commands), 1)
        self.acoustic = None
        if hidden:
            self.acoustic = nn.Sequential(
                nn.Conv1d(self.mean.shape[1], hidden, 3),
                nn.SiLU(),
                nn.Conv1d(hidden, len(commands), 1),
            )
            nn.init.zeros_(self.acoustic[-1].weight)
            nn.init.zeros_(self.acoustic[-1].bias)

    def logits(self, features):
        normalized = ((features - self.mean) / self.scale).clamp(-5., 5.)
        result = self.cue(normalized[:, -self.cue_channels:, :])
        if self.acoustic is not None:
            result = result + self.acoustic(F.pad(normalized, (self.history - 1, 0)))
        return result

    def forward(self, features):
        probability = self.logits(features).softmax(dim=1)
        command = (probability * self.commands).sum(dim=1, keepdim=True)
        return command * (features[:, -1:].clamp(0., 1.) * 2.).clamp(max=1.)
