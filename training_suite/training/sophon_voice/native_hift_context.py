"""Learn a causal mel correction inside HiFT, downstream of its pitch predictor."""

import torch
from torch import nn
from torch.nn import functional as F


class NativeHiFTContextCorrection(nn.Module):
    """Predict a low-band feature residual from the original mel history."""

    def __init__(self, channels=80, corrected_channels=7, history=16, width=48):
        super().__init__()
        self.corrected_channels = corrected_channels
        self.history = history
        self.register_buffer('mean', torch.zeros(1, channels, 1))
        self.register_buffer('scale', torch.ones(1, channels, 1))
        self.input = nn.Conv1d(channels, width, 1)
        self.context = nn.Conv1d(width, width, history + 1, groups=width)
        self.output = nn.Conv1d(width, corrected_channels, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, mel):
        signal = (mel.to(self.mean.dtype) - self.mean) / self.scale
        local = F.silu(self.input(signal))
        history = self.context(F.pad(local, (self.history, 0)))
        return self.output(F.silu(local + history)).to(mel)

    def corrected(self, mel, strength):
        low = mel[:, :self.corrected_channels] + strength * self(mel)
        return torch.cat((low, mel[:, self.corrected_channels:]), dim=1)


class NativeHiFTContextInput(nn.Module):
    """Preserve the original convolution's right-context and finalization API.

    The F0 predictor still consumes the original E2 output. This module is
    called only inside the waveform decoder, after native excitation generation.
    The correction sees the existing window and cache, with no additional
    right lookahead, and works through the eager or graph decoder entry point.
    """

    def __init__(self, original, correction, strength):
        super().__init__()
        self.original = original
        self.correction = correction
        self.strength = float(strength)
        self.causal_padding = original.causal_padding

    def forward(self, mel, cache=None):
        if cache is None or cache.shape[-1] == 0:
            return self.original(self.correction.corrected(mel, self.strength))
        joined = torch.cat((mel, cache), dim=-1)
        corrected = self.correction.corrected(joined, self.strength)
        return self.original(corrected[..., :mel.shape[-1]], corrected[..., mel.shape[-1]:])
