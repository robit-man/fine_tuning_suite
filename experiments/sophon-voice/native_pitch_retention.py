"""Train bounded native pitch-conditioning corrections without replacing the pitch mapper."""

import torch
from torch import nn
from torch.nn import functional as F

from native_paired_pitch_model import CausalBlock, PairedMelPitch


class NativePitchRetention(nn.Module):
    """Preserve speaker and phone evidence around a frozen native pitch shift.

    Both branches consume the original causal mel clock. The correction sees
    the current frozen pitch residual, so their receptive fields are parallel.
    Zero strength retains the original PCM endpoint through the native decoder.
    """

    def __init__(self, hidden=48):
        super().__init__()
        self.base = PairedMelPitch().requires_grad_(False)
        self.input = nn.Conv1d(83, hidden, 1)
        self.blocks = nn.Sequential(CausalBlock(hidden, 1), CausalBlock(hidden, 2), CausalBlock(hidden, 4))
        self.output = nn.Conv1d(hidden + 80, 80, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, mel, pitch, voice, command):
        moved = self.base(mel, pitch, voice, command)
        features = torch.cat(((mel.float() + 5.) / 4., pitch / 24., voice, command / 8.), dim=1)
        context = self.blocks(F.silu(self.input(features)))
        residual = self.output(torch.cat((context, (moved - mel) / 4.), dim=1))
        strength = voice * (command.abs() / 2.).clamp(0., 1.)
        correction = 0.75 * torch.tanh(residual) * strength
        return moved + correction.to(mel.dtype)
