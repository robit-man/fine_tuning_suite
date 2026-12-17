"""Estimate the emitted harmonicity supported by a causal native mel stream."""

import torch
from torch import nn
from torch.nn import functional as F

from native_paired_pitch_model import CausalBlock


class CausalHarmonicityEncoder(nn.Module):
    """Read out expected HNR in dB and independent voiced support per frame."""

    def __init__(self, hidden=96):
        super().__init__()
        self.input = nn.Conv1d(80, hidden, 1)
        self.blocks = nn.Sequential(CausalBlock(hidden, 1), CausalBlock(hidden, 2), CausalBlock(hidden, 4))
        self.output = nn.Conv1d(hidden, 2, 1)
        # Begin at a typical measured harmonicity with uncertain support.
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, mel):
        evidence = self.output(self.blocks(F.silu(self.input((mel.float() + 5.) / 4.))))
        return torch.cat((10. + 20. * evidence[:, :1], evidence[:, 1:]), dim=1)
