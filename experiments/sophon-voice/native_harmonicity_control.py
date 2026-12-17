"""Causal harmonicity conditioning for the native HiFT mel and excitation."""

import torch
from torch import nn
from torch.nn import functional as F

from native_paired_pitch_model import CausalBlock, HarmonicMelFeatures
from native_paired_pitch_streaming import fixed_causal_frames, receptive_frames, strict_control_precision


class HarmonicityControl(nn.Module):
    """Translate signed HNR dB commands into bounded source and mel changes."""

    def __init__(self, hidden=96):
        super().__init__()
        self.harmonics = HarmonicMelFeatures()
        self.input = nn.Conv1d(163, hidden, 1)
        self.blocks = nn.Sequential(CausalBlock(hidden, 1), CausalBlock(hidden, 2), CausalBlock(hidden, 4))
        self.output = nn.Conv1d(hidden, 81, 1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, mel, pitch, voice, command):
        if pitch.shape != voice.shape or pitch.shape != command.shape:
            raise ValueError('Harmonicity command and pitch must share the native frame clock')
        comb = self.harmonics.select(pitch)
        features = torch.cat(((mel.float() + 5.) / 4., comb / 3., pitch / 24., voice, command / 8.), dim=1)
        output = self.output(self.blocks(F.silu(self.input(features))))
        activity = voice * (command.abs() / 8.).clamp(0., 1.)
        delta = 2. * torch.tanh(output[:, :80] / 2.) * activity
        # More excitation noise reduces harmonicity, so the physical prior
        # has the opposite sign from the requested change in output HNR.
        noise = (-2.5 * command * voice + 16. * torch.tanh(output[:, 80:] / 16.) * activity).clamp(-36., 36.)
        return torch.cat((mel.float() + delta, noise), dim=1)


def streaming_harmonicity_control(model, mel, pitch, voice, command, tile=16):
    """Use the same causal windows at fit and every streaming prefix."""
    with strict_control_precision():
        result = fixed_causal_frames(model, (mel, pitch, voice, command), receptive_frames(model), tile)
    return result[:, :80].to(mel), result[:, 80:].flatten()
