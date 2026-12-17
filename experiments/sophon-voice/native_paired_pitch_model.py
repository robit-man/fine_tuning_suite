"""Causal, command-conditioned log-mel pitch transformation for native HiFT.

The paired target is formed from actual waveform measurements on the original
native clock. The pitch encoder uses current and previous mel frames only.
"""
import math

import torch
from torch import nn
from torch.nn import functional as F
from torchaudio.functional import melscale_fbanks

RATE = 24000
HOP = 480
FFT = 1920
FLOOR = 55.
CEILING = 700.
STEP = .25
BINS = int(math.ceil(12 * math.log2(CEILING / FLOOR) / STEP)) + 1


class NativeMelAnalysis(nn.Module):
    """Match the pinned 80-band reference analysis and native frame clock."""

    def __init__(self):
        super().__init__()
        self.register_buffer('window', torch.hann_window(FFT))
        self.register_buffer('bank', melscale_fbanks(FFT // 2 + 1, 0., RATE / 2, 80, RATE,
                                                     norm='slaney', mel_scale='slaney').T.contiguous())

    def forward(self, audio):
        if audio.ndim != 1 or audio.numel() % HOP:
            raise ValueError('Use the continuous native mono PCM clock')
        padding = (FFT - HOP) // 2
        padded = F.pad(audio.float()[None, None], (padding, padding), mode='reflect')[0, 0]
        spectrum = torch.stft(padded, FFT, hop_length=HOP, win_length=FFT,
                              window=self.window, center=False, return_complex=True)
        return (self.bank @ spectrum.abs().clamp_min(1e-7)).clamp_min(1e-5).log()[None]


class CausalBlock(nn.Module):
    def __init__(self, channels, dilation):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, 3, dilation=dilation)
        self.padding = 2 * dilation
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        y = self.conv(F.pad(x, (self.padding, 0)))
        y = self.norm(y.transpose(1, 2)).transpose(1, 2)
        return x + F.silu(y)


class CausalPitchEncoder(nn.Module):
    """Estimate actual native voiced F0 without a decoder lookahead dependency."""

    def __init__(self, hidden=96):
        super().__init__()
        self.input = nn.Conv1d(80, hidden, 1)
        self.blocks = nn.Sequential(CausalBlock(hidden, 1), CausalBlock(hidden, 2), CausalBlock(hidden, 4))
        self.output = nn.Conv1d(hidden, BINS + 1, 1)

    def forward(self, mel):
        return self.output(self.blocks(F.silu(self.input((mel.float() + 5.) / 4.))))

    @staticmethod
    def estimate(logits):
        posterior = logits.softmax(1)
        voice = 1. - posterior[:, :1]
        pitch = posterior[:, 1:]
        axis = torch.arange(BINS, device=pitch.device, dtype=pitch.dtype)[None, :, None]
        peak = pitch.argmax(dim=1, keepdim=True)
        local = pitch * ((axis - peak).abs() <= 6)
        expected = (axis * local).sum(1, keepdim=True) / local.sum(1, keepdim=True).clamp_min(1e-8)
        return expected * STEP, voice


def pitch_loss(logits, labels, valid):
    """Fit soft voiced pitch labels and explicit unvoiced activity."""
    axis = torch.arange(BINS, device=logits.device) * STEP
    semitones = 12. * torch.log2(labels.clamp_min(FLOOR) / FLOOR)
    target = torch.softmax(-.5 * ((axis[None, :, None] - semitones[:, None]) / .35).square(), dim=1)
    voiced = labels > 0.
    desired = torch.cat((~voiced[:, None], target * voiced[:, None]), dim=1).to(logits.dtype)
    per_frame = -(desired * logits.log_softmax(1)).sum(1)
    weight = torch.where(voiced, 1., .6) * valid
    return (per_frame * weight).sum() / weight.sum().clamp_min(1.)


class HarmonicMelFeatures(nn.Module):
    """Slaney-band harmonic-location features for the old and requested pitch."""

    def __init__(self):
        super().__init__()
        # Include the requested pitch on either side of the observed training range.
        lower = -16.
        axis = torch.arange(0., BINS * STEP + 32., STEP) + lower
        pitches = FLOOR * torch.exp2(axis / 12.)
        frequencies = torch.fft.rfftfreq(FFT, 1. / RATE)
        harmonics = (frequencies[None] / pitches[:, None]).round()
        distance = (frequencies[None] - harmonics * pitches[:, None]) / 18.75
        comb = torch.exp(-.5 * distance.square()) * (harmonics >= 1)
        bank = melscale_fbanks(FFT // 2 + 1, 0., RATE / 2, 80, RATE,
                                norm='slaney', mel_scale='slaney')
        response = (comb @ bank).clamp_min(1e-5).log()
        response = response - response.mean(1, keepdim=True)
        self.register_buffer('table', response.contiguous())
        self.lower = lower

    def select(self, pitch):
        positions = ((pitch[:, 0] - self.lower) / STEP).clamp(0., len(self.table) - 1.001)
        first = positions.floor().long()
        fraction = (positions - first)[..., None]
        return torch.lerp(self.table[first], self.table[first + 1], fraction).transpose(1, 2)

    def forward(self, pitch, command):
        return self.select(pitch + command) - self.select(pitch)


class PairedMelPitch(nn.Module):
    """Learn the measured target log-mel residual with an exact zero endpoint."""

    def __init__(self, hidden=128):
        super().__init__()
        self.harmonics = HarmonicMelFeatures()
        self.input = nn.Conv1d(163, hidden, 1)
        self.blocks = nn.Sequential(CausalBlock(hidden, 1), CausalBlock(hidden, 2), CausalBlock(hidden, 4))
        self.output = nn.Conv1d(hidden, 80, 1)
        self.comb_weight = nn.Parameter(torch.full((1, 80, 1), .15))
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, mel, pitch, voice, command):
        if command.shape != pitch.shape or voice.shape != pitch.shape:
            raise ValueError('Pitch, voicing and command must share the causal mel clock')
        harmonic = self.harmonics(pitch, command)
        features = torch.cat(((mel.float() + 5.) / 4., harmonic / 3., pitch / 24., voice, command / 8.), dim=1)
        learned = self.output(self.blocks(F.silu(self.input(features))))
        # At an unvoiced frame and an exact zero command, preserve the stock mel.
        activity = voice * (command.abs() / 2.).clamp(0., 1.)
        delta = 8. * torch.tanh((learned + self.comb_weight * harmonic) / 8.) * activity
        return mel + delta.to(mel.dtype)
