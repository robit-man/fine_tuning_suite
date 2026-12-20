"""Pitch-synchronous, source-band-supported acoustic texture measurements."""

import math

import torch
from torch.nn import functional as F

from .native_texture_loss import HOP, RATE


BANDS = ((300, 1000), (1000, 3000), (3000, 6000), (6000, 8000),
         (8000, 10000), (10000, 11800))


def band_harmonicity(waveform, pitch, cutoff):
    """Measure periodicity and local power in each supported speech band.

    A windowed sinc delay avoids the high-frequency damping of linear
    interpolation at fractional pitch periods. The same independent pitch
    and supported frequency mask are used for each paired native waveform.
    """
    pcm = waveform.reshape(-1).float()
    frames = (len(pcm) + HOP - 1) // HOP
    if pitch.shape != (frames,):
        raise ValueError("Band harmonicity must use the original native clock")
    padding = 2 * HOP
    padded = F.pad(pcm, (padding, padding))
    freq = torch.fft.rfftfreq(len(padded), 1 / RATE, device=pcm.device)
    spectrum = torch.fft.rfft(padded)
    limits = [(low, min(high, cutoff)) for low, high in BANDS]
    supported = torch.tensor(
        [high - low >= 500 for low, high in limits], device=pcm.device
    )
    responses = []
    for (low, high), available in zip(limits, supported, strict=True):
        rise = ((freq - low) / 200).clamp(0, 1)
        fall = ((high - freq) / 200).clamp(0, 1)
        response = (1 - torch.cos(math.pi * rise)) * (1 - torch.cos(math.pi * fall)) / 4
        responses.append(response * available)
    filtered = torch.fft.irfft(spectrum[None] * torch.stack(responses),
                               n=len(padded))[..., padding:padding + len(pcm)]

    offsets = torch.arange(-HOP, HOP, device=pcm.device)
    taps = torch.arange(-12, 13, device=pcm.device)
    delay = RATE / pitch.float().clamp_min(75)
    whole = delay.floor().long()
    fractional = delay - whole
    relative = taps[None, :] + fractional[:, None]
    weights = torch.sinc(relative) * (1 + torch.cos(math.pi * relative / 13)) / 2
    weights = weights / weights.sum(-1, keepdim=True)
    correlation, active = [], []
    for start in range(0, frames, 16):
        stop = min(start + 16, frames)
        sample = torch.arange(start, stop, device=pcm.device)[:, None] * HOP + offsets
        past = sample[:, :, None] - whole[start:stop, None, None] + taps
        valid = (past[:, 0, 0] >= 0) & (sample[:, -1] < len(pcm))
        local = filtered[:, sample.clamp(0, len(pcm) - 1)]
        delayed = (filtered[:, past.clamp(0, len(pcm) - 1)] *
                   weights[None, start:stop, None, :]).sum(-1)
        local = local - local.mean(-1, keepdim=True)
        delayed = delayed - delayed.mean(-1, keepdim=True)
        local_power = local.square().mean(-1)
        delayed_power = delayed.square().mean(-1)
        denominator = (local_power * delayed_power).clamp_min(1e-20).sqrt()
        measured = (local * delayed).mean(-1) / denominator
        broadband = pcm[sample.clamp(0, len(pcm) - 1)].square().mean(-1)
        correlation.append(measured.clamp(-1, 1))
        active.append(valid[None] & supported[:, None] &
                      (local_power >= (broadband * 1e-5).clamp_min(1e-9)) &
                      (delayed_power >= 1e-9))
    return torch.cat(correlation, -1), torch.cat(active, -1)
