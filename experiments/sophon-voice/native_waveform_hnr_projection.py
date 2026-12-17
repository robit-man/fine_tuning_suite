"""Bounded harmonicity control on continuous native PCM and buffered pitch evidence."""

import math

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
from torch import nn
from torch.nn import functional as F

from native_paired_pitch_model import CausalBlock
from native_paired_pitch_streaming import fixed_causal_frames, receptive_frames, strict_control_precision

RATE = 24000
HOP = 480
PITCH_FRAME = 120
PERIODS = (1, 3, 6)


def phase_residuals(waveform, frequencies, periods=PERIODS, fade_samples=240):
    """Project onto previous phase-aligned samples inside supported voiced intervals.

    Frequencies are estimates on the original five-millisecond clock. Projection
    uses past samples only, and the short inside-voicing fade protects transitions.
    The pitch estimator itself may have bounded lookahead. No gain normalization
    or change to the original PCM sample clock is performed.
    """
    if waveform.ndim != 1 or frequencies.ndim != 1 or len(frequencies) != math.ceil(len(waveform) / PITCH_FRAME):
        raise ValueError('Phase projection requires a mono waveform and its original pitch clock')
    clock = (np.arange(len(frequencies)) + .5) * PITCH_FRAME
    index = np.arange(len(waveform)) // PITCH_FRAME
    active = frequencies[index] > 0.
    bounds = np.flatnonzero(np.diff(np.r_[False, active, False]))
    residuals = np.zeros((len(periods), len(waveform)), dtype=np.float32)
    supported = np.zeros((len(periods), len(waveform)), dtype=bool)
    for start, stop in bounds.reshape(-1, 2):
        samples = np.arange(start, stop)
        lo, hi = start // PITCH_FRAME, (stop - 1) // PITCH_FRAME + 1
        frequency = np.interp(samples, clock[lo:hi], frequencies[lo:hi])
        phase = np.cumsum(frequency / RATE)
        total = waveform[samples].astype(np.float64).copy()
        for cycle in range(1, max(periods) + 1):
            enough = phase >= phase[0] + cycle
            if not enough.any():
                break
            indices = samples[enough]
            prior = np.interp(phase[enough] - cycle, phase, samples)
            total[enough] += np.interp(prior, samples, waveform[samples])
            if cycle in periods:
                row = periods.index(cycle)
                residuals[row, indices] = waveform[indices] - total[enough] / (cycle + 1)
                supported[row, indices] = True
    for row, mask in enumerate(supported):
        distance = distance_transform_edt(np.pad(mask, (1, 1), constant_values=False))[1:-1]
        ramp = np.minimum(distance / fade_samples, 1.)
        residuals[row] *= ((.5 - .5 * np.cos(np.pi * ramp)) * mask).astype(np.float32)
    return residuals, supported


def smooth_headroom(waveform, adjustment):
    """Bound only the requested residual using the remaining signed PCM headroom."""
    headroom = torch.where(adjustment >= 0., (32767. / 32768. - waveform), (waveform + 1.)).clamp_min(0.)
    return waveform + headroom * torch.tanh(adjustment / headroom.clamp_min(1. / 32768.))


@torch.no_grad()
def buffered_projection_inputs(waveform, extractor, pitch_readout, hnr_readout, *, window=1920, tile=64):
    """Build deterministic acoustic features and past-period residues on one PCM clock.

    The readout is evaluated in invariant-size batches of centered 80 ms
    windows. Frequencies are interpolated only inside confidently voiced
    regions. Frames without a full window provide no pitch support.
    """
    if waveform.ndim != 1 or len(waveform) % HOP:
        raise ValueError('Buffered projection requires complete native PCM frames')
    frames = len(waveform) // HOP
    device = next(pitch_readout.parameters()).device
    pcm = torch.as_tensor(waveform, device=device, dtype=torch.float32)
    centers = np.arange(window // 2, len(waveform) - window // 2 + 1, HOP)
    frame_features = torch.zeros(25, frames, device=device)
    frequencies = np.zeros(math.ceil(len(waveform) / PITCH_FRAME), dtype=np.float64)
    if len(centers):
        offsets = torch.arange(-window // 2, window // 2, device=device)
        parts, pitch_values, voice_values = [], [], []
        for start in range(0, len(centers), tile):
            chunk = torch.as_tensor(centers[start:start + tile], device=device)
            count = len(chunk)
            if count < tile:
                chunk = torch.cat((chunk, chunk[-1:].expand(tile - count)))
            evidence = extractor(pcm[chunk[:, None] + offsets[None]])
            logits, voiced = pitch_readout(evidence)
            posterior = logits.softmax(-1)
            peak = posterior.argmax(-1, keepdim=True)
            axis = torch.arange(posterior.shape[-1], device=device)[None]
            local = posterior * ((axis - peak).abs() <= 3)
            position = (local * axis).sum(-1) / local.sum(-1).clamp_min(1e-8)
            pitch = 55. * torch.exp2(position * .25 / 12.)
            probability = voiced.sigmoid()
            hnr = hnr_readout(evidence, logits)
            pooled = (evidence * posterior[:, None]).sum(-1)
            parts.append(torch.cat((pooled / 4., (hnr / 20.)[:, None], probability[:, None],
                                    (position / 96.)[:, None]), dim=1)[:count])
            pitch_values.append(pitch[:count].cpu().numpy())
            voice_values.append(probability[:count].cpu().numpy())
        frame_features[:, torch.as_tensor(centers // HOP, device=device)] = torch.cat(parts).T
        pitch = np.concatenate(pitch_values)
        probability = np.concatenate(voice_values)
        confident = (probability >= .8) & (pitch >= 75.) & (pitch <= 500.)
        clock = (np.arange(len(frequencies)) + .5) * PITCH_FRAME
        nearest = np.abs(centers[None] - clock[:, None]).argmin(1)
        support = (np.abs(centers[nearest] - clock) <= HOP / 2) & confident[nearest]
        bounds = np.flatnonzero(np.diff(np.r_[False, confident, False]))
        for start, stop in bounds.reshape(-1, 2):
            mask = support & (nearest >= start) & (nearest < stop)
            frequencies[mask] = np.interp(clock[mask], centers[start:stop], pitch[start:stop])
    residuals, supported = phase_residuals(waveform, frequencies)
    original = pcm.reshape(frames, HOP)
    energy = original.square().mean(-1).clamp_min(1e-9).sqrt()
    residual_rms = torch.as_tensor(residuals, device=device).reshape(len(PERIODS), frames, HOP).square().mean(-1).sqrt()
    support = torch.as_tensor(supported, device=device).reshape(len(PERIODS), frames, HOP).float().mean(-1)
    feature = torch.cat((frame_features, (energy.clamp_min(1e-5).log() / 4.)[None], original.abs().amax(-1)[None],
                         (residual_rms / energy[None]).clamp(0., 2.), support), dim=0)
    return feature, residuals, supported


class WaveformHNRProjection(nn.Module):
    """Learn phase-residual mixture and gain from buffered acoustic evidence."""

    def __init__(self, feature_channels, hidden=64):
        super().__init__()
        self.input = nn.Conv1d(feature_channels + 2, hidden, 1)
        self.blocks = nn.Sequential(CausalBlock(hidden, 1), CausalBlock(hidden, 2), CausalBlock(hidden, 4))
        self.output = nn.Conv1d(hidden, len(PERIODS) + 1, 1)
        nn.init.zeros_(self.output.weight)
        with torch.no_grad():
            # Three-period projection and ordinary signed gain at initialization.
            self.output.bias.copy_(torch.tensor([-4., 4., -4., math.log(.9 / 3.)]))

    def forward(self, features, command):
        if command.shape != (features.shape[0], 1, features.shape[-1]):
            raise ValueError('Waveform HNR command must share the buffered acoustic frame clock')
        x = torch.cat((features, command / 8., command.abs() / 8.), dim=1)
        raw = self.output(self.blocks(F.silu(self.input(x))))
        mixture = raw[:, :len(PERIODS)].softmax(1)
        gain_factor = .1 + 3.9 * raw[:, len(PERIODS):].sigmoid()
        db = (command * gain_factor).clamp(-24., 24.)
        return torch.cat((mixture, db), dim=1)


def projection_controls(model, features, command):
    with strict_control_precision():
        return fixed_causal_frames(model, (features, command), receptive_frames(model))[0]


def apply_projection(waveform, residuals, controls, command):
    """Apply fixed-shape frame controls without resetting PCM at a packet boundary."""
    frames = len(waveform) // HOP
    if (len(waveform) != frames * HOP or residuals.shape != (len(PERIODS), len(waveform))
            or controls.shape != (len(PERIODS) + 1, frames) or command.shape != (1, 1, frames)):
        raise ValueError('Projection requires the exact original continuous PCM clock')
    previous = torch.cat((controls[:, :1], controls[:, :-1]), dim=1)
    fraction = torch.arange(HOP, device=controls.device, dtype=controls.dtype) / HOP
    sample_control = torch.lerp(previous[..., None], controls[..., None], fraction).reshape(controls.shape[0], -1)
    residual = (sample_control[:-1] * residuals).sum(0)
    active = (command.flatten() != 0.).repeat_interleave(HOP)
    adjustment = residual * torch.expm1(-sample_control[-1] * (math.log(10.) / 20.)) * active
    return smooth_headroom(waveform, adjustment)
