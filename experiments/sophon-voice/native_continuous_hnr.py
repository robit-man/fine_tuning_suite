"""Phase-aligned, continuously varying harmonicity control on original native PCM."""
import math
import numpy as np
import torch

from native_waveform_hnr_projection import phase_residuals, smooth_headroom, RATE, HOP, PITCH_FRAME


@torch.no_grad()
def buffered_pitch(waveform, extractor, readout, *, window=1920, tile=64, threshold=.8):
    """Use fixed 80 ms pitch windows and independent voiced probabilities."""
    if waveform.ndim != 1 or not len(waveform):
        raise ValueError("Expected continuous mono native audio")
    device = next(readout.parameters()).device
    pcm = torch.as_tensor(waveform, device=device, dtype=torch.float32)
    centers = np.arange(window // 2, len(waveform) - window // 2 + 1, HOP)
    clock = (np.arange(math.ceil(len(waveform) / PITCH_FRAME)) + .5) * PITCH_FRAME
    frequency = np.zeros(len(clock), np.float64)
    if not len(centers):
        return frequency
    offsets = torch.arange(-window // 2, window // 2, device=device)
    estimates, probabilities = [], []
    for start in range(0, len(centers), tile):
        chunk = torch.as_tensor(centers[start:start + tile], device=device)
        count = len(chunk)
        if count < tile:
            chunk = torch.cat((chunk, chunk[-1:].expand(tile - count)))
        logits, voicing = readout(extractor(pcm[chunk[:, None] + offsets[None]]))
        posterior = logits.softmax(-1)
        axis = torch.arange(posterior.shape[-1], device=device)
        peak = posterior.argmax(-1, keepdim=True)
        local = posterior * ((axis - peak).abs() <= 3)
        pitch_bin = (local * axis).sum(-1) / local.sum(-1).clamp_min(1e-8)
        estimates.append((55. * torch.exp2(pitch_bin * .25 / 12.))[:count].cpu().numpy())
        probabilities.append(voicing.sigmoid()[:count].cpu().numpy())
    estimates = np.concatenate(estimates)
    probabilities = np.concatenate(probabilities)
    confident = (probabilities >= threshold) & (estimates >= 75.) & (estimates <= 500.)
    nearest = np.abs(centers[None] - clock[:, None]).argmin(1)
    support = (np.abs(centers[nearest] - clock) <= HOP / 2) & confident[nearest]
    for left, right in np.flatnonzero(np.diff(np.r_[False, confident, False])).reshape(-1, 2):
        selected = support & (nearest >= left) & (nearest < right)
        frequency[selected] = np.interp(clock[selected], centers[left:right], estimates[left:right])
    return frequency


def harmonicity_residual(waveform, frequency):
    return phase_residuals(waveform, frequency, periods=(3,), fade_samples=240)[0][0]


def apply_harmonicity(waveform, residual, commands):
    """Scale the phase residual smoothly; bound the added signal's own headroom."""
    if waveform.ndim != 1 or residual.shape != waveform.shape:
        raise ValueError("Residual and original waveform must share a sample clock")
    if commands.shape != (math.ceil(len(waveform) / HOP),) or not np.isfinite(commands).all():
        raise ValueError("Expected a finite command per original native PCM frame")
    if not commands.any():
        return waveform.copy()
    position = np.arange(len(waveform))
    frame = position // HOP
    fraction = (position % HOP).astype(np.float32) / HOP
    gain_db = commands[np.maximum(frame - 1, 0)] * (1. - fraction) + commands[frame] * fraction
    # Positive signed command increases harmonicity by reducing aperiodic
    # residual; negative command permits more residual. No output normalization.
    delta = residual * (np.exp2(-gain_db / (20. * np.log10(2.))) - 1.)
    output = smooth_headroom(torch.as_tensor(waveform, dtype=torch.float32),
                             torch.as_tensor(delta, dtype=torch.float32)).numpy()
    return np.where(residual == 0., waveform, output)
