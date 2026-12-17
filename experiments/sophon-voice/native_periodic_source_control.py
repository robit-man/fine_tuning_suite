"""Prototype pitch and harmonicity control that preserves original aperiodic articulation."""

import math

import numpy as np
from scipy.ndimage import distance_transform_edt, uniform_filter1d
import torch

from native_continuous_pitch import continuous_pitch, RATE, HOP
from native_voiced_pitch_alignment import voiced_aligned_pitch
from native_waveform_hnr_projection import phase_residuals, smooth_headroom, PITCH_FRAME


def decompose(waveform, frequencies):
    """Split a local periodic source from the exact complementary original PCM."""
    residuals, support = phase_residuals(waveform, frequencies, periods=(3,), fade_samples=240)
    supported = support[0]
    distance = distance_transform_edt(np.pad(supported, (1, 1), constant_values=False))[1:-1]
    fade = ((.5 - .5 * np.cos(np.pi * np.clip(distance / 240., 0., 1.))) * supported).astype(np.float32)
    periodic = (waveform - residuals[0]) * fade
    return periodic.astype(np.float32), (waveform - periodic).astype(np.float32), fade


def sample_command(commands, size):
    position = np.arange(size)
    frame = position // HOP
    fraction = (position % HOP) / HOP
    return (commands[np.maximum(frame - 1, 0)] * (1. - fraction) + commands[frame] * fraction).astype(np.float32)


def apply_control(waveform, frequencies, pitch, hnr, *, components=None):
    """Shift periodic content only, retaining original aperiodic speech and silence."""
    if waveform.ndim != 1 or frequencies.shape != (math.ceil(len(waveform) / PITCH_FRAME),):
        raise ValueError("Expected mono original speech and its fixed native pitch clock")
    if pitch.shape != hnr.shape or pitch.shape != (math.ceil(len(waveform) / HOP),):
        raise ValueError("Expected continuous signed native commands")
    if not np.isfinite(waveform).all() or not np.isfinite(pitch).all() or not np.isfinite(hnr).all():
        raise ValueError("Expected finite source and commands")
    if not pitch.any() and not hnr.any():
        return waveform.copy(), {"neutral": True, "supported_samples": 0}
    periodic, aperiodic, gate = decompose(waveform, frequencies) if components is None else components
    if pitch.any() and gate.any():
        shifted, _ = continuous_pitch(periodic, pitch)
        aligned, _ = voiced_aligned_pitch(periodic, shifted, frequencies)
        # Restore the original local periodic energy with bounded, smoothly
        # varying gain. Keep the aperiodic complement at its native PCM level.
        original_energy = uniform_filter1d(periodic ** 2, 720, mode="nearest")
        shifted_energy = uniform_filter1d(aligned ** 2, 720, mode="nearest")
        gain = np.sqrt((original_energy + 1e-7) / (shifted_energy + 1e-7)).clip(.7, 1.35)
        gain = uniform_filter1d(gain, 240, mode="nearest")
        harmonic_delta = (aligned * gain - periodic) * gate
    else:
        harmonic_delta = np.zeros_like(waveform)
    noise_delta = aperiodic * (np.power(10., -sample_command(hnr, len(waveform)) / 20.) - 1.) * gate
    adjustment = (harmonic_delta + noise_delta).astype(np.float32)
    corrected = smooth_headroom(torch.from_numpy(waveform), torch.from_numpy(adjustment)).numpy()
    corrected = np.where(gate > 0., corrected, waveform).astype(np.float32)
    return corrected, {"neutral": False, "supported_samples": int((gate > 0.).sum()),
                       "original_unvoiced_samples": int((gate == 0.).sum())}
