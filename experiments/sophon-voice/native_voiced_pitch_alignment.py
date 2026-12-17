"""Preserve original native articulation while aligning a continuous pitch target.

This is an experimental acoustic teacher alignment. The bounded lag search
uses local speech-envelope evidence and voiced interval edges. It never
selects a transcript or substitutes requested words.
"""
import math
import numpy as np
from scipy import ndimage, signal

from native_continuous_pitch import HOP, RATE
from native_waveform_hnr_projection import PITCH_FRAME


def speech_envelope(waveform, hop=PITCH_FRAME):
    features = []
    for low, high in ((300, 900), (900, 1800), (1800, 3600), (3600, 6500)):
        bandpass = signal.butter(2, (low, high), fs=RATE, btype="bandpass", output="sos")
        band = signal.sosfilt(bandpass, waveform)
        energy = ndimage.uniform_filter1d(band * band, hop, mode="nearest")
        features.append(10. * np.log10(np.maximum(energy[hop // 2::hop], 1e-9)))
    return np.stack(features, axis=1)


def local_delays(original, target, *, search_frames=8, context=4):
    """Align broad speech envelopes within an 80 ms bounded lag window."""
    left, right = speech_envelope(original), speech_envelope(target)
    frames = np.arange(0, len(left), 4)
    delays = []
    previous = 0
    for index in frames:
        offsets = np.arange(-context, context + 1)
        source_indices = (index + offsets).clip(0, len(left) - 1)
        candidates = np.arange(-search_frames, search_frames + 1)
        target_indices = (index + candidates[:, None] + offsets).clip(0, len(right) - 1)
        difference = right[target_indices] - left[source_indices][None]
        # Compare both relative spectral shape and the local energy envelope.
        centered = difference - difference.mean(axis=-1, keepdims=True)
        cost = np.mean(np.abs(centered), axis=(1, 2)) + .4 * np.mean(np.abs(difference), axis=(1, 2))
        cost += .16 * np.abs(candidates - previous) + .05 * np.abs(candidates)
        wanted = int(candidates[np.argmin(cost)])
        # Keep the time map monotone with bounded rate change.
        previous = int(np.clip(wanted, previous - 1, previous + 1))
        delays.append(previous * PITCH_FRAME)
    position = np.arange(len(original))
    return np.interp(position, frames * PITCH_FRAME + PITCH_FRAME // 2, delays)


def boundary_phase_offset(original, aligned, center, radius):
    """Find a small phase adjustment using a local voiced waveform overlap."""
    left = max(radius, center - 240)
    right = min(len(original) - radius, center + 240)
    if right - left < 120:
        return 0
    reference = original[left:right].astype(np.float64)
    reference -= reference.mean()
    if np.square(reference).sum() < 1e-7:
        return 0
    offsets = np.arange(-radius, radius + 1)
    positions = np.arange(left, right)
    others = aligned[positions[None] + offsets[:, None]].astype(np.float64)
    others -= others.mean(axis=1, keepdims=True)
    corr = (others @ reference) / np.maximum(np.sqrt(np.square(others).sum(axis=1) * np.square(reference).sum()), 1e-8)
    # Prefer minimal shifts if phase evidence is ambiguous.
    return int(offsets[np.argmax(corr - .01 * np.abs(offsets) / max(radius, 1))])


def voiced_aligned_pitch(original, target, native_frequency, fade_samples=240):
    """Retain the exact original outside supported voiced intervals."""
    if original.ndim != 1 or target.ndim != 1 or len(native_frequency) != math.ceil(len(original) / PITCH_FRAME):
        raise ValueError("Expected mono native PCM and original five-millisecond pitch clock")
    if len(original) < HOP or len(target) < HOP or not np.isfinite(original).all() or not np.isfinite(target).all():
        raise ValueError("Expected nonempty finite native PCM")
    position = np.arange(len(original))
    target_positions = np.arange(len(target))
    delays = local_delays(original, target)
    aligned = np.interp(position + delays, target_positions, target).astype(np.float32)
    active = native_frequency[position // PITCH_FRAME] > 0.
    bounds = np.flatnonzero(np.diff(np.r_[False, active, False]))
    for start, end in bounds.reshape(-1, 2):
        if end - start < 2 * fade_samples:
            continue
        left = min(start + fade_samples, end - 1)
        right = max(end - fade_samples, start)
        for center, edge, reverse in ((left, start, False), (right, end, True)):
            f0 = native_frequency[center // PITCH_FRAME]
            radius = min(160, max(1, round(RATE / (2. * f0))))
            shift = boundary_phase_offset(original, aligned, center, radius)
            span = min(3 * fade_samples, (end - start) // 2)
            if reverse:
                points = np.arange(edge - span, edge)
                ramp = np.linspace(0., 1., span)
            else:
                points = np.arange(edge, edge + span)
                ramp = np.linspace(1., 0., span)
            aligned[points] = np.interp(points + delays[points] + shift * ramp, target_positions, target)
    distance = ndimage.distance_transform_edt(np.pad(active, (1, 1), constant_values=False))[1:-1]
    fade = (.5 - .5 * np.cos(np.pi * np.clip(distance / fade_samples, 0., 1.))) * active
    output = np.where(active, original + (aligned - original) * fade, original).astype(np.float32)
    return output, {"maximum_alignment_ms": float(np.abs(delays).max() * 1000. / RATE),
                    "exact_unvoiced_samples": int((~active).sum())}
