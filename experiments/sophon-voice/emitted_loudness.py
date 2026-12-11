"""Apply a tapered local level change to the original Talker's emitted PCM."""

import math

import numpy as np

from training_suite.sophon_speech import SAMPLE_RATE


def apply_gain(pcm, window, gain_db, *, offset_samples=0, ramp_s=.040):
    """Return mono PCM16 and the number of samples that needed headroom limiting."""
    onset, offset = window
    if (len(pcm) % 2 or not isinstance(offset_samples, int) or offset_samples < 0
            or not all(map(math.isfinite, (onset, offset, gain_db, ramp_s)))
            or not 0 <= onset < offset or not ramp_s > 0 or not -60 <= gain_db <= 24):
        raise ValueError("Output gain needs aligned PCM, a finite time window and a bounded gain")
    if not gain_db:
        return pcm, 0
    first, stop = (round(seconds * SAMPLE_RATE) for seconds in window)
    start = max(first, offset_samples)
    end = min(stop, offset_samples + len(pcm) // 2)
    if start >= end:
        return pcm, 0
    ramp = min((stop - first) / 2, ramp_s * SAMPLE_RATE)
    samples = np.frombuffer(pcm, dtype="<i2").copy()
    selected = samples[start - offset_samples:end - offset_samples]
    positions = np.arange(start, end, dtype=np.float64) + .5
    edge = np.minimum(positions - first, stop - positions)
    taper = .5 - .5 * np.cos(np.pi * np.clip(edge / ramp, 0, 1))
    change = np.power(10., gain_db * taper / 20)
    source = selected.astype(np.float64)
    magnitude = np.abs(source * change)
    limited = np.zeros_like(magnitude, dtype=bool)
    if gain_db > 0:
        source_abs = np.abs(source)
        # The knee leaves attenuation and already-loud samples untouched at unity.
        ceiling = np.maximum(source_abs, np.where(source < 0, 32767., 32766.))
        knee = np.maximum(source_abs, .90 * ceiling)
        limited = magnitude > knee
        headroom = ceiling[limited] - knee[limited]
        magnitude[limited] = knee[limited] + headroom * np.tanh(
            (magnitude[limited] - knee[limited]) / np.maximum(headroom, 1.))
    selected[:] = np.rint(np.copysign(magnitude, source)).astype("<i2")
    return samples.tobytes(), int(limited.sum())
