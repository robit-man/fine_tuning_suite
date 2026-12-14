"""Causal features shared by native Whisper guard fitting and replay."""

from collections import deque
from dataclasses import dataclass

import numpy as np


MEL_SHAPE = "stock-mel-shape-and-previous-change"
BAND_TEXTURE = "normalized-band-texture"
BAND_TEXTURE_HISTORY = "causal-band-texture-history"
BAND_TEXTURE_RELATIVE_ENVELOPE = "causal-band-texture-relative-envelope"
HISTORY_FRAMES = (1, 2, 4)
ENVELOPE_TIMES_MS = (250, 500, 1000)
MEL_FRAME_MS = 20
FEATURE_WIDTHS = {MEL_SHAPE: 160, BAND_TEXTURE: 176, BAND_TEXTURE_HISTORY: 264, BAND_TEXTURE_RELATIVE_ENVELOPE: 344}
HISTORY = {"rising-40ms": 2, "rising-60ms": 3}
TRENDS = ("rising", "signed", *HISTORY)
TREND_GAIN = .5
TREND_LIMIT = 2.


@dataclass
class EnvelopeState:
    peak: float = -float("inf")
    envelope: np.ndarray | None = None


def band_texture(context):
    pair = context.reshape(len(context), 2, 80)
    slope = np.diff(pair, axis=-1, prepend=pair[:, :, :1])
    scale = np.maximum(np.sqrt(np.mean(slope ** 2, axis=-1, keepdims=True)), 0.1)
    normalized = slope / scale
    mean_abs = np.mean(np.abs(normalized).reshape(len(context), 2, 8, 10), axis=-1)
    return np.column_stack((normalized.reshape(len(context), 160), mean_abs.reshape(len(context), 16)))


def with_history(texture, frames, previous=None):
    current = np.column_stack((texture[:, :80], texture[:, 160:168]))
    if previous is None:
        previous = np.repeat(current[:1], frames, axis=0)
    timeline = np.concatenate((previous, current))
    past = np.zeros_like(current)
    for offset in range(frames):
        past += timeline[offset:offset + len(current)]
    return np.column_stack((texture, past / frames)), timeline[-frames:].copy()


def difference(shapes, levels, decay, floor, margin, state, *, peak_release=0.):
    residual = np.zeros_like(shapes)
    for index, (shape, level) in enumerate(zip(shapes, levels, strict=True)):
        state.peak = max(state.peak - peak_release, float(level))
        if level < max(floor, state.peak - margin):
            continue
        if state.envelope is None:
            state.envelope = shape.copy()
            continue
        delta = shape - state.envelope
        residual[index] = delta
        state.envelope += (1. - decay) * delta
    return residual


def portable_logits(features, model):
    linear = np.einsum("fi,i->f", features, model["linear_coef"], dtype=np.float64) + model["linear_bias"]
    hidden = np.einsum("fi,hi->fh", features, model["hidden_coef"], dtype=np.float64) + model["hidden_bias"]
    residual = np.einsum("fh,h->f", np.tanh(hidden), model["output_coef"], dtype=np.float64)
    return linear + residual


def trend_scores(scores, active, start, mode, previous=None):
    """Use only the preceding active scores in the current span."""
    if mode is None or not len(scores):
        return scores, previous
    if mode in HISTORY:
        history = deque(() if previous is None else previous, maxlen=HISTORY[mode])
        adjusted = scores.copy()
        for index, value in enumerate(scores):
            if start[index] or not active[index]:
                history.clear()
            if active[index]:
                if history:
                    rise = float(value) - sum(history) / len(history)
                    adjusted[index] += TREND_GAIN * max(0., min(TREND_LIMIT, rise))
                history.append(float(value))
        return adjusted, tuple(history) if history else None
    history = np.r_[scores[0] if previous is None else previous, scores[:-1]]
    change = np.where(active & ~start, scores - history, 0.)
    lower = 0. if mode == "rising" else -TREND_LIMIT
    adjusted = scores + TREND_GAIN * np.clip(change, lower, TREND_LIMIT)
    return adjusted, float(scores[-1]) if active[-1] else None


def hysteresis(scores, active, start, cutoff, enter, keep, latch=False):
    decision = np.empty(len(scores), dtype=np.bool_)
    for index, score in enumerate(scores):
        if active[index]:
            continuation = latch and not start[index]
            decision[index] = score >= (cutoff - keep if continuation else cutoff + enter)
            latch = decision[index]
        else:
            decision[index] = score >= cutoff
            latch = False
    return decision, latch
