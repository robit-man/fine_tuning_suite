"""Causal features shared by native Whisper guard fitting and replay."""

import numpy as np


MEL_SHAPE = "stock-mel-shape-and-previous-change"
BAND_TEXTURE = "normalized-band-texture"
BAND_TEXTURE_HISTORY = "causal-band-texture-history"
HISTORY_FRAMES = (1, 2, 4)
FEATURE_WIDTHS = {MEL_SHAPE: 160, BAND_TEXTURE: 176, BAND_TEXTURE_HISTORY: 264}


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
