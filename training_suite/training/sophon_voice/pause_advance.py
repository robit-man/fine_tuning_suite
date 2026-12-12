"""Use the previous generated speech frame to gate native pause advance."""

from hashlib import sha256
import json
from math import isfinite, log, log1p

import numpy as np
import torch


PAUSE_CUE = frozenset(",.?!;:—…")
PREVIOUS_FRAME_RANK = 96
PROJECTION_SEED = 20261211
TOKEN_FEATURES = ("punctuation", "starts_word", "word_chars")
CLOCK_FEATURES = ("position", "dwell", "frame", "previous_advance")


def previous_frame_projection(width):
    random = np.random.default_rng(PROJECTION_SEED)
    return random.standard_normal((width, PREVIOUS_FRAME_RANK), dtype=np.float32) / np.float32(width ** .5)


def pause_token_features(token):
    return float(bool(PAUSE_CUE.intersection(token))), float(token.startswith(" ")), log1p(len(token.strip()))


def pause_tilts_digest(tilts):
    return sha256(json.dumps(tilts, sort_keys=True, allow_nan=False).encode()).hexdigest()


def scale_pause_progress(logits, log_rate):
    """Rescale expected progress by transferring probability to or from the zero step."""
    moving = logits.float().softmax(-1)[..., 1:]
    tiny = torch.finfo(moving.dtype).tiny
    available = moving.sum(dim=-1, keepdim=True).clamp_min(tiny)
    rate = torch.minimum(log_rate.exp()[..., None], (1. - 1e-6) / available)
    moving = moving * rate
    stalled = 1. - moving.sum(dim=-1, keepdim=True)
    scaled = torch.cat((stalled, moving), dim=-1).clamp_min(tiny).log()
    return torch.where(log_rate[..., None] == 0, logits, scaled)


class PreviousFramePauseGate:
    """A frozen, single-slot classifier that runs inside the native frame graph."""

    def __init__(self, state, receipt, tokenizer):
        fit = receipt["models"]["previous_frame"]
        coeff = dict(zip(fit["features"], fit["coefficients"], strict=True))
        frame_features = [f"previous_frame_{index:02d}" for index in range(PREVIOUS_FRAME_RANK)]
        if (state.pos.numel() != 1 or set(coeff) != {*TOKEN_FEATURES, *CLOCK_FEATURES, *frame_features}
                or receipt["previous_frame_projection"] != {"rank": PREVIOUS_FRAME_RANK, "seed": PROJECTION_SEED}
                or not 0 < fit["threshold"] < 1
                or not all(isfinite(value) for value in [*coeff.values(), fit["intercept"]])):
            raise ValueError("The native pause gate requires the pinned preceding-frame classifier and single slot")
        self.state = state
        self.tokenizer = tokenizer
        device = state.pos.device
        self.frame_weights = torch.as_tensor(previous_frame_projection(state.fprev.shape[-1]) @
                                             np.asarray([coeff[name] for name in frame_features], dtype=np.float32),
                                             device=device)
        self.clock_weights = torch.tensor([coeff[name] for name in CLOCK_FEATURES], dtype=torch.float32, device=device)
        self.token_weights = [coeff[name] for name in TOKEN_FEATURES]
        self.token_bias = torch.zeros(state.Smax, dtype=torch.float32, device=device)
        self.threshold = log(fit["threshold"] / (1. - fit["threshold"])) - fit["intercept"]
        self.previous_cursor = torch.zeros_like(state.cur)
        self.dwell = torch.zeros_like(state.cur)
        self.last_gate = torch.zeros_like(state.cur, dtype=torch.bool)

    def load_tokens(self, ids):
        if not 0 < len(ids) <= self.token_bias.numel():
            raise ValueError("Pause gate text exceeds native cursor capacity")
        biases = [sum(coef * value for coef, value in zip(self.token_weights,
                    pause_token_features(self.tokenizer.decode([index], skip_special_tokens=False)), strict=True))
                  for index in ids]
        self.token_bias.zero_()
        self.token_bias[:len(ids)].copy_(self.token_bias.new_tensor(biases))

    def __call__(self):
        state = self.state
        first = state.pos == 0
        dwell = torch.where(~first & (state.cur == self.previous_cursor), self.dwell + 1, 0)
        last = torch.where(first, -1, self.previous_cursor)
        base = torch.stack((state.cur, dwell, state.pos, (state.cur - last).clamp_min(0)), dim=-1).float().log1p()
        # Match training's float projection inside the decoder's mixed precision graph.
        with torch.autocast(device_type=state.fprev.device.type, enabled=False):
            previous = state.fprev.float() @ self.frame_weights
            score = base @ self.clock_weights + torch.where(first, 0., previous)
        score += self.token_bias.index_select(0, state.cur.clamp(0, state.Smax - 1))
        self.previous_cursor.copy_(state.cur)
        self.dwell.copy_(dwell)
        self.last_gate.copy_((score >= self.threshold) & (state.cur < state.n - 1))
        return self.last_gate
