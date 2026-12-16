"""Condition the native advance head on learned readiness to leave punctuation."""

from math import isfinite, log
from unicodedata import category

import numpy as np
import torch

from .pause_advance import PREVIOUS_FRAME_RANK, PROJECTION_SEED, previous_frame_projection


def punctuation_suffix(ids, tokenizer, marker):
    """Identify terminal punctuation following a spoken token in complete input."""
    if len(ids) < 3 or tokenizer.id_to_token(ids[-1]) != "<|im_end|>":
        return ()
    start = len(ids) - 1
    while start:
        item = ids[start - 1]
        if item == marker:
            break
        piece = tokenizer.decode([item], skip_special_tokens=False).strip()
        if not piece or not all(category(char).startswith("P") for char in piece):
            break
        start -= 1
    if not 0 < start < len(ids) - 1 or ids[start - 1] == marker:
        return ()
    preceding = tokenizer.decode([ids[start - 1]], skip_special_tokens=False).strip()
    if preceding.startswith("<|") or not any(char.isalnum() for char in preceding):
        return ()
    return tuple(range(start, len(ids) - 1))


def transfer_to_next(logits, amount):
    """Move probability mass from holding to a one-token advance."""
    probabilities = logits.float().softmax(-1)
    transferred = probabilities[..., 0] * amount
    moved = torch.cat(((probabilities[..., 0] - transferred)[..., None],
                       (probabilities[..., 1] + transferred)[..., None], probabilities[..., 2:]), dim=-1)
    updated = moved.clamp_min(torch.finfo(moved.dtype).tiny).log()
    return torch.where(amount[..., None] > 0, updated.to(logits.dtype), logits)


class PunctuationAdvance:
    """Single-slot adapter for the stock Talker frame graph."""

    def __init__(self, state, receipt, tokenizer, marker, strength):
        model = receipt["model"]
        weights = model["weights"]
        threshold = model["threshold"]
        width = state.fprev.shape[-1]
        if (state.pos.numel() != 1 or not isfinite(strength) or not 0. <= strength <= 1.
                or model["projection"] != {"rank": PREVIOUS_FRAME_RANK, "seed": PROJECTION_SEED, "width": width}
                or len(weights) != PREVIOUS_FRAME_RANK + 1 or not 0. < threshold < 1.
                or not all(isfinite(value) for value in [*weights, model["bias"]])):
            raise ValueError("Punctuation advance requires a finite pinned readout and one native slot")
        self.state, self.tokenizer, self.marker, self.strength = state, tokenizer, marker, strength
        projected = previous_frame_projection(width) @ np.asarray(weights[1:], dtype=np.float32)
        self.frame_weights = torch.as_tensor(projected, device=state.pos.device)
        self.dwell_weight = weights[0]
        self.bias = model["bias"]
        self.threshold = log(threshold / (1. - threshold))
        self.permitted = torch.zeros(state.Smax, dtype=torch.bool, device=state.pos.device)
        self.length = torch.zeros_like(state.n)
        self.previous_cursor = torch.zeros_like(state.cur)
        self.dwell = torch.zeros_like(state.cur)
        self.applied = torch.zeros_like(state.cur, dtype=torch.bool)

    def load_tokens(self, ids):
        if not 0 < len(ids) <= self.permitted.numel():
            raise ValueError("Punctuation advance text exceeds native cursor capacity")
        self.permitted.zero_()
        self.length.fill_(len(ids))
        for cursor in punctuation_suffix(ids, self.tokenizer, self.marker):
            self.permitted[cursor] = True

    def clear_tokens(self):
        self.permitted.zero_()
        self.length.zero_()

    def __call__(self, _module, _inputs, logits):
        state = self.state
        fresh = state.pos == 0
        dwell = torch.where(~fresh & (state.cur == self.previous_cursor), self.dwell + 1, 0)
        with torch.autocast(device_type=state.fprev.device.type, enabled=False):
            score = state.fprev.float() @ self.frame_weights + dwell.float().log1p() * self.dwell_weight + self.bias
            eligible = (~fresh & (state.n == self.length)
                        & self.permitted.index_select(0, state.cur.clamp(0, state.Smax - 1)))
            amount = torch.where(eligible & (score >= self.threshold), self.strength * score.sigmoid(), 0.)
        self.previous_cursor.copy_(state.cur)
        self.dwell.copy_(dwell)
        self.applied.copy_(amount > 0)
        return transfer_to_next(logits, amount)
