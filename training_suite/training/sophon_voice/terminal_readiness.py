"""Small causal readout on the final spoken token and its punctuation."""

from math import isfinite

import torch
from torch.nn.functional import cosine_similarity

from .punctuation_advance import punctuation_suffix, transfer_to_next

FEATURES = ("log_terminal_age", "log_token_age", "is_punctuation", "log_energy", "frame_similarity")
DURATION_FEATURES = ("terminal_age", "token_age", *FEATURES[2:])


def features(age, dwell, punctuation, previous, earlier, *, linear_time=False):
    """Only completed frames may enter the prediction for the next advance."""
    energy = previous.float().square().mean(-1).clamp_min(1e-12).log()
    similarity = cosine_similarity(previous.float(), earlier.float(), dim=-1)
    age, dwell = age.float(), dwell.float()
    if not linear_time:
        age, dwell = age.log1p(), dwell.log1p()
    return torch.stack((age, dwell, punctuation.float(), energy, similarity), -1)


class TerminalReadiness:
    """Single-slot capture hook. Fresh turns and incomplete text cannot inherit a completion."""

    def __init__(self, state, receipt, tokenizer, marker, strength):
        model = receipt["model"]
        weights = model["weights"]
        self.linear_time = model.get("objective", "binary") == "remaining_time"
        if (
            model.get("objective", "binary") not in ("binary", "remaining_time")
            or model["features"] != list(DURATION_FEATURES if self.linear_time else FEATURES)
            or len(weights) != len(FEATURES)
            or state.pos.numel() != 1
            or state.fprev.shape != (1, model["width"])
            or not 0 <= strength <= 1
            or not all(isfinite(v) for v in [*weights, model["bias"], model["cutoff"]])
        ):
            raise ValueError("Invalid terminal readout or capture geometry")
        self.state = state
        self.tokenizer = tokenizer
        self.marker = marker
        self.strength = strength
        self.weights = torch.tensor(weights, dtype=torch.float32, device=state.pos.device)
        self.bias = model["bias"]
        self.cutoff = model["cutoff"]
        self.length = torch.zeros_like(state.n)
        self.start = torch.full_like(state.cur, state.Smax)
        self.previous_cursor = torch.zeros_like(state.cur)
        self.age = torch.zeros_like(state.cur)
        self.dwell = torch.zeros_like(state.cur)
        self.earlier = torch.zeros_like(state.fprev)
        self.applied = torch.zeros_like(state.cur, dtype=torch.bool)

    def load_tokens(self, ids):
        if not 0 < len(ids) <= self.state.Smax:
            raise ValueError("Input exceeds the native reading cursor capacity")
        suffix = punctuation_suffix(ids, self.tokenizer, self.marker)
        # An event marker following the final word disables the entire intervention.
        self.length.fill_(len(ids))
        self.start.fill_(suffix[0] - 1 if suffix else self.state.Smax)

    def clear_tokens(self):
        self.length.zero_()
        self.start.fill_(self.state.Smax)

    def __call__(self, _module, _inputs, logits):
        s = self.state
        fresh = s.pos == 0
        active = (s.n == self.length) & (s.cur >= self.start) & (s.cur < self.length - 1)
        age = torch.where(active & ~fresh, self.age, 0)
        dwell = torch.where(~fresh & (s.cur == self.previous_cursor), self.dwell + 1, 0)
        with torch.autocast(device_type=s.pos.device.type, enabled=False):
            values = features(
                age,
                dwell,
                s.cur > self.start,
                s.fprev,
                torch.where((s.pos >= 2)[:, None], self.earlier, 0.0),
                linear_time=self.linear_time,
            )
            score = values @ self.weights + self.bias
            amount = torch.where(active & ~fresh & (score >= self.cutoff), self.strength * score.sigmoid(), 0.0)
        self.previous_cursor.copy_(s.cur)
        self.age.copy_(torch.where(active, age + 1, 0))
        self.dwell.copy_(dwell)
        self.earlier.copy_(s.fprev)
        self.applied.copy_(amount > 0)
        return transfer_to_next(logits, amount)
