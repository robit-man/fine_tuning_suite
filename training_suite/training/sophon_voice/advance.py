"""Bounded style conditioning for the original native advance head."""

from hashlib import sha256
from math import sqrt

import torch


MAX_TILT = .45
MAX_TRANSPORT = .30


def controls_digest(controls):
    digest = sha256()
    for name, value in sorted(controls.items()):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(value.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes())
    return digest.hexdigest()


def terminal_advance_scale(cursor, token_count, lookahead):
    """Fade out the learned correction as the terminal token enters native lookahead."""
    remaining = token_count - 1 - cursor
    if lookahead == 0:
        return (remaining > 0).float()
    return ((remaining.float() - lookahead) / lookahead).clamp(0., 1.)


def terminal_fractional_progress(progress, cursor, control_delta, scale):
    """Remove the control's carried progress only inside the current native token."""
    native = progress - control_delta
    same_token = native.floor() == cursor
    return torch.where((scale == 0) & same_token, native, progress)


def expected_advance(logits):
    steps = torch.arange(logits.shape[-1], device=logits.device)
    return (logits.float().softmax(-1) * steps).sum(-1)


def tilt_logits(hidden, baseline, coefficients, *, scale=1.):
    """Tilt expected cursor advance within the frozen logistic head's support."""
    tilt = (hidden.float() @ coefficients[:-1] / sqrt(hidden.shape[-1]) + coefficients[-1]).clamp(-MAX_TILT, MAX_TILT)
    increments = torch.arange(baseline.shape[-1], dtype=torch.float32, device=baseline.device)
    return baseline.float() + (tilt * scale)[..., None] * increments


def transport_probabilities(hidden, baseline, coefficients, *, scale=1.):
    """Move a bounded share of the head's mass by one supported advance step."""
    amount = (hidden.float() @ coefficients[:-1] / sqrt(hidden.shape[-1]) + coefficients[-1])
    amount = (amount.clamp(-MAX_TRANSPORT, MAX_TRANSPORT) * scale)[..., None]
    probabilities = baseline.float().softmax(-1)
    zero = torch.zeros_like(probabilities[..., :1])
    right = torch.cat((zero, probabilities[..., :-2], probabilities[..., -2:].sum(-1, keepdim=True)), dim=-1)
    left = torch.cat((probabilities[..., :2].sum(-1, keepdim=True), probabilities[..., 2:], zero), dim=-1)
    delta = torch.where(amount >= 0., amount * (right - probabilities), -amount * (left - probabilities))
    return probabilities + delta, amount


def transport_logits(hidden, baseline, coefficients, *, scale=1.):
    probability, amount = transport_probabilities(hidden, baseline, coefficients, scale=scale)
    return torch.where(amount == 0., baseline.float(), probability.clamp_min(torch.finfo(probability.dtype).tiny).log())
