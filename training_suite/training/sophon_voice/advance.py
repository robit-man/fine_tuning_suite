"""Bounded style conditioning for the original native advance head."""

from hashlib import sha256
from math import sqrt

import torch


MAX_TILT = .45


def controls_digest(controls):
    digest = sha256()
    for name, value in sorted(controls.items()):
        digest.update(name.encode("utf-8") + b"\0")
        digest.update(value.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy().tobytes())
    return digest.hexdigest()


def tilt_logits(hidden, baseline, coefficients):
    """Tilt expected cursor advance within the frozen logistic head's support."""
    tilt = (hidden.float() @ coefficients[:-1] / sqrt(hidden.shape[-1]) + coefficients[-1]).clamp(-MAX_TILT, MAX_TILT)
    increments = torch.arange(baseline.shape[-1], dtype=torch.float32, device=baseline.device)
    return baseline.float() + tilt[..., None] * increments
