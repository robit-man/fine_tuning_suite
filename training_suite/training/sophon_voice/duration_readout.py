"""Learned style-conditioned native Talker duration and stop readouts."""

import torch
from torch import nn

from .advance import expected_advance


def clock_features(progress, cursor, stall, token_count, stall_limit):
    """Describe actual decoder state using relative token phase and dwell."""
    phase = (progress - cursor).clamp(0., 1.)
    dwell = (stall.float() / stall_limit).clamp(0., 1.)
    remaining = ((token_count - 1 - cursor).float() / (token_count - 1).clamp_min(1)).clamp(0., 1.)
    return torch.stack((phase, dwell, remaining), dim=-1)


class DurationReadout(nn.Module):
    """A shared low-rank residual conditioned on continuous delivery controls."""

    def __init__(self, width: int, controls: int, rank: int, advance_classes: int = 4):
        super().__init__()
        self.down = nn.Linear(width + 3, rank, bias=False)
        self.style = nn.Linear(controls, rank, bias=False)
        self.up = nn.Linear(rank, advance_classes + 1, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, hidden, state, control, advance, stop):
        features = torch.cat((hidden.float(), state.float()), dim=-1)
        gate = self.style(control.float())
        residual = self.up(self.down(features).tanh() * gate)
        active = control.ne(0).any(dim=-1, keepdim=True)
        new_advance = torch.where(active, advance.float() + residual[..., :-1], advance.float())
        new_stop = torch.where(active.squeeze(-1), stop.float() + residual[..., -1], stop.float())
        return new_advance, new_stop


@torch.no_grad()
def duration_distribution(baseline, desired):
    """Minimum-KL tilt of the native probabilities to the required expectation."""
    logits = baseline.float()
    if desired.shape != logits.shape[:-1] or not torch.isfinite(desired).all():
        raise ValueError("Duration expectation must match the native advance grid")
    steps = torch.arange(logits.shape[-1], device=logits.device)
    if torch.any(desired <= 0) or torch.any(desired >= steps[-1]):
        raise ValueError("Duration expectation must be strictly inside the native support")
    bound = logits.amax(-1) - logits.amin(-1) + 80.
    low, high = -bound, bound
    for _ in range(36):
        midpoint = (low + high) / 2
        observed = expected_advance(logits + midpoint[..., None] * steps)
        low = torch.where(observed < desired, midpoint, low)
        high = torch.where(observed >= desired, midpoint, high)
    tilted = logits + ((low + high) / 2)[..., None] * steps
    if not torch.allclose(expected_advance(tilted), desired, atol=3e-5, rtol=1e-5):
        raise ValueError("Native probability tilt failed to attain the registered expectation")
    return tilted.log_softmax(-1)
