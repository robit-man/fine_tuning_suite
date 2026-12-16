"""Penalize added low-band prominence at the recorded native PCM joins."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate

import numpy as np
from scipy.signal import butter, sosfreqz
import torch
from torch.nn import functional as F

from audit_chunk_seams import BANDS, step_reference
from fit_e2_packet_waveform import FILTER_PADDING, LEVEL_WIDTH, SAMPLE_RATE


@dataclass
class JoinGuard:
    response: torch.Tensor
    centers: torch.Tensor
    offsets: torch.Tensor
    stock_levels: torch.Tensor
    steps: torch.Tensor | None = None
    step_limits: torch.Tensor | None = None


def emitted_joins(windows, samples):
    """Recover joins from emitted slices, including grouped and final calls."""
    lengths = [size for batch in windows
               for _, _, size in sorted(entry for window in batch for entry in window.slices) if size]
    if not lengths or any(size <= 0 for size in lengths) or sum(lengths) != samples:
        raise ValueError("Native emitted slices must account for every PCM sample")
    return list(accumulate(lengths))[:-1]


@lru_cache(maxsize=128)
def join_response(samples):
    frequencies = np.fft.rfftfreq(samples + 2 * FILTER_PADDING, 1 / SAMPLE_RATE)
    filt = butter(3, BANDS[0], btype="bandpass", fs=SAMPLE_RATE, output="sos")
    return torch.from_numpy(np.abs(sosfreqz(filt, worN=frequencies, fs=SAMPLE_RATE)[1])**2).float()


def join_levels(audio, response, centers, offsets):
    padded = F.pad(audio[None, None], (FILTER_PADDING, FILTER_PADDING), mode="reflect")[0, 0]
    filtered = torch.fft.irfft(torch.fft.rfft(padded) * response, n=len(padded))[FILTER_PADDING:-FILTER_PADDING]
    integral = F.pad(filtered.square().cumsum(0, dtype=torch.float64), (1, 0))
    sample = centers[..., None] + offsets
    start = sample - LEVEL_WIDTH // 2
    energy = (integral[start + LEVEL_WIDTH] - integral[start]) / LEVEL_WIDTH
    return (10 * energy.clamp_min(1e-10).log10()).to(audio.dtype)


@torch.no_grad()
def prepare_join_guard(stock, windows, *, fixed_reference=False):
    joins = emitted_joins(windows, len(stock))
    if not joins:
        return None
    ends = [*joins[1:], len(stock)]
    # Match the diagnostic's 22 ms near window and 50–110 ms flanks.
    near, inner, outer = (round(SAMPLE_RATE * amount) for amount in (.022, .05, .11))
    margin = outer + LEVEL_WIDTH // 2
    if fixed_reference:
        positions = [join for join in joins if margin <= join < len(stock) - margin]
    else:
        positions = [(left, (left + right) // 2) for left, right in zip(joins, ends, strict=True)
                     if margin <= left and (left + right) // 2 < len(stock) - margin]
    if not positions:
        return None
    centers = torch.tensor(positions, device=stock.device)
    stride = SAMPLE_RATE // 500
    close = torch.arange(-near, near + 1, stride, device=stock.device)
    flank = torch.arange(inner, outer, stride, device=stock.device)
    offsets = torch.cat((close, -flank, flank))
    response = join_response(len(stock)).to(stock.device)
    levels = join_levels(stock, response, centers, offsets)
    guard = JoinGuard(response, centers, offsets, prominence(levels, len(close)))
    if fixed_reference:
        reference = list(step_reference(stock.detach().cpu().numpy(), joins))
        steps, observed, normal = zip(*reference, strict=True)
        guard.steps = torch.tensor(steps, device=stock.device)
        guard.step_limits = torch.maximum(torch.tensor(observed, device=stock.device),
                                          torch.tensor(normal, device=stock.device))
    return guard


def prominence(levels, close):
    peak = levels[..., :close].amax(dim=-1)
    flank = levels[..., close:].median(dim=-1).values
    return torch.stack((peak, peak - flank), dim=-1)


def emitted_join_cost(audio, guard, *, median_margin_db=0.):
    if guard is None:
        return audio.sum() * 0.
    near = round(SAMPLE_RATE * .022)
    close = 1 + (near * 2) // (SAMPLE_RATE // 500)
    levels = join_levels(audio, guard.response, guard.centers, guard.offsets)
    change = prominence(levels, close) - guard.stock_levels
    peak, local = change.unbind(dim=-1)
    if guard.steps is not None:
        steps = (audio[guard.steps] - audio[guard.steps - 1]).abs()
        excess = (steps / guard.step_limits - 1.).clamp_min(0.).log1p().mean()
        cost = (peak.clamp_min(0.) + local.clamp_min(0.)).mean() / 30. + excess
        if median_margin_db:
            # Qualification compares the medians over all joins within a recording.
            stock_prominence = guard.stock_levels[:, 1]
            shift = (stock_prominence + local).quantile(.5) - stock_prominence.quantile(.5)
            cost = cost + (shift + median_margin_db).clamp_min(0.) / 10.
        return cost
    added_peak = peak[:, 0].clamp_min(0.)
    added_prominence = local[:, 0].clamp_min(0.)
    added_contrast = (local[:, 0] - local[:, 1]).clamp_min(0.)
    return (added_peak + added_prominence + added_contrast).mean() / 30.
