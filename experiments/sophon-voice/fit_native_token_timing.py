"""Train a bounded advance transport against independently timed token transitions."""

from collections import defaultdict
from math import sqrt

import numpy as np
import torch
from torch.nn import functional as F

from training_suite.training.sophon_voice.advance import transport_probabilities
from training_suite.training.sophon_voice.data import transcript_digest


def retimed_progress(edges, original, intervals):
    """Warp word interiors on the original clock and retain time between words."""
    intervals = sorted((start, end, change) for (start, end), change in intervals if end > start)
    if not intervals:
        return original[1:].copy()
    marks = np.asarray(intervals, dtype=float)
    # Adjacent recognizer spans can overlap slightly. Split the shared interval
    # so the same native frame cannot receive two competing duration changes.
    for current, following in zip(marks[:-1], marks[1:], strict=True):
        if current[1] > following[0]:
            split = (current[1] + following[0]) * .5
            current[1], following[0] = split, split
    widths = marks[:, 1] - marks[:, 0]
    marks = marks[widths > 0.]
    widths = widths[widths > 0.]
    change = np.clip(marks[:, 2] / 1000., -.23 * widths, .28 * widths)
    knots = np.unique(np.r_[edges, marks[:, :2].ravel()])
    fraction = ((knots[:, None] - marks[:, 0]) / widths).clip(0., 1.)
    mapped = knots + fraction @ change
    if not np.all(np.diff(mapped) > 0.):
        raise ValueError("Word-duration supervision must preserve the native time order")
    before = np.interp(edges[1:], mapped, knots)
    return np.interp(before, edges, original)


def make_examples(captured, records, edges, progress, head):
    hidden, logits, scale, expected = head
    script = transcript_digest(captured["tagged_text"])
    before = np.asarray(progress[:-1])
    trace = np.asarray(captured["advance_dynamics"][:len(before)])
    after = np.asarray(progress[1:])
    integer = trace[:, 4].astype(int)
    expected_cpu = expected.cpu().numpy()
    enabled = scale.cpu().numpy() > 0.
    # The stock stall guard can replace accumulated fractional progress with
    # a forced integer transition. Its offset cannot survive that replacement.
    forced = (integer > trace[:, 1]) & (abs(after - before - expected_cpu) > .5) & (after == integer)
    reset = np.maximum.accumulate(np.where(forced | ~enabled, np.arange(len(before)) + 1, 0))
    groups = defaultdict(list)
    for style, grade, native, duration, source in records:
        ctc = native["ctc"]
        groups[(style, grade)].append((((ctc["start_s"], ctc["end_s"]), native["whisper"]), duration, source))
    examples = {}
    for key, records in groups.items():
        desired = np.stack([retimed_progress(edges, progress, [(span[axis], duration[axis])
                                                                for span, duration, _ in records])
                            for axis in (0, 1)])
        rounded = np.floor(desired + 1e-6).astype(int)
        agreed = (rounded[0] == rounded[1]) & enabled & ~forced
        if not agreed.any():
            continue
        tensor = hidden.new_tensor
        target = tensor(rounded[0])
        original = tensor(integer)
        examples[key] = {
            "script": script, "cases": int(agreed.sum()),
            "recovered": sum(2 for _, _, origin in records if origin == "recovered"),
            "head": head, "progress": tensor(after), "reset": tensor(reset, dtype=torch.long),
            "agreed": tensor(agreed, dtype=torch.bool), "target_token": target, "target_progress": tensor(desired.mean(0)),
            "requested_move": target != original,
        }
    return examples


def prediction(row, condition):
    hidden, logits, scale, expected = row["head"]
    distribution, _ = transport_probabilities(hidden, logits, condition, scale=scale)
    steps = torch.arange(logits.shape[-1], device=logits.device, dtype=logits.dtype)
    delta = distribution @ steps - expected
    cumulative = F.pad(delta.cumsum(0), (1, 0))
    return row["progress"] + cumulative[1:] - cumulative[row["reset"]], delta


def optimize(rows, blank, mode, iterations):
    if not any((row["requested_move"] & row["agreed"]).any() for row in rows):
        return blank
    shape = blank if mode == "context" else blank[-1:]
    weights = torch.nn.Parameter(torch.zeros_like(shape))
    optimizer = torch.optim.AdamW([weights], lr=.04)
    for _ in range(iterations):
        optimizer.zero_grad(set_to_none=True)
        condition = weights if mode == "context" else F.pad(weights, (len(blank) - 1, 0))
        costs = []
        for row in rows:
            progress, delta = prediction(row, condition)
            changed = row["requested_move"].float()
            target = row["target_token"]
            margin = .04 * changed
            interval_loss = (F.relu(target + margin - progress) + F.relu(progress - target - 1. + margin))
            weighted = (interval_loss * (1. + 2. * changed))[row["agreed"]].mean()
            fine = (progress - row["target_progress"]).abs()[row["agreed"]].mean()
            costs.append(weighted + .08 * fine + .25 * delta.square().mean())
        loss = torch.stack(costs).mean() + .008 * weights.square().sum() / sqrt(len(weights))
        loss.backward()
        torch.nn.utils.clip_grad_norm_([weights], 1., error_if_nonfinite=True)
        optimizer.step()
    selected = weights if mode == "context" else F.pad(weights, (len(blank) - 1, 0))
    return selected.detach()


@torch.no_grad()
def transition_error(row, condition):
    progress, _ = prediction(row, condition)
    eligible = row["agreed"]
    observed = progress.add(1e-6).floor()
    return float((observed - row["target_token"]).abs()[eligible].mean())
