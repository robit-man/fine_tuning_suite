"""Frozen acoustic phone targets on the original PCM word clock."""

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F
from torchaudio.functional import resample

from audit_opening_breath import digest, read_pinned


def phone_teacher(path, receipt):
    from transformers import Wav2Vec2ForCTC

    model_dir = path.parent / "phone-model"
    for entry in receipt["files"]:
        file = model_dir / entry["name"]
        if file.stat().st_size != entry["size"] or digest(file) != entry["sha256"]:
            raise ValueError(f"The phonetic teacher changed: {entry['name']}")
    config = read_pinned(model_dir / "preprocessor_config.json",
                         next(row["sha256"] for row in receipt["files"] if row["name"] == "preprocessor_config.json"))
    if config["sampling_rate"] != 16000 or config["do_normalize"] is not True:
        raise ValueError("Expected the pinned normalized 16 kHz phone teacher")
    return Wav2Vec2ForCTC.from_pretrained(model_dir, local_files_only=True, use_safetensors=True).eval().requires_grad_(False)


def posterior(model, signal):
    samples = resample(signal, 24000, 16000)
    samples = (samples - samples.mean()) / (samples.var(correction=0) + 1e-7).sqrt()
    return model(samples[None]).logits[0].float().log_softmax(dim=-1)


def word_phone_mask(frame_count, intervals, stride, receptive_field, *, prefix_samples=0):
    """Select phone-frame centers inside half-open original 24 kHz word spans."""
    centers = (2 * stride * torch.arange(frame_count, device=intervals.device) + receptive_field - 1) * 24000
    centers -= prefix_samples * (2 * 16000)
    bounds = intervals * (2 * 16000)
    return ((centers >= bounds[:, :1]) & (centers < bounds[:, 1:])).any(dim=0)


def cue_blank_mask(stock, window, word_intervals, stride, receptive_field, blank):
    """Select confident stock blanks whose convolutional fields stay inside a cue and clear of words."""
    start = torch.arange(len(stock), device=stock.device) * stride * 24000
    stop = start + receptive_field * 24000
    left = math.ceil(window[0] * 24000) * 16000
    right = math.floor(window[1] * 24000) * 16000
    word_bounds = word_intervals * 16000
    overlaps_word = ((start < word_bounds[:, 1:]) & (stop > word_bounds[:, :1])).any(dim=0)
    return (start >= left) & (stop <= right) & ~overlaps_word & (stock[:, blank].exp() >= .8)


def retention_kl(predicted, target):
    """Keep the original distribution over phones and the CTC blank."""
    return F.kl_div(predicted, target, log_target=True, reduction="batchmean")


@dataclass
class PhoneTimingTargets:
    windows: torch.Tensor
    mass: torch.Tensor
    arrival: torch.Tensor
    weights: torch.Tensor
    words: int


@torch.no_grad()
def phone_timing_targets(log_probs, anchors, stride, receptive_field, blank, *, prefix_samples=0):
    """Keep stock phone arrival times within independently aligned word windows."""
    device = log_probs.device
    clock = (torch.arange(len(log_probs), device=device) * stride + (receptive_field - 1) / 2) / 16000
    clock -= prefix_samples / 24000
    windows, priorities = [], []
    for word in anchors.values():
        ctc = word["ctc"]
        whisper_start, whisper_end = word["whisper"]
        start = min(ctc["start_s"], whisper_start)
        end = max(ctc["end_s"], whisper_end)
        windows.append((clock >= start - .02) & (clock < end + .02))
        overlap = word["end_s"] - word["start_s"]
        priorities.append(1. + .04 / max(.04, overlap))
    if not windows:
        return None
    windows = torch.stack(windows)
    probabilities = log_probs.exp()
    probabilities[:, blank] = 0.
    emissions = windows[:, :, None] * probabilities
    mass = emissions.sum(dim=1)
    supported = (mass >= .25) & (windows.sum(dim=1, keepdim=True) >= 2)
    weights = supported * mass * log_probs.new_tensor(priorities)[:, None]
    admitted = int(supported.any(dim=1).sum())
    if not admitted:
        return None
    arrival = emissions.cumsum(dim=1) / mass.clamp_min(1e-6)[:, None, :]
    return PhoneTimingTargets(windows, mass, arrival, weights / weights.sum(), admitted)


def phone_timing_cost(log_probs, targets):
    """Penalize transport of phone emissions and loss of aligned phone mass."""
    emissions = targets.windows[:, :, None] * log_probs.exp()
    mass = emissions.sum(dim=1)
    arrived = emissions.cumsum(dim=1) / mass.clamp_min(1e-6)[:, None, :]
    movement = ((arrived - targets.arrival).abs() * targets.windows[:, :, None]).sum(dim=1)
    missing = ((targets.mass - mass) / targets.mass.clamp_min(.25)).clamp_min(0.)
    return ((movement + missing) * targets.weights).sum()


def word_phone_tail(log_probs, stock, targets):
    """Measure the largest word-local posterior changes separately from the utterance average."""
    divergence = F.kl_div(log_probs, stock, log_target=True, reduction="none").sum(dim=-1).clamp_min(0.)
    windows = targets.windows[targets.weights.any(dim=-1)].to(divergence.dtype)
    per_word = (windows @ divergence) / windows.sum(dim=-1)
    return per_word.quantile(.90)


def extra_phone_cost(predicted, stock, mask, blank, tail_fraction):
    """Penalize new phone probability where stock had reliable CTC blank support."""
    increase = (stock[mask, blank].exp() - predicted[mask, blank].exp()).clamp_min(0.)
    count = max(1, round(len(increase) * tail_fraction))
    return increase.topk(count).values.mean()


def confident_phone_cost(predicted, stock, timed, blank):
    """Preserve confident stock phone emissions on the original word clock."""
    evidence, labels = stock.max(dim=-1)
    probabilities = evidence.exp()
    weights = torch.where(timed & (labels != blank), (probabilities - .5).clamp_min(0.), 0.)
    retained = predicted.gather(-1, labels.unsqueeze(-1)).squeeze(-1)
    return ((evidence - retained).clamp_min(0.) * weights).sum() / weights.sum().clamp_min(1e-6)
