"""Fit a causal lexical-onset readout on native E2 human mel features."""

import argparse
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from safetensors.numpy import load_file
from safetensors.torch import save_file
import torch
from torch import nn
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json


MEL_HOP = 480
FRAME_S = .02
MASK_MARGIN = .04
RELIABLE_S = .08
EARLY_S = .12
MAX_DEV_EARLY = .05
THRESHOLDS = (.20, .35, .50, .65, .75, .85, .90, .95, .98)


class OnsetReadout(nn.Module):
    """A nine-frame causal filter without clip-wide statistics at inference."""

    def __init__(self, bands):
        super().__init__()
        self.projection = nn.Conv1d(bands, 24, 5)
        self.output = nn.Conv1d(24, 1, 5)

    def forward(self, frames):
        hidden = F.gelu(self.projection(F.pad(frames.transpose(1, 2), (4, 0))))
        return self.output(F.pad(hidden, (4, 0))).squeeze(1)


def features(targets, codec, batches):
    cohorts = {}
    for row in targets["rows"]:
        cohorts.setdefault(row["split"], []).append(row)
    for name, rows in cohorts.items():
        values = []
        for row in rows:
            path = codec / row["codec_file"]
            if digest(path) != row["codec_file_sha256"]:
                raise ValueError(f"training feature bytes changed for {row['id']}")
            raw = load_file(path)["speech_feat"][0]
            if raw.ndim != 2 or raw.shape[1] != 80 or not np.isfinite(raw).all():
                raise ValueError(f"invalid native prompt mels for {row['id']}")
            values.append(torch.from_numpy(raw))
        padded = nn.utils.rnn.pad_sequence(values, batch_first=True)
        batches[name] = (padded.cuda(), torch.tensor([len(value) for value in values], device="cuda"),
                         torch.tensor([row["first_word_onset_sample_24k"] for row in rows], device="cuda"), rows)


def prepare_supervision(frames, lengths, starts):
    centers = torch.arange(frames.shape[1], device=frames.device) * MEL_HOP + MEL_HOP // 2
    difference = (centers[None] - starts[:, None]) / 24000
    active = torch.arange(frames.shape[1], device=frames.device)[None] < lengths[:, None]
    near = (difference.abs() <= MASK_MARGIN) & active
    early = (difference < -MASK_MARGIN) & active
    if not near.any(dim=1).all():
        raise ValueError("a human onset is missing from the recorded mel clock")
    return near, early


def fit(kind, args, batches):
    frames, lengths, starts, _ = batches["train"]
    near, early = prepare_supervision(frames, lengths, starts)
    select = torch.arange(frames.shape[1], device=frames.device)[None] < lengths[:, None]
    if kind == "energy":
        frames = frames.mean(dim=-1, keepdim=True)
    center = frames[select].mean(dim=0)
    scale = frames[select].std(dim=0).clamp_min(.05)
    run_started = perf_counter()
    torch.manual_seed(args.seed)
    model = OnsetReadout(frames.shape[-1]).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    scaled = (frames - center) / scale
    losses = []
    for _ in range(args.epochs):
        model.train()
        for ix in torch.randperm(len(frames), device=frames.device).split(32):
            positive, negative = near[ix], early[ix]
            optimizer.zero_grad(set_to_none=True)
            logits = model(scaled[ix])
            # Normalize both terms within each example to avoid selecting a
            # predictor mostly from cases with the longest preceding gaps.
            loss = ((F.softplus(-logits) * positive).sum(dim=1) / positive.sum(dim=1).clamp_min(1)
                    + (F.softplus(logits) * negative).sum(dim=1) / negative.sum(dim=1).clamp_min(1)).mean()
            loss.backward()
            optimizer.step()
        losses.append(float(loss.detach()))
    return model.eval(), center, scale, {"elapsed_seconds": perf_counter() - run_started, "epoch_final_batches": losses}


@torch.inference_mode()
def measure(model, kind, center, scale, batch, threshold):
    frames, lengths, starts, rows = batch
    active = torch.arange(frames.shape[1], device=frames.device)[None] < lengths[:, None]
    if kind == "energy":
        frames = frames.mean(dim=-1, keepdim=True)
    scores = model((frames - center) / scale).sigmoid()
    hits = (scores >= threshold) & active
    positions = hits.int().argmax(dim=1)
    offsets = (positions * MEL_HOP + MEL_HOP // 2 - starts) / 24000
    return rows, [s if admitted else None for s, admitted in zip(offsets.tolist(), hits.any(dim=1).tolist(), strict=True)]


def scores(offsets):
    finite = [span for span in offsets if span is not None]
    return {
        "count": len(offsets), "missed": len(offsets) - len(finite),
        "within_80ms": sum(abs(span) <= RELIABLE_S for span in finite),
        "early_by_120ms": sum(span < -EARLY_S for span in finite),
        "late_by_120ms": sum(span > EARLY_S for span in finite),
        "median_absolute_error_ms": 1000 * float(np.median(np.abs(finite))) if finite else None,
    }


def choose_threshold(model, kind, center, scale, dev):
    options = [{"threshold": threshold, **scores(measure(model, kind, center, scale, dev, threshold)[1])}
               for threshold in THRESHOLDS]
    admissible = [option for option in options if option["early_by_120ms"] <= math.floor(MAX_DEV_EARLY * option["count"])]
    if not admissible:
        return None, options
    chosen = min(admissible, key=lambda option: (-option["within_80ms"], option["missed"],
                                                 option["early_by_120ms"], -option["threshold"]))
    return chosen["threshold"], options


def test_breakdown(rows, offsets):
    return {name: scores([value for row, value in zip(rows, offsets, strict=True)
                          if name == "all" or row["role"] == name])
            for name in ("all", "marked-inhale", "unmarked-gap")}


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("opening alignment requires exactly its leased device")
    total = torch.cuda.get_device_properties(0).total_memory
    if not 0 < args.memory_mib * 1024 ** 2 <= total:
        raise ValueError("the CUDA budget must fit the leased device")
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024 ** 2 / total)
    torch.use_deterministic_algorithms(True)
    targets = read_pinned(args.targets, args.targets_sha256)
    args.out.mkdir(mode=0o700)
    batches = {}
    features(targets, args.codec, batches)
    rows = batches["test"][3]
    median_onset = float(np.median(batches["train"][2].cpu().numpy())) / 24000
    offset_prior = [median_onset - row["first_word_onset_sample_24k"] / 24000 for row in rows]
    report = {"train_fixed_time": {"test": test_breakdown(rows, offset_prior), "time_s": median_onset}}
    (args.out / "ready").touch()
    for kind in ("energy", "full-mels"):
        model, center, scale, fit_info = fit(kind, args, batches)
        threshold, development = choose_threshold(model, kind, center, scale, batches["dev"])
        offsets = (measure(model, kind, center, scale, batches["test"], threshold)[1]
                   if threshold is not None else [None] * len(rows))
        weights = args.out / f"{kind}.safetensors"
        save_file({**{name: value.detach().cpu() for name, value in model.state_dict().items()},
                   "mel_center": center.cpu(), "mel_scale": scale.cpu()}, weights)
        report[kind] = {"fit": fit_info, "threshold": threshold, "development": development,
                        "test": test_breakdown(rows, offsets), "weight_sha256": digest(weights),
                        "test_offsets_s": dict(zip((row["id"] for row in rows), offsets, strict=True))}
    write_json(args.out / "report.json", {
        "scope": "Human opening-word alignment on native E2 mel targets. No generated speech or timing change.",
        "targets_sha256": args.targets_sha256, "training_seed": args.seed, "epochs": args.epochs,
        "mel_frame_seconds": FRAME_S, "calibration_early_limit": MAX_DEV_EARLY, "gpu": args.gpu,
        "torch": str(torch.__version__), "deterministic_algorithms": True,
        "results": report,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("targets", "codec", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("targets-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261210)
    options = parser.parse_args()
    if options.epochs < 1:
        parser.error("epochs must be positive")
    run(options)
