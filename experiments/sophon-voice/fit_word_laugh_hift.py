"""Train held-out laughter control through the exact streaming HiFT waveform."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
import gc
from pathlib import Path
from random import Random
import wave

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from fit_word_laugh_spectrum import (
    DB_PER_LOG_AMPLITUDE, GROUPS, HOP, MAX_DB, MEL_BINS, feature_grid, interior, pairs_for,
)
from native_hift_replay import pcm16_bytes, preserve_phase_windows, render_with_excitation
from training_suite.training.sophon_voice.latent_targets import SAMPLE_RATE, _wav


class SpectralControl(nn.Module):
    def __init__(self):
        super().__init__()
        self.coefficients = nn.Parameter(torch.zeros(1 + 2 * GROUPS, GROUPS))
        centers = (np.arange(GROUPS) + .5) * (MEL_BINS / GROUPS) - .5
        mapping = np.stack([np.interp(np.arange(MEL_BINS), centers, row) for row in np.eye(GROUPS)])
        self.register_buffer("interpolation", torch.from_numpy(mapping).float())

    def forward(self, mel, features, activity, strength=1.):
        if not 0 <= strength <= 1:
            raise ValueError("Strength must be between zero and one")
        if strength == 0:
            return mel
        # A fixed per-frame reduction also keeps numerical rounding invariant
        # when the renderer asks for the same frame in different prefix sizes.
        bands = (features[:, None] * self.coefficients.T).sum(dim=-1)
        change = (bands[:, None] * self.interpolation.T).sum(dim=-1)
        change -= change.mean(1, keepdim=True)
        delta = change.tanh() * (MAX_DB / DB_PER_LOG_AMPLITUDE) * activity[:, None]
        return mel + strength * delta.T[None]


@dataclass
class Example:
    pair: dict
    mel: torch.Tensor
    features: torch.Tensor
    activity: torch.Tensor
    stock: torch.Tensor
    windows: list
    intervals: list
    target: torch.Tensor
    protected: torch.Tensor
    pcm_sha256: str


def waveform_bands(audio):
    from vllm_omni.model_executor.models.cosyvoice3.utils import mel_spectrogram

    mel = mel_spectrogram(
        audio[None], n_fft=1920, num_mels=MEL_BINS, sampling_rate=SAMPLE_RATE, hop_size=HOP,
        win_size=1920, fmin=0, fmax=None, center=False,
    )[0]
    bands = mel.T.reshape(-1, GROUPS, MEL_BINS // GROUPS).mean(dim=2)
    return bands - bands.mean(dim=1, keepdim=True)


def prepare(engine, hift, root, item, capture, floor):
    pair, measured, clocks, native = item
    mel = torch.from_numpy(native).cuda()[None]
    path = root / "capture" / f'{capture["id"]}.wav'
    if digest(path) != capture["waveform_sha256"]:
        raise ValueError("Archived waveform digest changed")
    with wave.open(str(path), "rb") as wav:
        expected = wav.readframes(wav.getnframes())
    batches, stock = preserve_phase_windows(engine, hift, mel, capture["vocoder_batches"], expected)
    with torch.no_grad():
        mirror = render_with_excitation(hift, mel, batches)
        if pcm16_bytes(mirror) != expected:
            raise ValueError("The differentiable decoder changed the stock waveform")
    start, stop = pair["scope"]
    intervals, targets = [], []
    key = ("native", "directed")
    indices = sorted(set(range(start, stop)).intersection(*clocks.values()))
    protected = np.ones(native.shape[-1], dtype=bool)
    for index in indices:
        masks = {role: interior(clocks[role][index], len(bands)) for role, bands in measured.items()}
        if any(not mask.any() for mask in masks.values()):
            continue
        profile = {
            role: measured[role][mask].mean(axis=0) for role, mask in masks.items()
        }
        target = profile[("native", "neutral")] + profile[("human", "directed")] - profile[("human", "neutral")]
        intervals.append((index, torch.from_numpy(masks[key]).cuda()))
        targets.append(target)
        protected &= ~masks[key]
    features, activity = feature_grid(native, floor)
    return Example(
        pair, mel, torch.from_numpy(features).float().cuda(), torch.from_numpy(activity).cuda(),
        stock.cuda(), batches, intervals,
        torch.from_numpy(np.asarray(targets, dtype=np.float32).reshape(-1, GROUPS)).cuda(),
        torch.from_numpy(protected).cuda(), capture["waveform_sha256"],
    )


def measured_words(example, bands):
    return torch.stack([bands[mask].mean(dim=0) for _, mask in example.intervals])


def loss_terms(audio, stock_bands, example):
    bands = waveform_bands(audio)
    spoken_laugh = F.smooth_l1_loss(measured_words(example, bands), example.target, beta=.25)
    guard = example.protected
    protected_bands = F.smooth_l1_loss(bands[guard], stock_bands[guard], beta=.1)
    sample_mask = guard.repeat_interleave(HOP)[1:]
    protected_attacks = F.smooth_l1_loss(
        audio.diff()[sample_mask] * 25, example.stock.diff()[sample_mask] * 25, beta=.1
    )
    return spoken_laugh, protected_bands + protected_attacks


def training_order(examples, seed, epoch):
    ordered = list(examples)
    Random(seed + epoch).shuffle(ordered)
    return ordered


def fit(model, hift, examples, policy):
    optimizer = torch.optim.Adam(model.parameters(), lr=policy["rate"])
    actors = Counter(item.pair["speaker"] for item in examples)
    total = policy["epochs"] * len(examples)
    with torch.no_grad():
        stock = {item.pair["id"]: waveform_bands(item.stock) for item in examples}
    losses = []
    for epoch in range(policy["epochs"]):
        for item in training_order(examples, policy["seed"], epoch):
            optimizer.zero_grad(set_to_none=True)
            changed = model(item.mel, item.features, item.activity)
            audio = render_with_excitation(hift, changed, item.windows, recompute=True)
            target, guard = loss_terms(audio, stock[item.pair["id"]], item)
            weight = len(examples) / (len(actors) * actors[item.pair["speaker"]])
            loss = weight * (target + policy["preservation_weight"] * guard)
            if not loss.isfinite():
                raise RuntimeError("Native waveform loss is nonfinite")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            if not losses and float(norm) == 0:
                raise RuntimeError("The first update produced no gradient through original HiFT")
            optimizer.step()
            losses.append(float(loss.detach()))
            print(
                f"update {len(losses)}/{total} loss={losses[-1]:.6f} gradient={float(norm):.6f}",
                flush=True,
            )
    return losses


@torch.no_grad()
def held_replay(model, hift, examples, root, weights_pin, policy):
    out = root / "held"
    audio_dir = out / "audio"
    audio_dir.mkdir(parents=True, mode=0o700)
    results, words = [], []
    for item in examples:
        stock_bands = waveform_bands(item.stock)
        base = measured_words(item, stock_bands)
        maximum_prefix_difference = 0.
        full_mel = model(item.mel, item.features, item.activity)
        for batch in item.windows:
            prefix = max(window.stop for window in batch)
            partial = model(item.mel[..., :prefix], item.features[:prefix], item.activity[:prefix])
            maximum_prefix_difference = max(
                maximum_prefix_difference, float((partial - full_mel[..., :prefix]).abs().max())
            )
        if maximum_prefix_difference > 1e-6:
            raise ValueError("Spectral control consumed an unavailable future frame")
        packet_boundaries = boundaries(item.windows)
        word_results = [{"id": item.pair["id"], "index": index, "speaker": item.pair["speaker"],
                         "stock_mae_db": float(error) * DB_PER_LOG_AMPLITUDE}
                        for (index, _), error in zip(item.intervals, (base - item.target).abs().mean(dim=1), strict=True)]
        for label, strength in (("zero", 0.), ("half", .5), ("full", 1.)):
            mel = model(item.mel, item.features, item.activity, strength)
            pcm = pcm16_bytes(render_with_excitation(hift, mel, item.windows))
            path = audio_dir / f'{item.pair["id"]}-{label}.wav'
            _wav(path, pcm)
            checksum = digest(path)
            if len(pcm) != item.stock.numel() * 2 or (label == "zero" and checksum != item.pcm_sha256):
                raise ValueError("Held replay changed native output time or the zero-strength waveform")
            signal = torch.from_numpy(np.frombuffer(pcm, dtype="<i2").astype(np.float32)).cuda() / 32768
            measured = measured_words(item, waveform_bands(signal))
            for row, err in zip(word_results, (measured - item.target).abs().mean(dim=1), strict=True):
                row[f"{label}_mae_db"] = float(err) * DB_PER_LOG_AMPLITUDE
            results.append({
                "id": path.stem, "script": item.pair["id"], "arm": label, "text": item.pair["text"],
                "file": str(path.relative_to(out)), "waveform_sha256": checksum, "samples": len(pcm) // 2,
                "maximum_prefix_difference": maximum_prefix_difference,
                "boundary_samples": packet_boundaries,
            })
            print(f"held {len(results)}/{3 * len(examples)} {path.stem} verified", flush=True)
        words.extend(word_results)
    write_json(out / "summary.json", {
        "scope": "Pinned native HiFT decode on recorded windows and fixed native pitch and excitation",
        "weights_sha256": weights_pin, "pins_sha256": policy["pins_sha256"], "rows": results,
    })
    return words


def boundaries(windows):
    counts = []
    for batch in windows:
        emitted = [part for window in batch for part in window.slices]
        counts.extend(count for _, _, count in sorted(emitted) if count)
    return np.cumsum(counts)[:-1].tolist()


def run(args):
    root = args.root
    policy = read_pinned(root / "fit-plan.json", args.plan_sha256)
    pins = read_pinned(root / "fit-pins.json", policy["pins_sha256"])
    if policy["bound_db"] != MAX_DB:
        raise ValueError("The pre-registered spectral bound changed")
    if bool(args.resume_weights) != bool(args.resume_weights_sha256):
        raise ValueError("Resuming requires a fitted checkpoint and its digest")
    previous = None
    if args.resume_weights:
        previous = read_pinned(args.resume_weights, args.resume_weights_sha256)
        if (
            previous["schema"] != "phosphor-laugh-hift-spectral-v1"
            or previous["plan_sha256"] != args.plan_sha256
            or previous["pins_sha256"] != policy["pins_sha256"]
            or previous["bound_db"] != MAX_DB
        ):
            raise ValueError("Cannot replay weights from a different fit")
    archive = read_pinned(root / "mels/summary.json", pins["mels"])
    identity = read_pinned(root / "capture/source.json", archive["capture_source_sha256"])
    captures = {row["id"]: row for row in archive["rows"]}
    items = [item for item in pairs_for(root, pins) if previous is None or item[0]["split"] == "dev"]
    if previous is None:
        levels = np.concatenate([mel.mean(axis=0) for pair, _, _, mel in items if pair["split"] == "train"])
        floor = float(np.quantile(levels, .1))
    else:
        floor = previous["native_log_amplitude_floor"]
    engine, core = load_audited_engine(args, identity)
    hift = core.hift
    del core
    gc.collect()
    torch.cuda.empty_cache()
    target = root / "fit"
    target.mkdir(mode=0o700)
    write_json(target / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    examples = []
    for index, item in enumerate(items, 1):
        example = prepare(engine, hift, root, item, captures[item[0]["native"]["directed"]], floor)
        examples.append(example)
        print(f"pcm {index}/{len(items)} {item[0]['id']} stock exact", flush=True)
    training = [example for example in examples if example.pair["split"] == "train" and example.intervals]
    held = [example for example in examples if example.pair["split"] == "dev"]
    if (previous is None and not training) or not held or any(not example.intervals for example in held):
        raise ValueError("Missing eligible training or held word intervals")
    model = SpectralControl().cuda()
    weights = target / "weights.json"
    losses = []
    if previous is None:
        losses = fit(model, hift, training, policy)
        write_json(weights, {
            "schema": "phosphor-laugh-hift-spectral-v1", "plan_sha256": args.plan_sha256,
            "pins_sha256": policy["pins_sha256"], "native_log_amplitude_floor": floor,
            "coefficients": model.coefficients.detach().cpu().tolist(), "bound_db": MAX_DB,
            "source_sha256": digest(Path(__file__)),
        })
        write_json(target / "optimizer.json", {
            "steps": len(losses), "loss": losses, "weights_sha256": digest(weights),
            "training_scripts": len(training), "training_words": sum(len(item.intervals) for item in training),
        })
    else:
        coefficient = torch.as_tensor(previous["coefficients"], device="cuda")
        if coefficient.shape != model.coefficients.shape or not coefficient.isfinite().all():
            raise ValueError("Invalid resumed coefficients")
        with torch.no_grad():
            model.coefficients.copy_(coefficient)
        weights.write_bytes(args.resume_weights.read_bytes())
    print("held validation started", flush=True)
    pin = digest(weights)
    dev = held_replay(model, hift, held, root, pin, policy)
    write_json(target / "comparison.json", {
        "scope": "Word contrast fit on original HiFT waveform. Validation before speaker playback.",
        "weights_sha256": pin, "plan_sha256": args.plan_sha256,
        "optimizer_steps_this_run": len(losses), "resumed": previous is not None,
        "validation_source_sha256": digest(Path(__file__)),
        "peak_mib": torch.cuda.max_memory_reserved() / 1024**2, "dev": dev,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "audit", "model", "upstream"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("plan-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", required=True, type=int)
    parser.add_argument("--resume-weights", type=Path)
    parser.add_argument("--resume-weights-sha256")
    run(parser.parse_args())
