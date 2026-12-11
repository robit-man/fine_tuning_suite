"""Fit a bounded Branch B bootstrap on verified native Talker waveform/frame pairs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import fcntl
from hashlib import sha256 as digest
import json
import math
import os
from pathlib import Path
import re
import tempfile
from time import perf_counter
import wave

import torch
from safetensors import safe_open
from torch import Tensor, nn
from torch.nn import functional as F

from training_suite.training.sophon_voice.audit import sha256
from training_suite.training.sophon_voice.data import SAMPLE_RATE

_NATIVE_WIDTH = 5120
_HOP = 480
_FFT = 1024
_MELS = 80
_ROWS = 8
_ID = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)+", re.ASCII)
_SCHEMA = "robit.sophon-voice-analysis-bootstrap.v1"


def frame_boundary_samples(frame: Tensor) -> Tensor:
    """A native frame contributes four codes, each two hops, minus the 26th code."""
    codes = 4 * frame
    return (codes - torch.div(codes, 26, rounding_mode="floor")) * 2 * _HOP


def native_features(waveform: Tensor) -> Tensor:
    """Extract frame-local log-mel rows on the exact retained native code grid.

    Each frame contributes eight rows unless its fourth-per-frame code stream
    crosses the cadence drop. Removed rows are masked instead of shifted or
    filled with rows belonging to a later frame. This is an offline encoder.
    """
    if waveform.ndim != 1 or not waveform.is_floating_point() or not torch.isfinite(waveform).all():
        raise ValueError("features require finite mono waveform samples")
    count = round(waveform.numel() * 13 / (2 * SAMPLE_RATE))
    if count <= 0 or frame_boundary_samples(torch.tensor(count)).item() != waveform.numel():
        raise ValueError("waveform length does not match the native 24 kHz frame cadence")

    signal = waveform.float()
    margin = (_FFT - _HOP) // 2
    windows = F.pad(signal, (margin, margin)).unfold(0, _FFT, _HOP)
    hann = torch.hann_window(_FFT, device=signal.device)
    power = torch.fft.rfft(windows * hann).abs().square() / hann.square().sum()
    top_mel = 2595 * math.log10(1 + (SAMPLE_RATE / 2) / 700)
    mel_points = torch.linspace(0, top_mel, _MELS + 2, device=signal.device)
    hz = 700 * (torch.pow(10., mel_points / 2595) - 1)
    bins = torch.fft.rfftfreq(_FFT, 1 / SAMPLE_RATE, device=signal.device)[:, None]
    up = (bins - hz[:-2]) / (hz[1:-1] - hz[:-2])
    down = (hz[2:] - bins) / (hz[2:] - hz[1:-1])
    log_mel = (power @ torch.minimum(up, down).clamp_min(0)).clamp_min(1.e-6).log()

    codes = torch.arange(4 * count, device=signal.device)
    active = (codes % 26 != 25).repeat_interleave(2).reshape(count, _ROWS)
    mel = log_mel.new_zeros(count, _ROWS, _MELS)
    mel[active] = log_mel
    return torch.cat((mel.flatten(1), active.float()), dim=-1)


class AnalysisEncoder(nn.Module):
    """Small offline local-context predictor in the pinned Talker mu/sd basis."""

    def __init__(self, mean: Tensor, scale: Tensor, width: int = 128):
        super().__init__()
        self.register_buffer("mean", mean.clone().float())
        self.register_buffer("scale", scale.clone().float())
        self.input = nn.Sequential(nn.Linear(_ROWS * (_MELS + 1), width), nn.LayerNorm(width), nn.GELU())
        self.context = nn.Conv1d(width, width, kernel_size=3, padding=1)
        self.output = nn.Linear(width, mean.numel())

    def forward(self, features: Tensor, mask: Tensor) -> Tensor:
        hidden = self.input(features) * mask[..., None]
        hidden = hidden + F.gelu(self.context(hidden.transpose(1, 2)).transpose(1, 2))
        return self.output(hidden) * mask[..., None]

    def native_frames(self, features: Tensor, mask: Tensor) -> Tensor:
        return self(features, mask) * self.scale + self.mean


@dataclass(frozen=True)
class NativePair:
    id: str
    group: str
    features: Tensor
    target: Tensor
    audio_seconds: float
    frontend_seconds: float


def native_scale(weights: Path, audit: dict) -> tuple[Tensor, Tensor]:
    width = audit["representation"]["native_latent_width"]
    if width != _NATIVE_WIDTH or audit["representation"]["sample_rate_hz"] != SAMPLE_RATE:
        raise ValueError("analysis bootstrap requires the pinned native Talker frame and audio dimensions")
    if sha256(weights) != audit["assets"]["talker220/model.safetensors"]["sha256"]:
        raise ValueError("Talker normalization source differs from its audit")
    with safe_open(str(weights), framework="pt", device="cpu") as source:
        mean, scale = source.get_tensor("mu").float(), source.get_tensor("sd").float()
    if any(t.shape != (width,) or not torch.isfinite(t).all() for t in (mean, scale)) or not (scale > 0).all():
        raise ValueError("invalid native Talker normalization tensors")
    return mean, scale


def read_native_pairs(
    capture: Path, expected_summary: str, audit: dict, mean: Tensor, scale: Tensor, max_audio_hours: float,
) -> tuple[list[NativePair], list[str], dict]:
    path = capture / "summary.json"
    if sha256(path) != expected_summary:
        raise ValueError("terminal native capture summary digest changed")
    summary = json.loads(path.read_text(encoding="utf-8"))
    rows = summary["rows"]
    if not rows or not summary["planned"] == summary["completed"] == len(rows):
        raise ValueError("analysis bootstrap requires a complete terminal capture summary")
    if summary["replay_exact"] != sum(row["native_replay_exact"] is True for row in rows):
        raise ValueError("native replay count disagrees with its capture rows")
    source_path = capture / "source.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    if (source["sample_rate_hz"] != SAMPLE_RATE or source["decoder_steps"] != 2 or source["model"] != audit["model"]
            or source["upstream_commit"] != audit["source_revision"]
            or source["voice_sha256"] != audit["conditioning"]["sha256"]):
        raise ValueError("native capture source differs from the audited Talker and voice")

    admitted, rejected, seen = [], [], set()
    if not math.isfinite(max_audio_hours) or not 0 < max_audio_hours <= 1:
        raise ValueError("analysis bootstrap audio budget must be in (0, 1] hours")
    total_seconds = 0.
    for row in rows:
        name = row["id"]
        if not isinstance(name, str) or not _ID.fullmatch(name) or name in seen:
            raise ValueError("invalid or repeated native case ID")
        seen.add(name)
        if row["native_replay_exact"] is not True:
            rejected.append(name)
            continue
        latent, audio, replay = (capture / f"{name}{tail}" for tail in (".safetensors", ".wav", "-replay.wav"))
        if any(sha256(item) != row[key] for item, key in (
            (latent, "latent_sha256"), (audio, "waveform_sha256"), (replay, "replay_sha256"),
        )) or row["waveform_sha256"] != row["replay_sha256"]:
            raise ValueError(f"native replay artifact digest differs for {name}")
        with wave.open(str(audio), "rb") as stream:
            if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, SAMPLE_RATE):
                raise ValueError(f"native waveform format changed for {name}")
            samples = stream.getnframes()
            if not math.isclose(row["audio_seconds"], samples / SAMPLE_RATE, abs_tol=1.e-8):
                raise ValueError(f"native waveform duration differs for {name}")
            total_seconds += samples / SAMPLE_RATE
            if total_seconds > max_audio_hours * 3600:
                raise ValueError("admitted native audio exceeds the bootstrap budget")
            waveform = torch.frombuffer(bytearray(stream.readframes(samples)), dtype=torch.int16).float() / 32768.
        started = perf_counter()
        features = native_features(waveform)
        frontend_seconds = perf_counter() - started
        with safe_open(str(latent), framework="pt", device="cpu") as stream:
            frames = stream.get_tensor("frames").float()
        if (list(frames.shape) != row["latent_shape"] or frames.shape != (len(features), len(mean))
                or not torch.isfinite(frames).all()):
            raise ValueError(f"unusable native frame alignment for {name}")
        target = (frames - mean) / scale
        if not torch.isfinite(target).all():
            raise ValueError(f"nonfinite normalized native frames for {name}")
        group = "-".join(name.split("-")[:2])
        admitted.append(NativePair(name, group, features, target, samples / SAMPLE_RATE, frontend_seconds))
    return admitted, rejected, {
        "summary_sha256": expected_summary, "source_sha256": sha256(source_path),
        "model": source["model"], "upstream_commit": source["upstream_commit"], "voice_sha256": source["voice_sha256"],
    }


def group_split(pairs: list[NativePair], heldout_groups: int, seed: int) -> tuple[list[NativePair], list[NativePair]]:
    groups = sorted({row.group for row in pairs}, key=lambda group: digest(f"{seed}:{group}".encode()).hexdigest())
    if not 0 < heldout_groups < len(groups):
        raise ValueError("need at least one group in each native data split")
    held = set(groups[:heldout_groups])
    return [row for row in pairs if row.group not in held], [row for row in pairs if row.group in held]


def _batch(pairs: list[NativePair], device: torch.device) -> tuple[Tensor, Tensor, Tensor]:
    features = nn.utils.rnn.pad_sequence([row.features for row in pairs], batch_first=True).to(device)
    target = nn.utils.rnn.pad_sequence([row.target for row in pairs], batch_first=True).to(device)
    lengths = torch.tensor([len(row.features) for row in pairs], device=device)
    mask = torch.arange(features.shape[1], device=device)[None, :] < lengths[:, None]
    return features, target, mask


def _resize(frames: Tensor, count: int) -> Tensor:
    return F.interpolate(frames.T[None], size=count, mode="linear", align_corners=False)[0].T


@torch.no_grad()
def _evaluate(model, train: list[NativePair], heldout: list[NativePair], device: torch.device) -> dict:
    lengths = sorted(len(row.target) for row in train)
    template = torch.stack([_resize(row.target, lengths[len(lengths) // 2]) for row in train]).mean(dim=0)
    mean = torch.cat([row.target for row in train]).mean(dim=0)
    rows = []
    model.eval()
    for row in heldout:
        features, target, mask = _batch([row], device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = perf_counter()
        prediction = model(features, mask)
        if device.type == "cuda":
            torch.cuda.synchronize()
        forward_seconds = perf_counter() - start
        native_prediction = prediction[mask].cpu()
        rows.append({
            "id": row.id, "group": row.group, "frames": len(row.target), "audio_seconds": row.audio_seconds,
            "normalized_mse": (prediction - target).square().mean().item(),
            "train_mean_mse": (row.target - mean).square().mean().item(),
            "train_interpolation_mse": (row.target - _resize(template, len(row.target))).square().mean().item(),
            "prediction_std": native_prediction.std(unbiased=False).item(),
            "target_std": row.target.std(unbiased=False).item(),
            "frontend_seconds": row.frontend_seconds, "encoder_seconds": forward_seconds,
        })
    frames = sum(row["frames"] for row in rows)
    summary = {
        name: sum(row[name] * row["frames"] for row in rows) / frames
        for name in ("normalized_mse", "train_mean_mse", "train_interpolation_mse")
    }
    audio_seconds = sum(row["audio_seconds"] for row in rows)
    summary["precomputed_feature_encoder_xrt"] = sum(row["encoder_seconds"] for row in rows) / audio_seconds
    summary["frontend_xrt"] = sum(row["frontend_seconds"] for row in rows) / audio_seconds
    summary["rows"] = rows
    return summary


def _atomic(path: Path, write) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            write(stream)
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
            directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            temporary.unlink(missing_ok=True)


def _json(path: Path, payload: dict) -> None:
    _atomic(path, lambda stream: stream.write((json.dumps(payload, allow_nan=False, indent=2) + "\n").encode()))


def fit(
    capture: Path, summary_sha256: str, audit_path: Path, weights: Path, output: Path, *,
    device: torch.device, epochs: int = 12, heldout_groups: int = 4, seed: int = 42, width: int = 128,
    batch_size: int = 8, max_audio_hours: float = .25, max_wall_minutes: float = 20., resume: bool = False,
) -> dict:
    if not 1 <= epochs <= 40 or not 8 <= width <= 256 or not 1 <= batch_size <= 16:
        raise ValueError("analysis pilot exceeds the bounded epoch, width, or batch limits")
    if not math.isfinite(max_wall_minutes) or not 0 < max_wall_minutes <= 60:
        raise ValueError("analysis pilot requires a positive wall budget of at most 60 minutes")
    deadline = perf_counter() + max_wall_minutes * 60
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    mean, scale = native_scale(weights, audit)
    pairs, rejected, capture_identity = read_native_pairs(capture, summary_sha256, audit, mean, scale, max_audio_hours)
    train, heldout = group_split(pairs, heldout_groups, seed)
    contract = {
        "schema": _SCHEMA, **capture_identity, "audit_sha256": sha256(audit_path), "code_sha256": sha256(Path(__file__)),
        "train": [row.id for row in train], "heldout": [row.id for row in heldout],
        "replay_rejections": rejected, "seed": seed, "width": width, "device": str(device), "batch_size": batch_size,
        "train_audio_seconds": sum(row.audio_seconds for row in train),
        "heldout_audio_seconds": sum(row.audio_seconds for row in heldout),
        "torch": str(torch.__version__), "optimizer": "AdamW", "learning_rate": .001,
    }

    output.mkdir(mode=0o700, exist_ok=resume)
    with (output / "bootstrap.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("analysis bootstrap output has an active writer") from error
        checkpoint = output / "checkpoint.pt"
        torch.manual_seed(seed)
        model = AnalysisEncoder(mean, scale, width).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=contract["learning_rate"], fused=False, foreach=False)
        if resume:
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if saved["contract"] != contract:
                raise ValueError("analysis bootstrap source, code, split, or device changed on resume")
            model.load_state_dict(saved["model"], strict=True)
            optimizer.load_state_dict(saved["optimizer"])
            prior, first_epoch = saved["history"], saved["epoch"]
        else:
            prior, first_epoch = [], 0
            _json(output / "source.json", contract)
        if first_epoch > epochs:
            raise ValueError("requested epochs precede the saved analysis bootstrap epoch")

        def save(epoch):
            snapshot = {"contract": contract, "epoch": epoch, "history": prior,
                        "model": model.state_dict(), "optimizer": optimizer.state_dict()}
            _atomic(checkpoint, lambda stream: torch.save(snapshot, stream))

        if not resume:
            save(0)
        _json(output / "ready.json", {"device": str(device), "epochs_completed": first_epoch, "admitted_cases": len(pairs)})
        try:
            for epoch in range(first_epoch, epochs):
                model.train()
                order = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed + epoch)).tolist()
                total, frames = 0., 0
                for offset in range(0, len(order), batch_size):
                    if perf_counter() >= deadline:
                        raise TimeoutError("analysis bootstrap wall budget reached")
                    features, targets, mask = _batch([train[i] for i in order[offset:offset + batch_size]], device)
                    optimizer.zero_grad(set_to_none=True)
                    loss = F.mse_loss(model(features, mask)[mask], targets[mask])
                    if not torch.isfinite(loss):
                        raise ValueError("analysis bootstrap produced a nonfinite training loss")
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                    optimizer.step()
                    count = mask.sum().item()
                    total += loss.item() * count
                    frames += count
                metrics = _evaluate(model, train, heldout, device)
                prior.append({"epoch": epoch + 1, "train_normalized_mse": total / frames, **metrics})
                save(epoch + 1)
        except (KeyboardInterrupt, TimeoutError):
            _json(output / "interrupted.json", {"epochs_completed": len(prior), "checkpoint_sha256": sha256(checkpoint)})
            raise

        report = {
            **contract, "status": "native_generated_bootstrap",
            "scope": "Synthetic frozen native pairs with group holdout. Human target oracle and waveform quality unverified.",
            "epochs_completed": len(prior), "checkpoint_sha256": sha256(checkpoint),
            "wall_seconds": max_wall_minutes * 60 - (deadline - perf_counter()),
            "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2 if device.type == "cuda" else None,
            "metrics": prior[-1], "history": prior,
        }
        _json(output / "summary.json", report)
        return report


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--summary-sha256", required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--talker-weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--gpu-uuid")
    parser.add_argument("--memory-mib", type=int)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--heldout-groups", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-audio-hours", type=float, default=.25)
    parser.add_argument("--max-wall-minutes", type=float, default=20.)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.device == "cuda":
            if not args.gpu_uuid or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu_uuid:
                raise ValueError("CUDA analysis bootstrap requires the exact leased GPU scope")
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            if torch.cuda.device_count() != 1 or not args.memory_mib:
                raise ValueError("analysis bootstrap needs one visible CUDA GPU and a VRAM limit")
            fraction = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
            if not 0 < fraction <= 1:
                raise ValueError("analysis CUDA limit must fit its leased GPU")
            torch.cuda.set_per_process_memory_fraction(fraction)
        torch.use_deterministic_algorithms(True)
        torch.set_num_threads(2)
        report = fit(
            args.capture, args.summary_sha256, args.audit, args.talker_weights, args.output,
            device=torch.device(args.device), epochs=args.epochs, heldout_groups=args.heldout_groups, seed=args.seed,
            max_audio_hours=args.max_audio_hours, max_wall_minutes=args.max_wall_minutes, resume=args.resume,
        )
        print(json.dumps({key: value for key, value in report.items() if key not in {"metrics", "history"}}, indent=2))
    except (KeyError, OSError, RuntimeError, ValueError, KeyboardInterrupt) as error:
        parser.exit(1, f"Sophon voice analysis bootstrap: {error}\n")


if __name__ == "__main__":
    main()
