"""Fit a conservative harmonic-source gate on frozen native HiFT features."""

import argparse
import importlib
import json
import os
from pathlib import Path
import sys

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F
from torchaudio.functional import resample

from hift_reference_oracle import HOP, SAMPLE_RATE, sha256, verify
from training_suite.training.sophon_voice.audit import _verified_sources


def setup(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("HiFT fitting requires exactly the broker-scoped CUDA device")
    limit = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < limit <= 1:
        raise ValueError("HiFT memory cap must fit the leased CUDA device")
    torch.cuda.set_per_process_memory_fraction(limit)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    verify(args.audit, args.audit_sha256)
    audit = json.loads(args.audit.read_bytes())
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("HiFT source changed since the native audit")
    weight = args.model / "e2/hift.safetensors"
    verify(weight, audit["assets"]["e2/hift.safetensors"]["sha256"])
    sys.path.insert(0, str(args.upstream))
    from sophon_expressive.e2_model import build_hift

    feature_module = importlib.import_module("vllm_omni.model_executor.models.cosyvoice3.utils")
    verify(Path(feature_module.__file__), args.mel_source_sha256)
    vocoder = build_hift()
    vocoder.load_state_dict(load_file(weight, device="cpu"), strict=True)
    vocoder = vocoder.cuda().eval().requires_grad_(False)
    vocoder.f0_predictor.to(torch.float64)
    return vocoder, feature_module.mel_spectrogram


def measure_mel(audio, mel_spectrogram):
    return mel_spectrogram(audio, n_fft=1920, num_mels=80, sampling_rate=SAMPLE_RATE,
                           hop_size=HOP, win_size=1920, fmin=0, fmax=None, center=False)


def f0_features(predictor, mel):
    hidden = predictor.condnet(mel.to(torch.float64)).transpose(1, 2)
    f0 = predictor.classifier(hidden).squeeze(-1).abs()
    return hidden.float(), f0.float()


def read_examples(directory, manifest, vocoder, mel_spectrogram):
    cache = directory / "frames.npz"
    verify(cache, manifest["frames_sha256"])
    batches = {name: [] for name in ("train", "calibration", "test")}
    with np.load(cache, allow_pickle=False) as arrays, torch.no_grad():
        for row in manifest["rows"]:
            if row["speaker"] not in manifest["speaker_splits"][row["split"]]:
                raise ValueError("a speaker changed splits")
            key = row["key"]
            pcm = torch.as_tensor(arrays[f"{key}-pcm"], device="cuda", dtype=torch.float32)[None] / 32768
            mel = measure_mel(resample(pcm, manifest["sample_rate_hz"], SAMPLE_RATE), mel_spectrogram)
            labels = torch.as_tensor(arrays[f"{key}-labels"], device="cuda")
            features, f0 = f0_features(vocoder.f0_predictor, mel)
            if abs(labels.numel() - mel.shape[-1]) > 1:
                raise ValueError("reference and native mel frame clocks diverged")
            count = min(mel.shape[-1], labels.numel())
            labels = labels[:count]
            mask = labels >= 0
            batches[row["split"]].append((features[0, :count][mask], f0[0, :count][mask], labels[mask].float()))
    result = {name: tuple(torch.cat(values) for values in zip(*batch, strict=True)) for name, batch in batches.items()}
    if any(set(labels.unique().tolist()) != {0., 1.} for _, _, labels in result.values()):
        raise ValueError("each headset split needs voiced and breath frames")
    return result


def balanced_loss(logits, unvoiced):
    loss = F.binary_cross_entropy_with_logits(logits, unvoiced.float(), reduction="none")
    return (loss[unvoiced].mean() + loss[~unvoiced].mean()) / 2


def fit_head(train, calibration, epochs, rate):
    features, _, voiced = train
    dev, _, dev_voiced = calibration
    mean = features.mean(dim=0)
    scale = features.std(dim=0, unbiased=False).clamp(min=.01)
    train_scaled = (features - mean) / scale
    dev_scaled = (dev - mean) / scale
    head = torch.nn.Linear(features.shape[-1], 1, device=features.device)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    optim = torch.optim.AdamW(head.parameters(), lr=rate)
    best_loss = float("inf")
    best = None
    history = []
    for epoch in range(1, epochs + 1):
        optim.zero_grad()
        loss = balanced_loss(head(train_scaled).flatten(), voiced == 0)
        loss.backward()
        optim.step()
        with torch.no_grad():
            dev_loss = balanced_loss(head(dev_scaled).flatten(), dev_voiced == 0).item()
            history.append({"epoch": epoch, "train_balanced_bce": loss.item(), "calibration_balanced_bce": dev_loss})
            if dev_loss < best_loss:
                best_loss = dev_loss
                best = {"weight": head.weight.detach().clone(), "bias": head.bias.detach().clone(),
                        "mean": mean, "scale": scale}
    if best is None:
        raise RuntimeError("no finite acoustic classifier was fitted")
    return best, history


def unvoiced_scores(features, fitted):
    return F.linear((features - fitted["mean"]) / fitted["scale"], fitted["weight"], fitted["bias"]).squeeze(-1).sigmoid()


def evaluate(batch, fitted, threshold, voiced_threshold):
    features, f0, gold = batch
    original = f0 > voiced_threshold
    suppress = unvoiced_scores(features, fitted) >= threshold
    adjusted = original & ~suppress
    voiced, unvoiced = gold == 1, gold == 0
    return {"frames": len(gold), "voiced_frames": int(voiced.sum()), "breath_frames": int(unvoiced.sum()),
            "stock_voiced_detected": int((original & voiced).sum()),
            "fitted_voiced_detected": int((adjusted & voiced).sum()),
            "stock_harmonic_on_breath": int((original & unvoiced).sum()),
            "fitted_harmonic_on_breath": int((adjusted & unvoiced).sum())}


def run(args):
    vocoder, mel_spectrogram = setup(args)
    manifest_path = args.data / "manifest.json"
    verify(manifest_path, args.data_sha256)
    manifest = json.loads(manifest_path.read_text())
    if manifest["sample_rate_hz"] != 16000 or manifest["label_hop_samples"] != 320:
        raise ValueError("expected the 50 Hz human-reference mask")
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    batches = read_examples(args.data, manifest, vocoder, mel_spectrogram)
    fitted, history = fit_head(batches["train"], batches["calibration"], args.epochs, args.rate)
    gate = vocoder.m_source.l_sin_gen.voiced_threshold
    features, f0, labels = batches["calibration"]
    known_voice = (labels == 1) & (f0 > gate)
    if not known_voice.any():
        raise ValueError("calibration has no reference voiced frames the native model detected")
    scores = unvoiced_scores(features, fitted)
    ceiling = scores[known_voice].max()
    threshold = max(.7, float(torch.nextafter(ceiling, torch.tensor(float("inf"), device=ceiling.device))))
    stats = {name: evaluate(batch, fitted, threshold, gate) for name, batch in batches.items()}
    checkpoint = args.out / "breath-voicing.safetensors"
    save_file({name: value.detach().cpu().contiguous() for name, value in fitted.items()}, checkpoint)
    result = {"scope": "Offline HiFT calibration from human log-mels and conservative acoustic proxy labels",
              "head_sha256": sha256(checkpoint), "audit_sha256": args.audit_sha256,
              "data_sha256": args.data_sha256, "mel_source_sha256": args.mel_source_sha256,
              "seed": args.seed, "epochs": args.epochs, "rate": args.rate, "native_voiced_f0_threshold": gate,
              "unvoiced_confidence_threshold": threshold, "speaker_splits": manifest["speaker_splits"],
              "epoch_history": history, "evaluation": stats}
    (args.out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(stats, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "upstream", "model", "data", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("audit-sha256", "data-sha256", "mel-source-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--rate", type=float, default=.012)
    parser.add_argument("--seed", type=int, default=20261207)
    parser.add_argument("--memory-mib", type=int, required=True)
    args = parser.parse_args()
    if not 1 <= args.epochs <= 200 or not 0 < args.rate <= .1:
        parser.error("invalid calibration training budget")
    run(args)


if __name__ == "__main__":
    main()
