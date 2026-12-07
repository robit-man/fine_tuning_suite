"""Fit and render a bounded E2 breath-envelope correction from human references."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from hift_reference_oracle import HOP, SAMPLE_RATE, sha256, verify
from training_suite.training.sophon_voice.latent_targets import _wav


def cutoff(first_word):
    return int(max(0., (first_word or 0.) - .12) * SAMPLE_RATE / HOP)


def native_profile(mel, first_word):
    mel = mel.float()
    n = cutoff(first_word)
    # Use stronger frames just after the first word as a local acoustic level reference.
    speech_start = int((first_word + .12) * SAMPLE_RATE / HOP)
    speech = mel[:, speech_start:speech_start + 23]
    if n < 6 or speech.shape[-1] < 6:
        raise ValueError("the pre-word and adjacent speech windows must contain mel evidence")
    power = torch.logsumexp(2 * speech, dim=0)
    loud = power >= power.median()
    context = speech[:, loud].median(dim=-1).values
    breath = mel[:, :n]
    power = torch.logsumexp(2 * breath, dim=0)
    return (breath[:, power >= power.median()] - context[:, None]).median(dim=-1).values


def human_profiles(directory, manifest):
    path = directory / "human-mels.safetensors"
    verify(path, manifest["human_mel_sha256"])
    tensors = load_file(path)
    profiles = {split: [] for split in ("train", "calibration", "test")}
    for row in manifest["human"]:
        key = row["key"]
        mel, tags = tensors[f"{key}-mel"].float(), tensors[f"{key}-labels"]
        voiced, breath = mel[:, tags == 1], mel[:, tags == 0]
        if voiced.shape[-1] and breath.shape[-1]:
            profiles[row["split"]].append(breath.median(dim=-1).values - voiced.median(dim=-1).values)
    if any(not values for values in profiles.values()):
        raise ValueError("the human envelope comparison needs all three speaker splits")
    return {split: torch.stack(values) for split, values in profiles.items()}


def quantiles(features):
    return torch.quantile(features, torch.tensor([.25, .5, .75], device=features.device), dim=0)


def profile_error(source, target):
    return (source - target).abs().mean()


def correction(log_gain, knots):
    shape = F.interpolate(knots.tanh(), size=80, mode="linear", align_corners=True).flatten()
    return .45 * log_gain.tanh() + .4 * (shape - shape.mean()), .45 * log_gain.tanh()


def fit(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("this small envelope fit uses explicit CPU scope")
    verify(args.targets / "manifest.json", args.targets_sha256)
    target = json.loads((args.targets / "manifest.json").read_text())
    verify(args.rehearsal / "summary.json", target["rehearsal_sha256"])
    profiles = []
    for row in target["rehearsal"]:
        if row["first_lexical_s"] is not None:
            entry = row["e2_mel"]
            path = args.rehearsal / entry["file"]
            verify(path, entry["sha256"])
            profiles.append(native_profile(load_file(path)["mel"][0], row["first_lexical_s"]))
    if len(profiles) < 5:
        raise ValueError("at least five native rehearsal windows need matching lexical prefixes")
    native = quantiles(torch.stack(profiles))
    human = human_profiles(args.targets, target)
    train, select = (quantiles(human[name]) for name in ("train", "calibration"))
    gain = torch.zeros(1, requires_grad=True)
    knots = torch.zeros(1, 1, 8, requires_grad=True)
    optimiser = torch.optim.Adam((gain, knots), lr=.025)
    best = {"loss": float(profile_error(native, select)), "epoch": 0,
            "delta": torch.zeros(80), "gain": torch.zeros(1)}
    history = []
    for epoch in range(1, args.epochs + 1):
        optimiser.zero_grad()
        delta, _ = correction(gain, knots)
        loss = profile_error(native + delta, train) + .15 * delta.square().mean() + .08 * delta.diff().abs().mean()
        loss.backward()
        optimiser.step()
        with torch.no_grad():
            delta, scalar = correction(gain, knots)
            held_out = profile_error(native + delta, select).item()
            history.append({"epoch": epoch, "calibration_error": held_out})
            if held_out < best["loss"]:
                best = {"loss": held_out, "epoch": epoch, "delta": delta.clone(), "gain": scalar.clone()}
    args.out.mkdir(mode=0o700)
    path = args.out / "mel-envelope.safetensors"
    save_file({"delta": best["delta"], "gain": best["gain"]}, path)
    result = {"scope": "Unpaired speaker-relative breath envelope fit using only native rehearsal and human training speakers",
              "targets_sha256": args.targets_sha256, "mel_source_sha256": target["mel_source_sha256"],
              "fitted_sha256": sha256(path), "training_windows": len(profiles), "selected_epoch": best["epoch"],
              "human_examples": {group: len(rows) for group, rows in human.items()},
              "calibration_stock_error": float(profile_error(native, select)), "calibration_fit_error": best["loss"],
              "heldout_human": quantiles(human["test"]).tolist(), "history": history}
    (args.out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def apply_envelope(mel, first_word, delta):
    prefix = cutoff(first_word)
    if prefix == 0:
        return mel
    if prefix > mel.shape[-1]:
        raise ValueError("the acoustic correction extends beyond the mel clock")
    t = torch.arange(prefix, device=mel.device, dtype=mel.dtype)
    ramp = torch.minimum(t / 2, (prefix - t) / 4).clamp(0, 1)
    result = mel.clone()
    result[:, :, :prefix] += delta.reshape(1, -1, 1) * ramp
    return result


def render(args):
    from fit_breath_voicing import setup

    vocoder, _ = setup(args)
    verify(args.fit / "summary.json", args.fit_sha256)
    info = json.loads((args.fit / "summary.json").read_text())
    if info["mel_source_sha256"] != args.mel_source_sha256:
        raise ValueError("the fit and render require the same mel feature definition")
    check = args.fit / "mel-envelope.safetensors"
    verify(check, info["fitted_sha256"])
    offsets = load_file(check, device="cuda")
    verify(args.capture / "summary.json", args.capture_sha256)
    capture = json.loads((args.capture / "summary.json").read_text())
    verify(args.panel, capture["panel_sha256"])
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    measurements = []
    profiles = {arm: [] for arm in ("stock", "gain-only", "mel-envelope")}
    for i, row in enumerate(capture["rows"]):
        entry = row["e2_mel"]
        path = args.capture / entry["file"]
        verify(path, entry["sha256"])
        mel = load_file(path, device="cuda")["mel"]
        variants = {"stock": mel, "gain-only": apply_envelope(mel, row["first_lexical_s"], offsets["gain"]),
                    "mel-envelope": apply_envelope(mel, row["first_lexical_s"], offsets["delta"])}
        result = {}
        for arm, prepared in variants.items():
            torch.manual_seed(args.seed + i)
            audio, _ = vocoder.inference(prepared, finalize=True)
            if audio.shape != (1, prepared.shape[-1] * HOP) or not torch.isfinite(audio).all():
                raise ValueError("the acoustic correction changed waveform geometry or validity")
            # Preserve the original Talker post-vocoder output gain and soft limiting.
            values = audio[0].float().cpu().numpy() * .5
            peak = np.abs(values) > .6
            values[peak] = np.sign(values[peak]) * (.6 + .4 * np.tanh((np.abs(values[peak]) - .6) / .4))
            wav = args.out / f"{row['id']}-{arm}.wav"
            _wav(wav, (np.clip(values, -1, 1) * 32767).astype("<i2").tobytes())
            result[arm] = {"wav_sha256": sha256(wav), "samples": len(values)}
            if row["first_lexical_s"] is not None:
                profiles[arm].append(native_profile(prepared[0], row["first_lexical_s"]).cpu())
        if row["first_lexical_s"] is None and len({value["wav_sha256"] for value in result.values()}) != 1:
            raise ValueError("unadjusted controls must replay identically")
        measurements.append({"id": row["id"], "first_lexical_s": row["first_lexical_s"], "arms": result})
        print(row["id"], flush=True)
    target = torch.tensor(info["heldout_human"])
    errors = {arm: float(profile_error(quantiles(torch.stack(values)), target)) for arm, values in profiles.items()}
    summary = {"scope": "Offline E2 mel-envelope comparison with HiFT fixed and a pre-word-only correction",
               "fit_sha256": args.fit_sha256, "panel_sha256": capture["panel_sha256"],
               "capture_sha256": args.capture_sha256, "heldout_speaker_profile_errors": errors, "rows": measurements}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="command")
    pilot = sub.add_parser("fit")
    for name in ("targets", "rehearsal", "out"):
        pilot.add_argument(f"--{name}", required=True, type=Path)
    pilot.add_argument("--targets-sha256", required=True)
    pilot.add_argument("--epochs", default=80, type=int)
    replay = sub.add_parser("render")
    for name in ("audit", "upstream", "model", "fit", "capture", "panel", "out"):
        replay.add_argument(f"--{name}", required=True, type=Path)
    for name in ("audit-sha256", "fit-sha256", "capture-sha256", "mel-source-sha256", "gpu"):
        replay.add_argument(f"--{name}", required=True)
    replay.add_argument("--memory-mib", type=int, required=True)
    replay.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    if args.command == "fit" and not 1 <= args.epochs <= 300:
        parser.error("the bounded envelope fit requires 1 to 300 epochs")
    (fit if args.command == "fit" else render)(args)
