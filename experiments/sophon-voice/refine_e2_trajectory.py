"""Refine a trained E2 trajectory through frozen HiFT and render the development arms."""

import itertools
import os
import sys
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from audit_opening_breath import digest, read_pinned, write_json
from e2_attack_prior import attack_contrast, isolated_attack_loss
from fit_e2_trajectory import (
    SEED,
    HistoryTrajectory,
    Trajectory,
    fit,
    pairs,
    read_mels,
    streamed,
)
from native_delivery_pitch import load_engine
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from training_suite.training.sophon_voice.audit import (
    _verified_sources,
    verify_speech_assets,
)
from training_suite.training.sophon_voice.latent_targets import _wav


def band_envelopes(audio):
    """Two spectral resolutions. Preserve quiet fricatives, stops and voiced transitions."""
    features = []
    for size, stride in ((192, 48), (768, 192)):
        window = torch.hann_window(size, device=audio.device)
        spectrum = torch.stft(audio, size, stride, window=window, center=False, return_complex=True)
        power = (spectrum.abs() / window.sum()).square()
        edges = [0, 500, 1500, 3000, 5000, 8000, 12000]
        bands = [
            power[:, lo * size // 24000 : hi * size // 24000].sum(dim=1) for lo, hi in itertools.pairwise(edges)
        ]
        features.append(0.5 * (torch.stack(bands, 1) + 1.0e-9).log())
    return features


def through_hift(engine, hift, mel):
    # Recompute original pitch and phase without differentiating the harmonic
    # source. Backpropagation follows the complete frozen mel-to-wave decoder.
    with torch.no_grad():
        source = engine.EN._HA.patch(hift)
        source._abs = [(None, None, True, 0)]
        try:
            pitch = hift.f0_predictor(mel.double(), finalize=True).to(mel)
            excitation, _, _ = hift.m_source(hift.f0_upsamp(pitch[:, None]).transpose(1, 2))
        finally:
            source._abs = None
    return 0.5 * hift.decode(mel, excitation.transpose(1, 2), finalize=True)


def waveform_objective(engine, hift, training, offsets, prior=None):
    targets = {}
    attacks = {}
    with torch.no_grad():
        for key, _, _, gold in training:
            if key not in targets:
                reference = through_hift(engine, hift, gold)
                targets[key] = band_envelopes(reference)
                if prior:
                    attacks[key] = attack_contrast(reference)

    def loss(mel, key, width):
        reference = targets[key]
        audio = through_hift(engine, hift, mel)
        prediction = band_envelopes(audio)
        shift = offsets[key][str(width)] if offsets else 0.0
        loss = sum(
            0.25 * F.smooth_l1_loss(a, b + shift) + 0.20 * F.smooth_l1_loss(a.diff(), b.diff())
            for a, b in zip(prediction, reference, strict=True)
        )
        if offsets:
            level = 0.5 * audio.square().mean().clamp_min(1.0e-10).log()
            loss = loss + 0.5 * F.smooth_l1_loss(level, levels[key, width], beta=0.15)
        if prior:
            loss = loss + 0.25 * isolated_attack_loss(attack_contrast(audio), attacks[key], prior["limit"])
        return loss

    levels = {}
    if offsets:
        with torch.no_grad():
            for key, width, base, _ in training:
                audio = through_hift(engine, hift, base)
                levels[key, width] = 0.5 * audio.square().mean().clamp_min(1.0e-10).log()
    return loss


@torch.no_grad()
def render(engine, core, mel, path):
    torch.manual_seed(SEED)
    playback = engine.Render(core, "en")
    playback.mel_cum = mel
    (wave,) = engine.EN._hift_batch(core.hift, [(playback, 0, True)])
    verify = through_hift(engine, core.hift, mel)
    torch.testing.assert_close(verify, 0.5 * wave, rtol=1e-5, atol=1e-6)
    pcm = (np.clip(playback.after_wav(wave, 0), -1, 1) * 32767).astype("<i2").tobytes()
    if len(pcm) != mel.shape[-1] * 480 * 2:
        raise ValueError("Changed the output clock")
    _wav(path, pcm)
    return {"file": path.name, "sha256": digest(path)}


def run(args):
    record = read_pinned(args.fit, args.fit_sha256)
    prior = None
    if args.attack_prior:
        prior = read_pinned(args.attack_prior, args.attack_prior_sha256)
        if (
            not record.get("history")
            or prior["panel_sha256"] != record["panel_sha256"]
            or not np.isfinite(prior["limit"])
            or prior["limit"] <= 0
            or len(prior["by_voice"]) < 2
        ):
            raise ValueError("Expected a multi-voice prior for this history fit")
    panel = read_pinned(args.panel, record["panel_sha256"])
    stock = read_pinned(args.stock, record["stock_sha256"])
    teacher = read_pinned(args.teacher, record["teacher_sha256"])
    if any(r["source_sha256"] != record["panel_sha256"] for r in (stock, teacher)):
        raise ValueError("Changed conditioning panel")
    spectral = args.fit.parent / "spectral.safetensors"
    if digest(spectral) != record["weights_sha256"]:
        raise ValueError("Changed spectral initializer")
    folds = pairs(panel, read_mels(args.stock.parent, stock), read_mels(args.teacher.parent, teacher))
    audit = read_pinned(args.audit, args.audit_sha256)
    if (
        os.environ["CUDA_VISIBLE_DEVICES"] != args.gpu
        or not args.gpu.startswith("GPU-")
        or torch.cuda.device_count() != 1
        or "," in args.gpu
    ):
        raise RuntimeError("Require the exact brokered GPU")
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("Changed upstream engine")
    verify_speech_assets(args.model, audit)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(
        args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    )
    os.environ.update(
        E2V2_OUT_GAIN="0.5", S220_EVTOK="1", S220_EVCAP_AT="20", S220_EVCAP_NEXT="20", S220_EVCAP_END="10"
    )
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine, core = load_engine(args.model, replay=False)
    model = (HistoryTrajectory() if record.get("history") else Trajectory()).cuda()
    model.load_state_dict(load_file(spectral, device="cuda"))
    model.eval()
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    training = [(k, w, base.cuda(), gold.cuda()) for k, w, base, gold in folds["train"]]
    offsets = record.get("log_level_offsets", {})
    if bool(record.get("history")) != bool(offsets):
        raise ValueError("Mismatched level target contract")
    objective = waveform_objective(engine, core.hift, training, offsets, prior)
    if offsets:
        training = [(k, w, base, gold + offsets[k][str(w)]) for k, w, base, gold in training]
    refined = fit(deepcopy(model), training, 4, 0.0003, objective)
    path = args.out / "waveform.safetensors"
    save_file({k: v.cpu() for k, v in refined.state_dict().items()}, path)
    write_json(
        args.out / "fit.json",
        {
            "initializer_sha256": args.fit_sha256,
            "weights_sha256": digest(path),
            "epochs": 4,
            "rate": 0.0003,
            "seed": SEED,
            "audit_sha256": args.audit_sha256,
            "train_pairs": len(training),
            "attack_prior_sha256": args.attack_prior_sha256,
            "attack_prior_weight": 0.25 if prior else 0.0,
        },
    )
    archives = {(row["id"], row["width"]): row for row in stock["rows"]}
    targets = {row["id"]: row for row in teacher["rows"]}
    rows = []
    with torch.no_grad():
        for key, width, base, gold in folds["development"]:
            base = base.cuda()

            def online(candidate, base=base, width=width):
                if not torch.equal(candidate(base, width, 0.0), base):
                    raise RuntimeError("Zero strength changed native speech")
                return streamed(candidate, base, width)

            matrix = {"stock": base, "spectral": online(model), "waveform": online(refined), "whole": gold.cuda()}
            arms = {
                name: render(engine, core, mel, args.out / f"{key}-{width}-{name}.wav")
                for name, mel in matrix.items()
            }
            original = archives[key, width]
            if arms["stock"]["sha256"] != original["sha256"] or arms["whole"]["sha256"] != targets[key]["sha256"]:
                raise ValueError("Archived control or whole E2 mismatch")
            rows.append(
                {
                    "id": key,
                    "width": width,
                    "text": targets[key]["text"],
                    "samples": original["samples"],
                    "stock_sha256": original["sha256"],
                    "arms": arms,
                }
            )
            print(f"dev {len(rows)}/{len(folds['development'])} {key} {width}", flush=True)
    write_json(
        args.out / "renders.json",
        {
            "arms": list(rows[0]["arms"]),
            "rows": rows,
            "fit_sha256": digest(args.out / "fit.json"),
            "initializer_sha256": args.fit_sha256,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("panel", "stock", "teacher", "model", "upstream", "fit", "out", "audit"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("audit-sha256", "fit-sha256", "gpu"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--memory-mib", required=True, type=int)
    cli.add_argument("--attack-prior", type=Path)
    cli.add_argument("--attack-prior-sha256")
    args = cli.parse_args()
    if bool(args.attack_prior) != bool(args.attack_prior_sha256):
        cli.error("Provide the calibrated attack prior and its digest together")
    run(args)
