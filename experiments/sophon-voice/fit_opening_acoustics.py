"""Fit an opening mel correction through the frozen native streaming vocoder."""

import os
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import soundfile
import torch
from audit_opening_breath import digest, read_pinned, write_json
from fit_opening_codes import admitted, reserve_device
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from training_suite.training.sophon_voice.audit import (
    _verified_sources,
    verify_speech_assets,
)

WINDOW = 960
GUARD = 1440


class OpeningAcoustics(nn.Module):
    """Consume the already available first block. All later mels pass through unchanged."""

    def __init__(self):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(80, 32), nn.SiLU(), nn.Linear(32, 160))
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    def forward(self, mel, strength=1.0):
        if mel.ndim != 3 or mel.shape[1] != 80 or not 0 <= strength <= 1:
            raise ValueError("Invalid opening geometry or strength")
        if not strength or mel.shape[-1] < 8:
            return mel
        x = mel[:, :, :8].reshape(len(mel), 10, 8, 8).mean(dim=2)
        features = (x.flatten(1) + 6.0) / 4.0
        offset = self.project(features).reshape(len(mel), 80, 2)
        prefix = mel[:, :, :2] + strength * 7 * offset.tanh()
        return torch.cat((prefix, mel[:, :, 2:]), dim=2)


def db(signal):
    return 10 * signal.square().mean(dim=-1).clamp_min(1e-12).log10()


def acoustic_loss(audio, pitch, teacher, ref_pitch, ceiling, *, joint):
    # Per-utterance losses prevent a large reduction on one take from masking another.
    opening = ((db(audio[:, :WINDOW]) - ceiling).relu() / 12).square().mean()
    bins = audio[:, GUARD:].unfold(1, 240, 120)
    ref_bins = teacher[:, GUARD:].unfold(1, 240, 120)
    energy = F.smooth_l1_loss(db(bins) / 3, db(ref_bins) / 3)
    spectra = torch.fft.rfft(bins * torch.hann_window(240, device=bins.device)).abs()
    expected = torch.fft.rfft(ref_bins * torch.hann_window(240, device=bins.device)).abs()
    detail = F.smooth_l1_loss((spectra * 50).log1p(), (expected * 50).log1p())
    objective = opening + 2.0 * energy + 2.0 * detail
    if joint:
        voiced = (pitch[:, :2] / 120).square().mean()
        later = F.smooth_l1_loss(pitch[:, 3:] / 40, ref_pitch[:, 3:] / 40)
        objective = objective + 0.6 * voiced + 1.5 * later
    return objective


def streaming_audio(engine, hift, mel):
    """Use the nonfinal HiFT window. The pitch loss differentiates through the predictor."""
    pitch = hift.f0_predictor(mel.double(), finalize=False).to(mel)
    # HiFT's absolute phase tracker uses stateful operations. Follow its exact
    # forward path, with the spectral gradient passing through the mel decoder.
    with torch.no_grad():
        source = engine.EN._HA.patch(hift)
        source._abs = [(None, None, True, 0)] * len(mel)
        try:
            excitation, _, _ = hift.m_source(hift.f0_upsamp(pitch[:, None]).transpose(1, 2))
        finally:
            source._abs = None
    audio = (
        hift.decode(
            mel[:, :, : -hift.f0_predictor.condnet[0].causal_padding], excitation.transpose(1, 2), finalize=False
        )
        * 0.5
    )
    return audio, pitch


def engine_for(args, audit):
    from native_delivery_pitch import load_engine

    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("Changed native source")
    verify_speech_assets(args.model, audit)
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    os.environ.update(
        E2V2_OUT_GAIN="0.5", S220_EVTOK="1", S220_EVCAP_AT="20", S220_EVCAP_NEXT="20", S220_EVCAP_END="10"
    )
    engine, core = load_engine(args.model, replay=True)
    core.hift.f0_predictor.double()
    return engine, core


@torch.no_grad()
def capture(engine, core, groups, plan):
    folder = Path(plan["train"]["path"])
    native = {r["id"]: r for r in read_pinned(folder / "summary.json", plan["train"]["summary"])["rows"]}
    results = {}
    count = 0
    for name, group in groups.items():
        mels = []
        for key, frames in group.items():
            row = native[key]
            if row["native_decoder_batches"][0] != 1 or len(row["native_decoder_batches"]) < 2:
                raise ValueError("Expected one initial nonfinal native window")
            render = engine.Render(core, row["language"])
            mu = engine.ad_batch(core, [frames.cuda()[None]])[0]
            render.ad_apply(mu, row["native_adapter_plans"][0])
            block, final = render.take(True, row["latent_shape"][0])
            if final or block.shape[-1] != 16:
                raise ValueError("Unexpected initial block size")
            mel = engine.e2b_all(core.eb, [(render.v2, block)])[0]
            offset, done = render.after_mel(mel, False)
            audio = engine.EN._hift_batch(core.hift, [(render, offset, done)])[0]
            pcm = (np.clip(render.after_wav(audio, offset), -1, 1) * 32767).astype("<i2")
            path = folder / f"{key}.wav"
            ref, sr = soundfile.read(path, frames=len(pcm), dtype="int16")
            if sr != 24000 or digest(path) != row["waveform_sha256"] or not np.array_equal(pcm, ref):
                raise ValueError(f"Original HiFT startup mismatch for {key}")
            reconstructed, _ = streaming_audio(engine, core.hift, mel)
            if not torch.equal(reconstructed, audio.float() * 0.5):
                raise ValueError(f"Differentiable HiFT path does not reproduce the original for {key}")
            mels.append(mel.clone())
            count += 1
            print(f"capture {count} {key} exact", flush=True)
        results[name] = torch.cat(mels)
    return results


@torch.no_grad()
def evaluate(engine, hift, base, models):
    rows = {}
    for name, model in {"stock": None, **models}.items():
        signal = base if model is None else model(base)
        if not torch.equal(base[:, :, 2:], signal[:, :, 2:]):
            raise ValueError("Changed mels outside the learned window")
        audio, pitch = streaming_audio(engine, hift, signal)
        if not audio.isfinite().all() or not pitch.isfinite().all():
            raise ValueError("Nonfinite validation signal")
        if name == "stock":
            teacher, reference = audio, pitch
        after = (db(audio[:, GUARD:].unfold(1, 240, 120)) - db(teacher[:, GUARD:].unfold(1, 240, 120))).abs()
        rows[name] = {
            "level_dbfs": db(audio[:, :WINDOW]).tolist(),
            "pitch_hz": pitch[:, :2].tolist(),
            "voiced_first": int((pitch[:, 0] > 10).sum()),
            "median_dbfs": float(db(audio[:, :WINDOW]).quantile(0.5)),
            "later_energy_mae_db": float(after.mean()),
            "later_pitch_mae_hz": float((pitch[:, 3:] - reference[:, 3:]).abs().mean()),
        }
    return rows


def run(args):
    reserve_device(args.gpu, args.memory_mib)
    plan = read_pinned(args.plan, args.plan_sha256)
    audit = read_pinned(args.audit, plan["audit"])
    codes = read_pinned(args.codes, plan["targets"])
    groups = admitted(plan, codes, read_pinned(args.exclude, plan["exclude"]), audit)
    records = [row for row in codes["rows"] if row["eligible"]]
    ceiling = max(row["start_dbfs"] for row in records)
    if (
        not plan["kind"] == "opening_acoustics_v1"
        or ceiling != plan["quiet_ceiling_dbfs"]
        or plan["protect_ms"] * 24 != GUARD
        or plan["prefix_frames"] != 2
    ):
        raise ValueError("Changed target or acoustic guard")
    register = read_pinned(Path(plan["train"]["path"]).parent / "registered-word-targets.json", plan["cadence"])
    if any(
        row["anchors"][0]["native"]["start_s"] < GUARD / 24000
        for row in register["qualified"]
        if row["anchors"][0]["word_index"] == 0
    ):
        raise ValueError("A reference word starts inside the acoustic guard")
    torch.manual_seed(plan["seed"])
    engine, core = engine_for(args, audit)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    data = capture(engine, core, groups, plan)
    x = data["train"]
    hift = core.hift
    with torch.no_grad():
        audio, pitch = streaming_audio(engine, hift, x)
    torch.manual_seed(plan["seed"])
    models = {name: OpeningAcoustics().cuda() for name in ("level", "joint")}
    models["joint"].load_state_dict(models["level"].state_dict())
    optimizer = torch.optim.Adam(
        [p for model in models.values() for p in model.parameters()], lr=plan["learning_rate"]
    )
    for step in range(1, plan["steps"] + 1):
        indices = torch.randperm(len(x), device=x.device)[: plan["batch"]]
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for name, model in models.items():
            changed = model(x[indices])
            predicted, f0 = streaming_audio(engine, hift, changed)
            loss = acoustic_loss(predicted, f0, audio[indices], pitch[indices], ceiling, joint=name == "joint")
            loss = loss + 0.002 * (changed[:, :, :2] - x[indices, :, :2]).square().mean()
            if not loss.isfinite():
                raise ValueError("Invalid loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            losses.append(float(loss.detach()))
        optimizer.step()
        print(f"{step}/{plan['steps']} level={losses[0]:.6f} joint={losses[1]:.6f}", flush=True)
    weights = {}
    for name, model in models.items():
        path = args.out / (name + ".safetensors")
        save_file(model.eval().cpu().state_dict(), path)
        model.cuda()
        weights[name] = digest(path)
    print("validation started", flush=True)
    stats = {key: evaluate(engine, hift, mel, models) for key, mel in data.items()}
    write_json(
        args.out / "fit.json",
        {
            "scope": "Two opening mel corrections. Fixed native voice and original nonfinal HiFT schedule.",
            "plan_sha256": args.plan_sha256,
            "weights": weights,
            "quiet_rows": len(records),
            "provider_rows": len(codes["rows"]),
            "stats": stats,
            "training_code_sha256": digest(Path(__file__)),
            "reference_ids": {k: list(g) for k, g in groups.items()},
            "exact_start_windows": sum(map(len, groups.values())),
        },
    )
    print("validation complete", flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("plan", "audit", "codes", "exclude", "model", "upstream", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--gpu", required=True)
    cli.add_argument("--memory-mib", type=int, required=True)
    run(cli.parse_args())
