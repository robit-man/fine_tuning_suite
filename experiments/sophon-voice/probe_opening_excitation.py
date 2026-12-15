"""Attribute residual shared opening sound to the native oscillator and noise components."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, words, write_json
from audit_opening_frames import similarities
from fit_opening_acoustics import OpeningAcoustics, engine_for
from fit_opening_codes import reserve_device
from replay_opening_acoustics import corrected, preserving_batch
from safetensors.torch import load_file

from training_suite.sophon_speech import MARKUP


def separate(signal, noise, mode):
    if mode == "original":
        return signal
    if mode == "noise":
        return noise
    if mode == "harmonics":
        return signal - noise
    if mode == "neither":
        return torch.zeros_like(signal)
    raise ValueError("Unexpected excitation component")


def synthesize(engine, core, language, mel, mode):
    # A fresh renderer has the same absolute start, with no previous phase.
    r = engine.Render(core, language)
    windows = [(r, *r.after_mel(mel, False))]
    generator = engine.EN._HA.patch(core.hift)

    def intervene(_module, _args, result):
        signal, uv, noise = result
        return separate(signal, noise, mode), uv, noise

    with generator.register_forward_hook(intervene):
        wave = preserving_batch(engine.EN._hift_batch)(core.hift, windows)[0]
    return (np.clip(r.after_wav(wave, 0), -1, 1) * 32767).astype("<i2")


def summarize(matrix, ids, windows):
    x = matrix.astype(np.float64) / 32768
    result = []
    for start in windows:
        block = x[:, 24 * start : 24 * (start + 40)]
        if block.shape != (len(ids), 960):
            raise ValueError("Incomplete source window")
        levels = 10 * np.log10(np.maximum(1e-18, (block**2).mean(axis=1)))
        result.append(
            {"start_ms": start, "median_dbfs": float(np.median(levels)), **similarities(ids, block, pcm=True)}
        )
    return result


@torch.no_grad()
def run(args):
    reserve_device(args.gpu, args.memory_mib)
    root = args.plan.parent
    registration = read_pinned(root / "source-plan.json", args.source_plan_sha256)
    plan = read_pinned(args.plan, registration["plan"])
    audit = read_pinned(args.audit, plan["audit"])
    comparison = read_pinned(root / "replay/renders.json", registration["renders"])
    fit = read_pinned(root / "fit/fit.json", registration["fit"])
    weights = root / "fit/joint.safetensors"
    if (
        comparison["fit_sha256"] != registration["fit"]
        or fit["plan_sha256"] != registration["plan"]
        or comparison["excitation_plan_sha256"] != registration["preserve"]
        or comparison["voice_sha256"] != audit["conditioning"]["sha256"]
        or registration["arms"] != ["stock", "joint"]
        or registration["sources"] != ["original", "harmonics", "noise", "neither"]
        or digest(weights) != fit["weights"]["joint"]
    ):
        raise ValueError("Different original voice, source conditions or acoustic fit")
    folder = Path(plan["panel"]["path"])
    original = read_pinned(folder / "summary.json", plan["panel"]["summary"])
    selected = []
    seen = set()
    for row, take in zip(original["rows"], comparison["rows"], strict=True):
        if (
            row["id"] != take["id"]
            or row["waveform_sha256"] != take["stock_sha256"]
            or row["tagged_text"] != take["text"]
        ):
            raise ValueError("Changed panel")
        if MARKUP.search(take["text"]) or take["stock_sha256"] in seen:
            continue
        seen.add(take["stock_sha256"])
        selected.append((row, take))
    if len(selected) != registration["cases"]:
        raise ValueError("Missing paired recordings")
    model = OpeningAcoustics()
    model.load_state_dict(load_file(weights))
    model.eval().cuda()
    torch.manual_seed(plan["seed"])
    engine, core = engine_for(args, audit)
    adjusted = corrected(engine, model, 1.0, False)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    ids = []
    waves = {arm + "_" + mode: [] for arm in registration["arms"] for mode in registration["sources"]}
    done = 0
    for row, take in selected:
        key = row["id"]
        path = folder / (key + ".safetensors")
        if (
            Path(key).name != key
            or digest(path) != row["latent_sha256"]
            or row["native_adapter_plans"][0] != [0, 3, 0, 2]
            or row["native_decoder_batches"][0] != 1
            or len(row["native_decoder_batches"]) < 2
        ):
            raise ValueError("Incompatible opening schedule")
        frames = load_file(path, device="cuda")["frames"]
        r = engine.Render(core, row["language"])
        r.ad_apply(engine.ad_batch(core, [frames[None, :3].float()])[0], [0, 3, 0, 2])
        block, final = r.take(True, len(frames))
        if final or block.shape[-1] != 16:
            raise ValueError("Expected an initial nonfinal window")
        mel = engine.e2b_all(core.eb, [(r.v2, block)])[0]
        ids.append({"id": key, "first": words(take["text"])[0]})
        for arm, backend in (("stock", engine), ("joint", adjusted)):
            control = take["arms"][arm]
            source = pcm16(root / "replay" / control["file"], control["sha256"])
            for mode in registration["sources"]:
                pcm = synthesize(backend, core, row["language"], mel, mode)
                if mode == "original" and not np.array_equal(pcm, source[: len(pcm)] * 32768):
                    raise ValueError(f"Original first-window mismatch for {key} {arm}")
                waves[arm + "_" + mode].append(pcm)
                done += 1
                print(f"{done}/{len(selected) * len(waves)} {key} {arm} {mode}", flush=True)
    arrays = {name: np.stack(clips) for name, clips in waves.items()}
    metrics = {name: summarize(x, ids, registration["windows"]) for name, x in arrays.items()}
    if any(metrics[k + "_original"][0]["pairs"] != registration["pairs"] for k in registration["arms"]):
        raise ValueError("Control pair count changed")
    dest = args.out / "windows.npz"
    np.savez_compressed(dest, **arrays)
    write_json(
        args.out / "summary.json",
        {
            "cases": ids,
            "plan_sha256": args.source_plan_sha256,
            "code_sha256": digest(Path(__file__)),
            "first_windows_exact": len(ids) * 2,
            "pcm_sha256": digest(dest),
            "measurements": metrics,
            "scope": registration["scope"],
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("audit", "model", "upstream", "out", "plan"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--gpu", required=True)
    cli.add_argument("--source-plan-sha256", required=True)
    cli.add_argument("--memory-mib", required=True, type=int)
    run(cli.parse_args())
