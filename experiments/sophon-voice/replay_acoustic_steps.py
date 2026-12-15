"""Compare native acoustic solver budgets on the same original Talker frames."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from native_delivery_pitch import load_engine
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents


def compare_packet_joins(engine, core, row, frames):
    joins = []
    final_mels = []
    emitted = 0

    def observe(hift, windows):
        nonlocal emitted
        audio = engine.EN._hift_batch(hift, windows)
        for waveform, (render, offset, final) in zip(audio, windows, strict=True):
            samples = waveform.shape[-1] - max(0, emitted - offset * 480)
            if samples > 0:
                if emitted:
                    joins.append(emitted)
                emitted += samples
            if final:
                final_mels.append(render.mel_cum)
        return audio

    original = replay_latents(core, engine, row["language"], frames, row["native_adapter_plans"],
                              row["native_decoder_batches"], vocode=observe)
    mel, = final_mels
    with torch.no_grad():
        render = engine.Render(core, row["language"])
        render.mel_cum = mel
        waveform, = engine.EN._hift_batch(core.hift, [(render, 0, True)])
        single = (np.clip(render.after_wav(waveform, 0), -1, 1) * 32767).astype("<i2").tobytes()
        f0 = core.hift.f0_predictor(mel.double(), finalize=True)[0].float().cpu().numpy()
    if len(original) != len(single) or len(original) != emitted * 2 or len(f0) * 480 != emitted:
        raise ValueError("Both original HiFT schedules must cover the exact same samples")
    return original, single, joins, f0


def main(args):
    audit = read_pinned(args.audit, args.audit_sha256)
    selected = read_pinned(args.panel, args.panel_sha256)
    capture = read_pinned(args.capture / "summary.json", args.capture_sha256)
    identity = read_pinned(args.capture / "source.json", args.identity_sha256)
    if (_verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]
            or identity["voice_sha256"] != audit["conditioning"]["sha256"]
            or identity["decoder_steps"] != 2 or capture["completed"] != capture["replay_exact"]):
        raise ValueError("The solver comparison needs exact origin replays with the same Talker and conditioning")
    verify_speech_assets(args.model, audit)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise ValueError("Use the reserved GPU for the acoustic solver comparison")
    torch.set_num_threads(2)
    fraction = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    if not 0. < fraction <= 1.:
        raise ValueError("The acoustic worker memory cap must fit its GPU")
    torch.cuda.set_per_process_memory_fraction(fraction)
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    os.environ.update(E2V2_OUT_GAIN="0.5", S220_EVTOK="1", S220_EVCAP_AT="20", S220_EVCAP_NEXT="20", S220_EVCAP_END="10")
    engine, core = load_engine(args.model, replay=True)
    rows = {row["id"]: row for row in capture["rows"]}
    if len(selected) != len(set(selected)) or not set(selected) <= rows.keys():
        raise ValueError("The registered solver subset must use distinct captured speech IDs")
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    results = []
    for case in selected:
        row = rows[case]
        latent = args.capture / f"{case}.safetensors"
        original = args.capture / f"{case}-replay.wav"
        if digest(latent) != row["latent_sha256"] or digest(original) != row["replay_sha256"]:
            raise ValueError(f"Origin acoustic evidence changed for {case}")
        frames = load_file(latent, device="cuda")["frames"]
        if args.inspect_vocoder:
            os.environ["S220_NT"] = "2"
            torch.manual_seed(20261215)
            scheduled, single, joins, f0 = compare_packet_joins(engine, core, row, frames)
            scheduled_path, single_path = (args.out / f"{case}-{arm}.wav" for arm in ("scheduled", "single"))
            f0_path = args.out / f"{case}-source-f0.npy"
            _wav(scheduled_path, scheduled)
            _wav(single_path, single)
            np.save(f0_path, f0, allow_pickle=False)
            if digest(scheduled_path) != row["replay_sha256"]:
                raise ValueError(f"Join instrumentation changed original PCM for {case}")
            results.append({"id": case, "joins_samples": joins, "samples": len(single) // 2,
                            "scheduled": {"file": scheduled_path.name, "sha256": row["replay_sha256"]},
                            "single": {"file": single_path.name, "sha256": digest(single_path)},
                            "source_f0": {"file": f0_path.name, "sha256": digest(f0_path)}})
            print(f"{len(results)}/{len(selected)} {case}, {len(joins)} joins", flush=True)
            continue
        for steps in (2, 4, 6):
            os.environ["S220_NT"] = str(steps)
            torch.manual_seed(20261215)
            torch.cuda.synchronize()
            started = monotonic()
            pcm = replay_latents(core, engine, row["language"], frames, row["native_adapter_plans"], row["native_decoder_batches"])
            torch.cuda.synchronize()
            duration = len(pcm) / 48000
            if len(pcm) // 2 != row["replay_samples"]:
                raise ValueError("The acoustic solve changed the original speech clock")
            path = args.out / f"{case}-steps-{steps}.wav"
            _wav(path, pcm)
            checksum = digest(path)
            results.append({"id": case, "steps": steps, "file": path.name, "sha256": checksum,
                            "origin_wav_sha256": row["replay_sha256"], "origin_latent_sha256": row["latent_sha256"],
                            "origin_pcm_exact": checksum == row["replay_sha256"], "duration_s": duration,
                            "replay_wall_ms": round(1000 * (monotonic() - started), 3), "text": row["tagged_text"]})
            print(f"{len(results)}/{len(selected) * 3} {case}, {steps} steps", flush=True)
    name, scope = (("vocoder-comparison.json", "Original scheduled and single-pass HiFT with identical final E2 mels.")
                   if args.inspect_vocoder else
                   ("solver-comparison.json", "Original E2 and HiFT replay on fixed frames, signal length and packet schedule."))
    write_json(args.out / name, {"scope": scope, "capture_sha256": args.capture_sha256,
                                 "identity_sha256": args.identity_sha256, "panel_sha256": args.panel_sha256,
                                 "voice_sha256": identity["voice_sha256"], "rows": results})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("audit", "capture", "panel", "model", "upstream", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("audit-sha256", "capture-sha256", "identity-sha256", "panel-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--inspect-vocoder", action="store_true")
    main(parser.parse_args())
