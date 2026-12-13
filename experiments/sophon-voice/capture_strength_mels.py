"""Observe whole-utterance mels from the original Talker without changing PCM."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys
import wave

import numpy as np
from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from fit_talker_strength_readout import register_rows
from native_delivery_pitch import load_engine
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import SAMPLE_RATE, replay_latents


def observe_mel(native_batch, final_mel, *, vocoder_batches=None):
    def batch(hift, windows):
        if vocoder_batches is not None:
            vocoder_batches.append([
                {"prefix_frames": render.mel_cum.shape[-1], "start_frame": offset, "final": final}
                for render, offset, final in windows
            ])
        for render, _, final in windows:
            if final:
                if final_mel:
                    raise RuntimeError("The original replay finalized a waveform more than once")
                final_mel.append(render.mel_cum[0].detach().float().cpu().numpy().copy())
        return native_batch(hift, windows)

    return batch


def replay_observed_mel(engine, core, take, waveform, *, vocoder_batches=None):
    latent = waveform.with_suffix(".safetensors")
    if digest(waveform) != take["waveform_sha256"] or digest(latent) != take["latent_sha256"]:
        raise ValueError(f"Archived waveform or Talker frame digest changed for {waveform}")
    with wave.open(str(waveform), "rb") as archive:
        if (archive.getframerate(), archive.getnchannels(), archive.getsampwidth()) != (SAMPLE_RATE, 1, 2):
            raise ValueError(f"Unexpected archived PCM format for {waveform}")
        expected = archive.readframes(archive.getnframes())
    frames = load_file(latent, device="cuda")["frames"]
    if list(frames.shape) != take["latent_shape"]:
        raise ValueError(f"Unexpected native frame shape for {waveform}")
    final_mel = []
    pcm = replay_latents(core, engine, take["language"], frames, take["native_adapter_plans"],
                         take["native_decoder_batches"],
                         vocode=observe_mel(engine.EN._hift_batch, final_mel, vocoder_batches=vocoder_batches))
    if pcm != expected or len(pcm) != 2 * take["replay_samples"]:
        raise RuntimeError(f"Original mel observation changed the archived PCM for {waveform}")
    mel, = final_mel
    if mel.ndim != 2 or mel.shape[1] < 2 or not np.isfinite(mel).all():
        raise ValueError(f"Unexpected native mel geometry for {waveform}")
    return mel


def capture(args):
    calibration = read_pinned(args.calibration, args.calibration_sha256)
    direction = read_pinned(args.direction, args.direction_sha256)
    rows, settings, sources = register_rows(args, calibration, direction)
    audit_pin = calibration["sources"]["native_audit"]
    audit = read_pinned(Path(audit_pin["path"]), audit_pin["sha256"])
    if (audit["conditioning"]["sha256"] != args.voice_sha256
            or _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]):
        raise ValueError("Mel capture requires the original audited Talker and conditioning voice")
    verify_speech_assets(args.model, audit)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise ValueError("Mel capture requires the broker-scoped CUDA device")
    fraction = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < fraction <= 1:
        raise ValueError("Memory cap must fit the broker GPU")
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.manual_seed(calibration["seed"])
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine, core = load_engine(args.model, replay=True)

    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    cases = [(row, arm) for row in rows for arm in row["arms"]]
    if args.preflight:
        cases = [(rows[0], arm) for arm in ("stock", "shared-full-150", "lexical-150")]
    results = []
    for index, (row, arm) in enumerate(cases, 1):
        take = row["arms"][arm]
        waveform = take["waveform"]
        mel = replay_observed_mel(engine, core, take, waveform)
        path = args.out / f"{index:03d}.npy"
        np.save(path, mel, allow_pickle=False)
        results.append({"id": row["id"], "arm": arm, "waveform_sha256": take["waveform_sha256"],
                        "pcm_samples": take["replay_samples"], "mel_shape": list(mel.shape),
                        "mel": path.name, "mel_sha256": digest(path)})
        print(f"{index}/{len(cases)} {row['id']} {arm} {mel.shape} {take['replay_samples']} samples exact", flush=True)
    write_json(args.out / "summary.json", {
        "scope": "Final mel sequence sent to the original HiFT on byte-exact scheduled replay",
        "audit_sha256": audit_pin["sha256"], "voice_sha256": args.voice_sha256,
        "calibration_sha256": args.calibration_sha256, "direction_sha256": args.direction_sha256,
        "native_settings": settings, "capture_receipts": sources, "sample_rate_hz": SAMPLE_RATE,
        "source_sha256": digest(Path(__file__)), "preflight": args.preflight,
        "waveforms": len(results), "rows": results,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("calibration", "direction", "capture", "stock", "model", "upstream", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("calibration-sha256", "direction-sha256", "voice-sha256", "gpu"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--memory-mib", type=int, required=True)
    cli.add_argument("--preflight", action="store_true")
    capture(cli.parse_args())
