"""Capture decoder inputs and mels from byte-exact replays of generated neutral speech."""

import argparse
from hashlib import sha256
import importlib
import io
import os
from pathlib import Path
import sys
import wave

from safetensors.torch import load_file, save_file
import torch

from audit_opening_breath import digest, write_json
from fit_whisper_phone_aligned_mels import read_manifest
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import replay_latents


def wave_hash(pcm):
    output = io.BytesIO()
    with wave.open(output, "wb") as stream:
        stream.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        stream.writeframes(pcm)
    return sha256(output.getvalue()).hexdigest()


def run(args):
    receipt = args.receipt
    evidence = receipt / "capture-evidence.sha256"
    summary = read_manifest(receipt / "native/summary.json", evidence)
    stock = read_manifest(receipt / "native/source.json", evidence)
    audit = read_manifest(args.audit, args.pins)
    if not (summary["completed"] == summary["planned"] == summary["replay_exact"]
            and stock["arm"] == "stock" and stock["voice_sha256"] == audit["conditioning"]["sha256"]
            and stock["audit_sha256"] == digest(args.audit)):
        raise ValueError("Require every original neutral render and its verified speaker and decoder settings")
    verify_speech_assets(args.model, audit)
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("Original acoustic engine differs from the speech audit")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise ValueError("Use the exact scoped CUDA device")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(stock["seed"])
    os.environ.update(SOPHON_MODEL_DIR=str(args.model), S220_SLOTS="1", S220_NT="2", S220_KVC_WARM="0",
                      S220_AD_GRAPH="0", S220_HIFT_GRAPH="0", S220_PREP_WARM="0", S220_AHEAD="0",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine = importlib.import_module("engine220")
    core = engine.Core()
    with core.cv:
        core.stop = True
        core.cv.notify_all()
    core.th.join()
    mel_dir = args.out / "mels"
    mel_dir.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"pid": os.getpid(), "gpu": args.gpu})
    rows = []
    for index, row in enumerate(summary["rows"]):
        key = row["id"]
        tensor = receipt / "native" / f"{key}.safetensors"
        if digest(tensor) != row["latent_sha256"]:
            raise ValueError(f"Original emitted Talker frames changed for {key}")
        frames = load_file(tensor, device="cuda")["frames"]
        captured = []
        conditions = []
        feature_frames = 0

        def observe_condition(features, offset):
            nonlocal feature_frames
            if offset != feature_frames:
                raise ValueError(f"Native conditioning chunks are discontinuous for {key}")
            conditions.append(features.detach().clone())
            feature_frames += features.shape[-1]
            return features

        def observe(hift, packets):
            captured[:] = [render.mel_cum for render, _, _ in packets]
            return engine.EN._hift_batch(hift, packets)

        torch.manual_seed(stock["seed"] + index)
        pcm = replay_latents(core, engine, row["language"], frames, row["native_adapter_plans"],
                             row["native_decoder_batches"], condition=observe_condition, vocode=observe)
        mel, = captured[-1:]
        conditioning = torch.cat(conditions, dim=-1)
        if (wave_hash(pcm) != row["waveform_sha256"] or len(pcm) != 2 * row["replay_samples"]
                or mel.shape[-1] * 960 != len(pcm) or conditioning.shape != mel.shape
                or not torch.isfinite(conditioning).all()):
            raise ValueError(f"Captured conditioning and mel must match the original generated PCM clock for {key}")
        path = mel_dir / f"{key}.safetensors"
        save_file({"mel": mel[0].float().cpu().contiguous(),
                   "e2_condition": conditioning[0].float().cpu().contiguous()}, path)
        rows.append({"id": key, "file": f"mels/{path.name}", "sha256": digest(path),
                     "waveform_sha256": row["waveform_sha256"], "frames": mel.shape[-1]})
        print(f"Generated neutral mels {len(rows)}/{len(summary['rows'])}", flush=True)
    write_json(args.out / "mels.json", {"scope": "Byte-exact native PCM, decoder conditioning and mel clock",
                                       "rows": rows, "voice_sha256": stock["voice_sha256"],
                                       "generated_capture_sha256": digest(receipt / "native/summary.json")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("receipt", "out", "model", "audit", "pins", "upstream"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    run(parser.parse_args())
