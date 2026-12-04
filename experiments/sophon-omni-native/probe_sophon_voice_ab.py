"""Replay matched text across two original Sophon voice profiles and score their separation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
import wave
from pathlib import Path


PROMPTS = (
    "The wooden bridge crosses the river near the old mill. A cool wind carries the scent of rain.",
    "Please put the blue notebook beside the small copper lamp. I will pick it up before lunch.",
)
ECAPA_SHA256 = {
    "embedding_model.ckpt": "0575cb64845e6b9a10db9bcb74d5ac32b326b8dc90352671d345e2ee3d0126a2",
    "hyperparams.yaml": "6f78854fa04ba59e761437b76a2575d3aba5e5016de3e9b69f0c9a5077fb1a41",
    "mean_var_norm_emb.ckpt": "cd70225b05b37be64fc5a95e24395d804231d43f74b2e1e5a513db7b69b34c33",
    "classifier.ckpt": "fd9e3634fe68bd0a427c95e354c0c677374f62b3f434e45b78599950d860d535",
    "label_encoder.txt": "e13c3a167bb4112685670ee896d20e2b565af16b3a4ceeaa8689fa4d22adb8b9",
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def capture(args) -> None:
    from training_suite.sophon_speech import SAMPLE_RATE, SophonSpeech

    if args.worker_url:
        if args.voice_a_url or args.voice_b_url or args.voice_a_name == args.voice_b_name:
            raise ValueError("a shared worker requires two distinct registered voice names")
        workers = {
            "a": SophonSpeech(args.worker_url, voice=args.voice_a_name),
            "b": SophonSpeech(args.worker_url, voice=args.voice_b_name),
        }
    else:
        if not args.voice_a_url or not args.voice_b_url or args.voice_a_url == args.voice_b_url:
            raise ValueError("separate frozen voice layouts require distinct worker endpoints")
        workers = {"a": SophonSpeech(args.voice_a_url), "b": SophonSpeech(args.voice_b_url)}
    profiles = {}
    for key, file in (("a", args.profile_a), ("b", args.profile_b)):
        profile = json.loads(file.read_text())
        sha = digest(file.parent / "voices/chelsie.safetensors")
        if sha != profile["baked_voice_sha256"] or profile["language"] != "en":
            raise ValueError("staged voice profile receipt does not match the English speaker file")
        profiles[key] = sha
    if profiles["a"] == profiles["b"]:
        raise ValueError("voice profile payloads must differ")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows = []
    for case, text in enumerate(PROMPTS):
        for index, profile in enumerate(("a", "b", "a")):
            pcm = bytearray()
            first_pcm = None
            started = time.monotonic()
            for frame in workers[profile].frames(text, "en"):
                if first_pcm is None and any(frame):
                    first_pcm = 1_000 * (time.monotonic() - started)
                pcm.extend(frame)
            if first_pcm is None or len(pcm) % 2:
                raise RuntimeError(f"invalid audio for voice {profile} case {case}")
            filename = f"case-{case}-{index}-{profile}.wav"
            with wave.open(str(args.out / filename), "wb") as output:
                output.setparams((1, 2, SAMPLE_RATE, 0, "NONE", ""))
                output.writeframes(pcm)
            rows.append({
                "case": case, "sequence_index": index, "profile": profile, "text": text,
                "file": filename, "sha256": digest(args.out / filename),
                "first_nonsilent_pcm_ms": first_pcm, "completion_ms": 1_000 * (time.monotonic() - started),
                "samples": len(pcm) // 2,
            })
    mode = "matched_A_B_A_shared_worker" if args.worker_url else "matched_A_B_A_distinct_frozen_workers"
    save(args.out / "capture.json", {"mode": mode, "profiles": profiles, "utterances": rows})


def score(args) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    import numpy as np
    import torch
    from speechbrain.inference.speaker import EncoderClassifier
    from torch.nn.functional import cosine_similarity

    ecapa = args.ecapa.resolve(strict=True)
    if {name: digest(ecapa / name) for name in ECAPA_SHA256} != ECAPA_SHA256:
        raise ValueError("speaker evaluator checkpoint or configuration digest changed")
    torch.set_num_threads(2)
    encoder = EncoderClassifier.from_hparams(
        source=str(ecapa), savedir=str(args.out.parent / "ecapa-runtime"),
        overrides={"pretrained_path": str(ecapa)}, run_opts={"device": "cpu"},
    )

    @torch.inference_mode()
    def embed(path):
        pcm = subprocess.check_output([
            "ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path),
            "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1",
        ])
        samples = torch.from_numpy(np.frombuffer(pcm, dtype="<f4").copy()).unsqueeze(0)
        features = encoder.encode_batch(samples).flatten()
        if not bool(torch.isfinite(features).all()) or not bool(features.norm() > 0):
            raise RuntimeError("speaker encoder returned an invalid embedding")
        return features

    references = {"a": args.reference_a, "b": args.reference_b}
    enrolled = {key: embed(path) for key, path in references.items()}
    summary = {
        "device": "cpu", "evaluator": "speechbrain/spkrec-ecapa-voxceleb@f51af0c6969a034d0401d116a46bfb25c2bdb8af",
        "reference_sha256": {key: digest(path) for key, path in references.items()},
        "reference_pair_cosine": float(cosine_similarity(enrolled["a"], enrolled["b"], dim=0)),
        "rows": [],
    }
    if args.capture:
        capture_data = json.loads(args.capture.read_text())
        summary["capture_sha256"] = digest(args.capture)
        for row in capture_data["utterances"]:
            clip = args.capture.parent / row["file"]
            if digest(clip) != row["sha256"]:
                raise ValueError("synthesized clip digest changed")
            vector = embed(clip)
            cosines = {key: float(cosine_similarity(vector, reference, dim=0)) for key, reference in enrolled.items()}
            summary["rows"].append({
                "case": row["case"], "sequence_index": row["sequence_index"],
                "requested": row["profile"], "nearest_reference": max(cosines, key=cosines.get),
                "reference_cosines": cosines, "sha256": row["sha256"],
            })
    save(args.out, summary)
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture_parser = commands.add_parser("capture")
    for flag in ("worker-url", "voice-a-url", "voice-b-url"):
        capture_parser.add_argument(f"--{flag}")
    capture_parser.add_argument("--voice-a-name", default="synthetic_a")
    capture_parser.add_argument("--voice-b-name", default="synthetic_b")
    for flag in ("profile-a", "profile-b", "out"):
        capture_parser.add_argument(f"--{flag}", type=Path, required=True)
    score_parser = commands.add_parser("score")
    for flag in ("reference-a", "reference-b", "ecapa", "out"):
        score_parser.add_argument(f"--{flag}", type=Path, required=True)
    score_parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    if args.command == "capture":
        capture(args)
    else:
        score(args)


if __name__ == "__main__":
    main()
