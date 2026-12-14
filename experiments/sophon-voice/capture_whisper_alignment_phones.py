"""Capture fitting-only phone lattices on original and native matched whisper inputs."""

import argparse
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file
import soundfile
import torch
from torchaudio.functional import resample
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_pause_phones import convolution_clock


def capture(args):
    torch.set_num_threads(2)
    if torch.cuda.is_available():
        raise RuntimeError("Make the offline phone teacher CPU-only")
    teacher = read_pinned(args.teacher, args.teacher_sha256)
    model_dir = args.teacher.with_name("phone-model")
    hashes = {}
    for entry in teacher["files"]:
        path = model_dir / entry["name"]
        if path.stat().st_size != entry["size"] or digest(path) != entry["sha256"]:
            raise ValueError(f"Phone teacher asset changed: {path}")
        hashes[path.name] = entry["sha256"]
    model = Wav2Vec2ForCTC.from_pretrained(model_dir, local_files_only=True, use_safetensors=True).eval()
    features = Wav2Vec2FeatureExtractor.from_pretrained(model_dir, local_files_only=True)
    vocab = read_pinned(model_dir / "vocab.json", hashes["vocab.json"])
    stride, field = convolution_clock(model.config.conv_kernel, model.config.conv_stride)
    blank = model.config.pad_token_id
    if vocab["<pad>"] != blank or sorted(vocab.values()) != list(range(model.config.vocab_size)):
        raise ValueError("Phone teacher output does not match the registered vocabulary")

    native = read_pinned(args.capture, args.capture_sha256)
    inputs = {}
    for take in native["rows"]:
        source = take["source"]
        inputs[take["id"]] = (Path(source["path"]), source["sha256"], source["samples"])
        if take["style"] == "neutral":
            comparison = take["arms"]["code_only"]
            path = (args.capture.parent / comparison["file"]).resolve(strict=True)
            if not path.is_relative_to(args.capture.parent.resolve()):
                raise ValueError("Code-only reference is outside the registered capture")
            inputs[f'{take["case"]}-stock'] = (path, comparison["sha256"], comparison["samples"])
    cases = {take["case"] for take in native["rows"]}
    if set(inputs) != {f"{case}-{take}" for case in cases for take in ("stock", "neutral", "whisper")}:
        raise ValueError("Phone alignment requires all three inputs for each fitting pair")
    args.out.mkdir(mode=0o700)
    rows = []
    with torch.inference_mode():
        for index, (key, (path, checksum, samples)) in enumerate(inputs.items(), 1):
            if digest(path) != checksum:
                raise ValueError(f"Phone alignment input changed: {key}")
            audio, sr = soundfile.read(path, dtype="float32", always_2d=True)
            if sr != 24000 or audio.shape != (samples, 1) or not np.isfinite(audio).all():
                raise ValueError(f"Unexpected original PCM clock: {key}")
            value = resample(torch.from_numpy(audio[:, 0].copy()), sr, features.sampling_rate)
            batch = features(value.numpy(), sampling_rate=features.sampling_rate, return_tensors="pt")
            posterior = model(**batch).logits[0].float().softmax(-1).numpy()
            expected = (len(value) - field) // stride + 1
            if posterior.shape != (expected, len(vocab)) or not np.isfinite(posterior).all():
                raise ValueError(f"Invalid phone posterior for {key}")
            filename = args.out / f"{key}.safetensors"
            save_file({"posterior": posterior}, filename)
            rows.append({"id": key, "samples": samples, "audio_sha256": checksum,
                         "file": filename.name, "sha256": digest(filename), "frames": expected})
            print(f"Phone lattices {index}/{len(inputs)}", flush=True)
    write_json(args.out / "lattices.json", {
        "scope": "Original human and code-only Talker fitting-source phone lattices",
        "capture_sha256": args.capture_sha256, "teacher_sha256": args.teacher_sha256,
        "device": "cpu", "precision": str(next(model.parameters()).dtype), "vocabulary": vocab, "blank": blank,
        "rate": features.sampling_rate, "stride": stride, "field": field, "rows": rows,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "teacher", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("capture-sha256", "teacher-sha256"):
        parser.add_argument(f"--{name}", required=True)
    capture(parser.parse_args())
