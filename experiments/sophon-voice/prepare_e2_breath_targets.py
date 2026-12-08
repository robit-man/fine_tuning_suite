"""Align native E2 rehearsal mels and human breath references for envelope fitting."""

import argparse
import importlib
import json
import os
from pathlib import Path
import re
import subprocess

import ctranslate2
from faster_whisper import WhisperModel
import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torchaudio.functional import resample

from fit_breath_voicing import measure_mel
from hift_reference_oracle import sha256, verify
from training_suite.sophon_speech import MARKUP


def human_references(data, mel_spectrogram):
    manifest = json.loads((data / "manifest.json").read_text())
    verify(data / "frames.npz", manifest["frames_sha256"])
    tensors = {}
    with np.load(data / "frames.npz", allow_pickle=False) as cache:
        for row in manifest["rows"]:
            key = row["key"]
            pcm = torch.tensor(cache[f"{key}-pcm"], dtype=torch.float32, device="cuda")[None] / 32768
            mel = measure_mel(resample(pcm, manifest["sample_rate_hz"], 24000), mel_spectrogram)[0]
            labels = torch.from_numpy(cache[f"{key}-labels"])
            if abs(len(labels) - mel.shape[-1]) > 1:
                raise ValueError("human label clock differs from the native mel clock")
            n = min(len(labels), mel.shape[-1])
            tensors[f"{key}-mel"] = mel[:, :n].cpu().contiguous()
            tensors[f"{key}-labels"] = labels[:n].contiguous()
    return manifest, tensors


def align_rehearsal(capture, panel, recognizer):
    contract = json.loads((capture / "summary.json").read_text())
    verify(panel, contract["panel_sha256"])
    cases = {case["id"]: case for case in json.loads(panel.read_text())}
    result = []
    for row in contract["rows"]:
        identifier = row["id"]
        expected = MARKUP.sub("", cases[identifier]["reference"]).strip()
        waveform = capture / f"{identifier}-stock.wav"
        verify(waveform, row["arms"]["stock"]["wav_sha256"])
        mel = capture / row["e2_mel"]["file"]
        verify(mel, row["e2_mel"]["sha256"])
        signal = load_file(mel)["mel"]
        if signal.shape[-1] * 480 != row["arms"]["stock"]["samples"]:
            raise ValueError("native rehearsal waveform and E2 mel duration differ")
        raw = subprocess.check_output(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(waveform),
                                       "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"])
        words, _ = recognizer.transcribe(np.frombuffer(raw, dtype="<f4").copy(), language="en", beam_size=2,
                                        word_timestamps=True, condition_on_previous_text=False, vad_filter=False)
        segments = list(words)
        transcript = "".join(segment.text for segment in segments).strip()
        timed = [word for segment in segments for word in (segment.words or [])]
        recognized = re.findall(r"\w+", transcript.casefold())
        first_words = re.findall(r"\w+", expected.casefold())[:2]
        first = timed[0].start if timed and recognized[:2] == first_words else None
        if first is not None and first < .30:
            first = None
        result.append({"id": identifier, "reference": expected, "transcript": transcript, "first_lexical_s": first,
                       "waveform_sha256": row["arms"]["stock"]["wav_sha256"], "e2_mel": row["e2_mel"]})
        print(identifier, first, flush=True)
    return result


def run(args):
    if (os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1
            or ctranslate2.get_cuda_device_count() != 1):
        raise RuntimeError("feature preparation needs exactly its brokered CUDA device")
    memory_fraction = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < memory_fraction <= 1:
        raise ValueError("the feature allocator cap must fit its leased CUDA device")
    torch.cuda.set_per_process_memory_fraction(memory_fraction)
    torch.set_num_threads(2)
    verify(args.human / "manifest.json", args.human_sha256)
    verify(args.rehearsal / "summary.json", args.rehearsal_sha256)
    verify(args.asr / "model.bin", args.asr_sha256)
    module = importlib.import_module("vllm_omni.model_executor.models.cosyvoice3.utils")
    verify(Path(module.__file__), args.mel_source_sha256)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    manifest, tensors = human_references(args.human, module.mel_spectrogram)
    features = args.out / "human-mels.safetensors"
    save_file(tensors, features)
    recognizer = WhisperModel(str(args.asr), device="cuda", compute_type="float16", local_files_only=True)
    aligned = align_rehearsal(args.rehearsal, args.panel, recognizer)
    report = {"scope": "Canonical human log-mels with acoustic proxy frames and separately aligned native rehearsal",
              "human_sha256": args.human_sha256, "human_mel_sha256": sha256(features),
              "rehearsal_sha256": args.rehearsal_sha256, "asr_sha256": args.asr_sha256,
              "mel_source_sha256": args.mel_source_sha256, "human": manifest["rows"], "rehearsal": aligned}
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("human", "rehearsal", "panel", "asr", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("human-sha256", "rehearsal-sha256", "asr-sha256", "mel-source-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    run(parser.parse_args())
