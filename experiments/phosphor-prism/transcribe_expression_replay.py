"""Prepare weak transcript labels on recording groups from the expressive replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from collections import defaultdict
from pathlib import Path

import ctranslate2
import numpy as np
from faster_whisper import WhisperModel


def cohort(path, per_label):
    labels = defaultdict(set)
    audio = {}
    with path.open() as rows:
        for line in rows:
            row = json.loads(line)
            if not row["speech_supervision_eligible"]:
                continue
            group = row["recording_group"]
            audio[group] = row["audio"]
            for label in row["authored_tags"] or ["unmarked"]:
                labels[label].add(group)
    # PCM digests provide a reproducible ordering across metadata exports.
    groups = sorted({group for matches in labels.values() for group in sorted(matches)[:per_label]})
    return [(group, audio[group]) for group in groups]


def load_decoder(path, *, device="cuda"):
    if device == "cpu":
        model = WhisperModel(str(path), device="cpu", compute_type="int8", cpu_threads=4, local_files_only=True)
        return model, None
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu.startswith("GPU-") or "," in gpu or ctranslate2.get_cuda_device_count() != 1:
        raise RuntimeError("the transcription pilot requires one broker-scoped CUDA device")
    model = WhisperModel(str(path), device="cuda", device_index=0,
                         compute_type="float16", local_files_only=True)
    return model, gpu


def transcribe(model, wav, *, language=None):
    pcm = subprocess.check_output(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0", "-ac", "1",
         "-ar", "16000", "-f", "f32le", "pipe:1"], input=wav,
    )
    segments, info = model.transcribe(np.frombuffer(pcm, dtype="<f4"), beam_size=1, word_timestamps=True,
                                      condition_on_previous_text=False, language=language)
    spans = [{"start": word.start, "end": word.end, "word": word.word,
              "asr_word_probability": word.probability}
             for segment in segments for word in (segment.words or [])]
    return {"text": "".join(word["word"] for word in spans).strip(),
            "language": info.language, "words": spans}


def run(args):
    model, gpu = load_decoder(args.model)
    args.out.mkdir(mode=0o700)
    (args.out / "resident").touch()
    counts = {}
    for split, size in (("train", args.train_per_label), ("eval", args.eval_per_label)):
        counts[split] = {"recordings": 0, "nonempty": 0}
        with (args.out / f"{split}.jsonl").open("w") as output:
            for group, audio in cohort(args.corpus / f"{split}.jsonl", size):
                path = Path(audio["path"])
                wav = path.read_bytes()
                if hashlib.sha256(wav).hexdigest() != audio["sha256"]:
                    raise ValueError(f"audio digest mismatch: {path}")
                evidence = transcribe(model, wav)
                output.write(json.dumps({"recording_group": group, "audio_sha256": audio["sha256"],
                                         **evidence},
                                        ensure_ascii=False) + "\n")
                output.flush()
                counts[split]["recordings"] += 1
                counts[split]["nonempty"] += bool(evidence["text"])
    summary = {"label_origin": "weak ASR transcripts", "model": str(args.model.resolve()),
               "gpu_uuid": gpu, "counts": counts}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-per-label", type=int, default=32)
    parser.add_argument("--eval-per-label", type=int, default=8)
    args = parser.parse_args()
    if min(args.train_per_label, args.eval_per_label) < 1:
        parser.error("per-label counts must be positive")
    run(args)


if __name__ == "__main__":
    main()
