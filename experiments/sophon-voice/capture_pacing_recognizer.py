"""Capture diagnostic word timestamps on the original pacing waveforms."""

from argparse import ArgumentParser
import json
from math import isfinite
import os
from pathlib import Path
import re
import subprocess

from audit_opening_breath import digest, read_pinned, write_json


def parakeet(model_path):
    import torch
    from nemo.collections.asr.models import ASRModel

    torch.set_num_threads(3)
    model = ASRModel.restore_from(str(model_path), map_location="cpu").eval()

    def recognize(path):
        with torch.inference_mode():
            result, = model.transcribe([str(path)], batch_size=1, verbose=False, timestamps=True)
        return result.text, [{"word": item["word"], "start_s": float(item["start"]), "end_s": float(item["end"])}
                             for item in result.timestamp["word"]]

    return recognize


def whisper_vad(model_path):
    from faster_whisper import WhisperModel

    model = WhisperModel(str(model_path.parent), device="cpu", compute_type="int8", cpu_threads=4, local_files_only=True)

    def recognize(path):
        result, _ = model.transcribe(str(path), language="en", beam_size=2, condition_on_previous_text=False,
                                     vad_filter=True, word_timestamps=True)
        segments = list(result)
        return "".join(segment.text for segment in segments).strip(), [
            {"word": word.word, "start_s": float(word.start), "end_s": float(word.end)}
            for segment in segments for word in (segment.words or ())
        ]

    return recognize


def capture(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("The pacing diagnostic decoder requires an explicit CPU-only process scope")
    plan = read_pinned(args.plan, args.plan_sha256)
    source = plan["engines"][args.engine]
    model = Path(source["path"])
    if digest(model) != source["sha256"]:
        raise ValueError("The pinned diagnostic recognizer changed")
    recognize = {"parakeet": parakeet, "whisper-vad": whisper_vad}[args.engine](model)
    samples = args.out / "resampled"
    samples.mkdir(parents=True, mode=0o700)
    result, total = [], sum(source["recordings"] for source in plan["sources"].values())
    with (args.out / "progress.jsonl").open("x", buffering=1) as log:
        for cohort, entry in plan["sources"].items():
            manifest_path = Path(entry["path"])
            manifest = read_pinned(manifest_path, entry["sha256"])
            rows = manifest["review"]
            if len({row["parent"] for row in rows}) != entry["recordings"] or len(rows) != entry["recordings"]:
                raise ValueError("The whole manifest must appear exactly once in the diagnostic")
            for row in rows:
                key = row["parent"]
                if not re.fullmatch(r"[A-Za-z0-9_.-]+", key):
                    raise ValueError("Unexpected source recording name")
                original = manifest_path.parent / row["playback"]["file"]
                if digest(original) != row["playback"]["sha256"]:
                    raise ValueError("Original audio differs from the registered clocks")
                normalized = samples / f"{cohort}-{key}.wav"
                subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(original), "-ar", "16000",
                                "-ac", "1", "-c:a", "pcm_s16le", str(normalized)], check=True)
                transcript, spans = recognize(normalized)
                if any(not isfinite(item["start_s"]) or not isfinite(item["end_s"])
                       or not 0 <= item["start_s"] <= item["end_s"] for item in spans):
                    raise ValueError(f"Invalid original-audio timestamp for {key}")
                result.append({"cohort": cohort, "parent": key, "sha256": row["playback"]["sha256"],
                               "resampled_sha256": digest(normalized), "transcript": transcript, "spans": spans})
                log.write(json.dumps({"done": len(result), "total": total, "cohort": cohort, "parent": key}) + "\n")
                print(f"progress {len(result)}/{total} {cohort} {key}", flush=True)
    write_json(args.out / "recognition.json", {"engine": args.engine, "plan_sha256": args.plan_sha256, "rows": result})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--engine", choices=("parakeet", "whisper-vad"), required=True)
    cli.add_argument("--out", type=Path, required=True)
    capture(cli.parse_args())
