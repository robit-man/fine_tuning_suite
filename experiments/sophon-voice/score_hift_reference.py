"""Score source and frozen-HiFT resynthesis on the same held-out utterances."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
from statistics import median
import subprocess

from hift_reference_oracle import sha256, verify
from training_suite.evals.transcription import word_error_rate


def run(args):
    import ctranslate2
    from faster_whisper import WhisperModel
    import numpy as np

    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu.startswith("GPU-") or "," in gpu or ctranslate2.get_cuda_device_count() != 1:
        raise RuntimeError("HiFT transcription requires exactly one broker-scoped CUDA device")
    verify(args.asr / "model.bin", args.asr_sha256)
    plan = json.loads((args.renders / "run.json").read_bytes())
    if not (args.renders / "completed").is_file():
        raise ValueError("HiFT render is incomplete")
    cases = [json.loads(line) for line in (args.renders / "waveforms.jsonl").read_text().splitlines()]
    if [case["id"] for case in cases] != plan["cases"]:
        raise ValueError("HiFT output does not cover the frozen held-out case list")
    args.out.mkdir(mode=0o700)
    model = WhisperModel(str(args.asr), device="cuda", device_index=0, compute_type="float16", local_files_only=True)
    metrics = {name: {"exact": 0, "edits": 0} for name in ("source", *plan["arms"])}
    words = 0
    with (args.out / "recognition.jsonl").open("x", encoding="utf-8", buffering=1) as ledger:
        for index, case in enumerate(cases):
            text = case["reference"]
            count = len(re.findall(r"\w+", text.casefold()))
            words += count
            recognition = {}
            candidates = {"source": (Path(case["source"]), case["source_sha256"])}
            for label, audio in case["arms"].items():
                if Path(audio["file"]).name != audio["file"]:
                    raise ValueError(f"unexpected render filename for {case['id']}")
                candidates[label] = (args.renders / audio["file"], audio["sha256"])
            for label, (path, digest) in candidates.items():
                verify(path, digest)
                pcm = subprocess.check_output(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(path),
                                               "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"])
                segments, _ = model.transcribe(np.frombuffer(pcm, dtype="<f4"), language="en", beam_size=2,
                                               condition_on_previous_text=False, vad_filter=False)
                transcript = "".join(segment.text for segment in segments).strip()
                edits = round(word_error_rate(text, transcript) * count)
                metrics[label]["exact"] += edits == 0
                metrics[label]["edits"] += edits
                recognition[label] = {"transcript": transcript, "word_edits": edits}
            print(json.dumps({"id": case["id"], "reference": text, "reference_words": count,
                              "recognition": recognition}, ensure_ascii=False), file=ledger)
            print(f"{index + 1}/{len(cases)} {case['id']}", flush=True)
            if index == 0:
                (args.out / "ready").touch()
    for label, arm in metrics.items():
        arm["word_error_rate"] = arm["edits"] / words
        arm["added_word_error_rate"] = (arm["edits"] - metrics["source"]["edits"]) / words
        if label != "source":
            arm["median_log_mel_mae"] = median(case["arms"][label]["source_log_mel_mae"] for case in cases)
            arm["median_absolute_duration_error_ms"] = 1000 * median(
                abs(case["arms"][label]["samples"] - case["source_samples"]) / plan["sample_rate_hz"] for case in cases
            )
    out = {"scope": plan["scope"], "cases": len(cases), "reference_words": words,
           "source_speakers": len({case["speaker"] for case in cases}), "gpu_uuid": gpu,
           "asr_model": str(args.asr.resolve()), "asr_sha256": args.asr_sha256,
           "render_ledger_sha256": sha256(args.renders / "waveforms.jsonl"), "arms": metrics}
    (args.out / "summary.json").write_text(json.dumps(out, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--renders", type=Path, required=True)
    parser.add_argument("--asr", type=Path, required=True)
    parser.add_argument("--asr-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
