"""Check for intended words in the exact WAVs retained by a native playback session."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from hift_reference_oracle import sha256, verify
from training_suite.evals.transcription import word_error_rate
from training_suite.sophon_speech import MARKUP, SAMPLE_RATE


def audit(args):
    from faster_whisper import WhisperModel
    import numpy as np

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("the recorded playback audit requires an explicit CPU scope")
    verify(args.catalog, args.catalog_sha256)
    verify(args.asr / "model.bin", args.asr_sha256)
    cases = json.loads(args.catalog.read_bytes())["cases"]
    if not cases or len({row["id"] for row in cases}) != len(cases):
        raise ValueError("the playback catalog requires distinct recorded cases")
    audio_root = args.catalog.parent.resolve()
    model = WhisperModel(str(args.asr), device="cpu", compute_type="int8", cpu_threads=4, local_files_only=True)
    rows = []
    for case in cases:
        audio = (audio_root / case["file"]).resolve()
        if not audio.is_relative_to(audio_root):
            raise ValueError(f"recorded waveform is outside its playback receipt: {case['id']}")
        verify(audio, case["waveform_sha256"])
        reference = " ".join(MARKUP.sub("", case["text"]).split())
        pcm = subprocess.check_output(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(audio),
                                       "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"])
        segments, _ = model.transcribe(np.frombuffer(pcm, dtype="<f4").copy(), language="en", beam_size=2,
                                       word_timestamps=True, condition_on_previous_text=False, vad_filter=False)
        segments = list(segments)
        transcript = "".join(segment.text for segment in segments).strip()
        words = [{"word": word.word.strip(), "start_s": word.start, "end_s": word.end}
                 for segment in segments for word in segment.words or ()]
        rows.append({"id": case["id"], "input_sha256": sha256(audio), "reference": reference,
                     "transcript": transcript, "word_error_rate": word_error_rate(reference, transcript),
                     "words": words, "duration_s": case["samples"] / SAMPLE_RATE,
                     "pcm_arrival_gap_max_ms": case["max_arrival_gap_ms"]})
        print(f"{case['id']} {transcript!r}", flush=True)
    report = {"scope": "Recorded native PCM and recognizer words before acoustic playback or remote transport",
              "catalog_sha256": args.catalog_sha256, "asr_model_sha256": args.asr_sha256,
              "device": "cpu", "compute_type": "int8", "rows": rows}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "asr", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("catalog-sha256", "asr-sha256"):
        parser.add_argument(f"--{name}", required=True)
    audit(parser.parse_args())
