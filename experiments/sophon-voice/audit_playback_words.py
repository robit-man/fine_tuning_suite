"""Check for intended words in the exact WAVs retained by a native playback session."""

import argparse
import json
import os
from pathlib import Path
import subprocess

from hift_reference_oracle import sha256, verify
from training_suite.evals.transcription import word_error_rate
from training_suite.sophon_speech import LANGUAGES, MARKUP, SAMPLE_RATE


def saved_prefix(path, contract, cases):
    if not path.exists():
        return []
    saved = json.loads(path.read_bytes())
    rows = saved["rows"]
    if (saved["contract"] != contract or len(rows) > len(cases)
            or any((r["id"], r["input_sha256"]) != (c["id"], c["waveform_sha256"])
                   for r, c in zip(rows, cases))):
        raise ValueError("Word audit checkpoint changed decoder or catalog prefix")
    return rows


def save_prefix(path, contract, rows):
    pending = path.with_suffix(path.suffix + ".tmp")
    with pending.open("w") as stream:
        json.dump({"contract": contract, "rows": rows}, stream, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(pending, path)
    directory = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(directory)
    finally:
        os.close(directory)


def audit(args):
    import ctranslate2
    from faster_whisper import WhisperModel
    import numpy as np

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if args.gpu:
        if visible != args.gpu or not args.gpu.startswith("GPU-") or "," in args.gpu or ctranslate2.get_cuda_device_count() != 1:
            raise RuntimeError("accelerated recognition requires exactly the broker-scoped CUDA device")
        device, precision = "cuda", "float16"
    elif visible == "":
        device, precision = "cpu", "int8"
    else:
        raise RuntimeError("the recorded playback audit requires an explicit CPU scope")
    verify(args.catalog, args.catalog_sha256)
    verify(args.asr / "model.bin", args.asr_sha256)
    cases = json.loads(args.catalog.read_bytes())["cases"]
    if not cases or len({row["id"] for row in cases}) != len(cases):
        raise ValueError("the playback catalog requires distinct recorded cases")
    audio_root = args.catalog.parent.resolve()
    model = WhisperModel(str(args.asr), device=device, compute_type=precision, cpu_threads=4, local_files_only=True)
    if args.ready:
        args.ready.touch(exist_ok=False)
    checkpoint = getattr(args, "checkpoint", None)
    rows = []
    if checkpoint:
        if device != "cpu" or not args.temperature_zero or args.transcribe_only:
            raise ValueError("Restartable word clocks require temperature-zero CPU scoring")
        contract = {"catalog": args.catalog_sha256, "model": args.asr_sha256, "code": sha256(Path(__file__)),
                    "ctranslate2": ctranslate2.__version__, "precision": precision}
        rows = saved_prefix(checkpoint, contract, cases)
    for index, case in enumerate(cases):
        audio = (audio_root / case["file"]).resolve()
        if not audio.is_relative_to(audio_root):
            raise ValueError(f"recorded waveform is outside its playback receipt: {case['id']}")
        verify(audio, case["waveform_sha256"])
        if index < len(rows):
            continue
        reference = " ".join(MARKUP.sub("", case["text"]).split())
        language = case.get("language", "en")
        if language not in LANGUAGES:
            raise ValueError(f"unsupported spoken language for {case['id']}")
        pcm = subprocess.check_output(["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(audio),
                                       "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1"])
        decoding = {"temperature": 0.0} if args.temperature_zero else {}
        segments, _ = model.transcribe(np.frombuffer(pcm, dtype="<f4").copy(), language=language, beam_size=2,
                                       word_timestamps=True, condition_on_previous_text=False, vad_filter=False,
                                       **decoding)
        segments = list(segments)
        transcript = "".join(segment.text for segment in segments).strip()
        words = [{"word": word.word.strip(), "start_s": word.start, "end_s": word.end}
                 for segment in segments for word in segment.words or ()]
        rows.append({"id": case["id"], "input_sha256": sha256(audio), "reference": reference, "language": language,
                     "transcript": transcript, "word_error_rate": (
                         None if args.transcribe_only or (case.get("nonlexical") is True and not reference)
                         else word_error_rate(reference, transcript)),
                     "words": words, "duration_s": case["samples"] / case.get("sample_rate_hz", SAMPLE_RATE),
                     "pcm_arrival_gap_max_ms": case["max_arrival_gap_ms"]})
        if checkpoint:
            save_prefix(checkpoint, contract, rows)
        print(f"{case['id']} {transcript!r}", flush=True)
        if args.progress:
            print(f"Whisper recordings {len(rows)}/{len(cases)}", flush=True)
    scope = ("Reference-free transcripts of archived original speech" if args.transcribe_only
             else "Recorded native PCM and recognizer words before acoustic playback or remote transport")
    report = {"scope": scope,
              "catalog_sha256": args.catalog_sha256, "asr_model_sha256": args.asr_sha256,
              "device": device, "gpu": args.gpu, "compute_type": precision,
              "temperature_fallback": not args.temperature_zero, "rows": rows}
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("catalog", "asr", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("catalog-sha256", "asr-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--gpu")
    parser.add_argument("--ready", type=Path)
    parser.add_argument("--checkpoint", type=Path, help="Resume a temperature-zero CPU word audit")
    parser.add_argument("--transcribe-only", action="store_true", help="Record words without claiming reference scores")
    parser.add_argument("--progress", action="store_true", help="Emit stable recording counts for live observation")
    parser.add_argument("--temperature-zero", action="store_true", help="Use beam search without sampled temperature fallback")
    audit(parser.parse_args())
