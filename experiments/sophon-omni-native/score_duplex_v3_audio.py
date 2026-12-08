"""Transcribe aligned v3 playback locally and measure recorded timing diagnostics."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import wave
from importlib.metadata import version
from pathlib import Path
from statistics import median

def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def timing(trace: dict, words: list[dict]) -> dict:
    events = trace["events"]
    if trace.get("playback_clock") == "independent_pipewire_monitor":
        # The monitor WAV and client events have separate origins. ASR stays on the WAV clock.
        return {
            "first_server_speech_start_s": None, "first_server_speech_stop_s": None,
            "first_recognized_word_s": words[0]["start_s"] if words else None,
            "first_observed_tool_s": trace["calls"][0]["observed_s"] if trace["calls"] else None,
            "first_word_minus_server_stop_s": None, "first_tool_minus_server_stop_s": None,
            "observed_cancellations": sum(event["type"] == "response.cancel" for event in events),
            "tool_result_word_windows": [],
        }
    start = next((event["time_s"] for event in events if event["type"] == "input_audio_buffer.speech_started"), None)
    stop = next((event["time_s"] for event in events if event["type"] == "input_audio_buffer.speech_stopped"), None)
    first_word = next((word["start_s"] for word in words if start is not None and word["start_s"] >= start), None)
    first_call = next((call["observed_s"] for call in trace["calls"] if start is not None and call["observed_s"] >= start), None)
    delivered = [call for call in trace["calls"] if call["status"] == "result_delivered"]
    following = []
    next_sends = [call["result_sent_s"] for call in delivered[1:]] + [float("inf")]
    for call, upper in zip(delivered, next_sends):
        sent = call["result_sent_s"]
        first = next((word["start_s"] for word in words if sent <= word["start_s"] < upper), None)
        following.append({"call_id": call["call_id"], "result_sent_s": sent, "next_aligned_word_s": first})
    return {
        "first_server_speech_start_s": start, "first_server_speech_stop_s": stop,
        "first_recognized_word_s": first_word, "first_observed_tool_s": first_call,
        "first_word_minus_server_stop_s": first_word - stop if first_word is not None and stop is not None else None,
        "first_tool_minus_server_stop_s": first_call - stop if first_call is not None and stop is not None else None,
        "observed_cancellations": sum(event["type"] == "response.cancelled" for event in events),
        "tool_result_word_windows": following,
    }


def transcribe(model, audio: Path, sample_rate: int = 24_000) -> list[dict]:
    import numpy as np

    with wave.open(str(audio), "rb") as wav:
        if sample_rate not in {16_000, 24_000} or wav.getparams()[:3] != (1, 2, sample_rate):
            raise ValueError(f"unexpected v3 capture format for {audio.parent.name}")
        if not wav.getnframes():
            return []
    pcm = subprocess.check_output([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(audio),
        "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1",
    ])
    segments, _ = model.transcribe(
        np.frombuffer(pcm, dtype="<f4"), language="en", beam_size=5,
        condition_on_previous_text=False, word_timestamps=True, vad_filter=True,
    )
    return [
        {"start_s": float(word.start), "end_s": float(word.end), "text": word.word}
        for segment in segments for word in segment.words or ()
    ]


def describe(values: list[float]) -> dict:
    return {
        "count": len(values), "negative_intervals": sum(bool(value < 0) for value in values),
        "median_s": median(values) if values else None,
    }


def score(args) -> dict:
    import faster_whisper

    manifest_hash = digest(args.manifest)
    if manifest_hash != args.manifest_sha256:
        raise ValueError("frozen v3 manifest does not match its pinned hash")
    model = args.model.resolve(strict=True)
    assets = {name: digest(model / name) for name in ("model.bin", "config.json", "tokenizer.json")}
    vocabulary = [name for name in ("vocabulary.json", "vocabulary.txt") if (model / name).is_file()]
    if not vocabulary:
        raise ValueError("the pinned ASR snapshot is missing its vocabulary")
    assets.update({name: digest(model / name) for name in vocabulary})
    preprocessor = model / "preprocessor_config.json"
    assets[preprocessor.name] = digest(preprocessor) if preprocessor.is_file() else None
    vad = Path(faster_whisper.__file__).parent / "assets/silero_vad_v6.onnx"
    if assets["model.bin"] != args.model_sha256 or digest(vad) != args.vad_sha256:
        raise ValueError("pinned ASR or VAD model has changed")
    settings = {
        "model_revision": model.name, "assets": assets, "vad_sha256": args.vad_sha256,
        "engine": {package: version(package) for package in ("faster-whisper", "ctranslate2", "onnxruntime")},
        "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
        "device": "cpu", "compute_type": "int8", "cpu_threads": args.cpu_threads, "beam_size": 5,
        "condition_on_previous_text": False, "word_timestamps": True, "vad_filter": True,
    }
    decoder = None
    rows = []
    profile = None
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    recordings = json.loads(args.manifest.read_text())["recordings"]
    selected = [item for item in recordings if args.scenario is None or item["scenario_id"] in args.scenario]
    for recording in selected:
        name = recording["recording_id"]
        folder = args.capture / name
        trace_path = folder / "replay.json"
        if not trace_path.is_file() and args.allow_partial:
            continue
        trace = json.loads(trace_path.read_text())
        identity = trace["identity"]
        audio = folder / "output.wav"
        if (identity["manifest_sha256"] != manifest_hash or identity["recording_id"] != name
                or identity["input_sha256"] != recording["input_sha256"] or trace["output_sha256"] != digest(audio)):
            raise ValueError(f"the v3 recording identity or waveform has changed for {name}")
        current = {key: identity[key] for key in ("runtime_id", "trailing_seconds", "realtime", "bridge", "instructions")}
        if profile is None:
            profile = current
        elif profile != current:
            raise ValueError("audio diagnostics require a common capture profile")
        pinned = {"replay_sha256": digest(trace_path), "audio_sha256": trace["output_sha256"], "asr": settings}
        path = args.out / f"{name}.json"
        if path.is_file():
            row = json.loads(path.read_text())
            if row["inputs"] != pinned:
                raise ValueError(f"existing score for {name} has a different input identity")
        else:
            if decoder is None:
                decoder = faster_whisper.WhisperModel(
                    str(model), device="cpu", compute_type="int8", cpu_threads=args.cpu_threads, local_files_only=True,
                )
            words = transcribe(decoder, audio, trace.get("sample_rate", 24_000))
            row = {"recording_id": name, "inputs": pinned, "words": words, "timing": timing(trace, words)}
            atomic_json(path, row)
        rows.append(row)
    if not rows:
        raise ValueError("no selected v3 recordings are available")
    summary = {
        "schema": "robit.full-duplex-bench-v3-local-audio-diagnostics.v1",
        "scope": ("ASR word positions in the playback WAV and tool times in the client trace. "
                  "Cross-clock intervals are reported only for clock-aligned captures."),
        "manifest_sha256": manifest_hash, "runtime": profile, "asr": settings,
        "rows": len(rows), "selected": len(selected), "frozen": len(recordings),
        "recordings_with_recognized_words": sum(bool(row["words"]) for row in rows),
        "recordings_with_reported_cancellations": sum(bool(row["timing"]["observed_cancellations"]) for row in rows),
        "timing": {
            key: describe([row["timing"][key] for row in rows if row["timing"][key] is not None])
            for key in ("first_word_minus_server_stop_s", "first_tool_minus_server_stop_s")
        },
    }
    atomic_json(args.out / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("manifest", "capture", "model", "out"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    for identity in ("manifest-sha256", "model-sha256", "vad-sha256"):
        parser.add_argument(f"--{identity}", required=True)
    parser.add_argument("--cpu-threads", type=int, default=2)
    parser.add_argument("--scenario", action="append")
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.cpu_threads <= 8:
        parser.error("CPU thread count must be between 1 and 8")
    os.environ["HF_HUB_OFFLINE"] = "1"
    print(json.dumps(score(args), allow_nan=False))


if __name__ == "__main__":
    main()
