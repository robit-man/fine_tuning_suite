"""Repair training-only spoken task recordings with pinned Sophon and independent ASR."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import wave


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def registered_rows(registration):
    rows = json.loads(registration.read_text())["rows"]
    for row in rows:
        if row["split"] != "train" or row["decision"] != "task":
            raise ValueError("repair requires training-only task supervision")
        receipt = Path(row["source_receipt"])
        if digest(receipt) != row["source_receipt_sha256"] or not json.loads(receipt.read_text())["outcome"]["passed"]:
            raise ValueError(f"native task receipt changed or failed: {row['id']}")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("duplicate registered task IDs")
    return rows


def render(args, rows):
    from training_suite.sophon_speech import SophonSpeech, render_sophon_pcm16

    root = args.output / "recordings"
    root.mkdir(parents=True, exist_ok=True)
    source = {"source_sha256": digest(args.registration), "voice_sha256": digest(args.voice_file),
              "talker_source_sha256": digest(args.talker_source)}
    run = root / "source.json"
    if run.exists() and json.loads(run.read_text()) != source:
        raise ValueError("resume would change the registered corpus source")
    write_json(run, source)
    worker = SophonSpeech(args.worker)
    progress = root / "render-progress.json"
    prior = json.loads(progress.read_text()) if progress.exists() else {**source, "recordings": {}}
    if any(prior[key] != value for key, value in source.items()):
        raise ValueError("resume would change the pinned Talker or conditioning voice")
    recordings = prior["recordings"]
    for row in rows:
        name = row["id"]
        output = root / f"{name}.wav"
        if not output.exists():
            pcm = render_sophon_pcm16(worker, row["request"], "en", sample_rate=16000)
            if not pcm or len(pcm) % 2:
                raise ValueError(f"invalid original Talker PCM: {name}")
            temporary = output.with_suffix(".partial")
            with wave.open(str(temporary), "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                stream.writeframes(pcm)
            temporary.replace(output)
        with wave.open(str(output), "rb") as stream:
            if stream.getparams()[:3] != (1, 2, 16000) or stream.getnframes() == 0:
                raise ValueError(f"invalid resumed source waveform: {name}")
        identity = digest(output)
        if name in recordings and recordings[name]["waveform_sha256"] != identity:
            raise ValueError(f"resumed source waveform changed: {name}")
        recordings[name] = {"waveform": output.name, "waveform_sha256": identity,
                            "voice_sha256": source["voice_sha256"]}
        write_json(progress, {**source, "recordings": recordings})
        print(json.dumps({"id": name, "done": len(recordings), "total": len(rows)}), flush=True)
    write_json(root / "renders.json", {**source, "recordings": recordings})


def screen(args, rows):
    from faster_whisper import WhisperModel
    from num2words import num2words
    from training_suite.evals.transcription import word_error_rate

    render_path = args.output / "recordings/renders.json"
    rendered = json.loads(render_path.read_text())
    if rendered["source_sha256"] != digest(args.registration):
        raise ValueError("registration differs from completed render manifest")
    settings = {"source_sha256": digest(args.registration), "renders_sha256": digest(render_path),
                "model_sha256": digest(args.model / "model.bin"), "language": "en", "beam_size": 5,
                "condition_on_previous_text": False, "device": "cpu", "compute_type": "int8"}
    if settings["model_sha256"] != args.model_sha256:
        raise ValueError("recognizer differs from pinned lexical screen")
    progress = args.output / "screen-progress.json"
    previous = json.loads(progress.read_text()) if progress.exists() else {"settings": settings, "outcomes": {}}
    if previous["settings"] != settings:
        raise ValueError("recognizer resume configuration changed")
    outcomes = previous["outcomes"]
    model = WhisperModel(str(args.model), device="cpu", compute_type="int8", cpu_threads=3, local_files_only=True)

    def normalize(value):
        return re.sub(r"\b[0-9]{1,2}\b", lambda match: num2words(int(match[0])), value)

    counts = Counter()
    for row in rows:
        name = row["id"]
        recording = rendered["recordings"][name]
        path = render_path.parent / recording["waveform"]
        identity = digest(path)
        if identity != recording["waveform_sha256"]:
            raise ValueError(f"rendered waveform changed: {name}")
        if name in outcomes:
            if outcomes[name]["waveform_sha256"] != identity:
                raise ValueError(f"cached recognition waveform changed: {name}")
        else:
            segments, _ = model.transcribe(str(path), language="en", beam_size=5, condition_on_previous_text=False)
            observed = " ".join(segment.text.strip() for segment in segments)
            outcomes[name] = {"waveform_sha256": identity, "transcript": observed,
                              "word_error_rate": word_error_rate(row["request"], observed),
                              "number_normalized_word_error_rate": word_error_rate(normalize(row["request"]), normalize(observed))}
            write_json(progress, {"settings": settings, "outcomes": outcomes})
        counts["train_attempted"] += 1
        counts["train_exact"] += int(outcomes[name]["number_normalized_word_error_rate"] == 0)
        print(json.dumps({"id": name, "done": counts["train_attempted"], "total": len(rows),
                          "passed": outcomes[name]["number_normalized_word_error_rate"] == 0}), flush=True)
    write_json(args.output / "lexical-screen.json", {**settings, "counts": dict(counts), "outcomes": outcomes})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    generate = commands.add_parser("render")
    recognize = commands.add_parser("screen")
    for command in (generate, recognize):
        command.add_argument("--registration", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
    generate.add_argument("--worker", required=True)
    generate.add_argument("--voice-file", required=True, type=Path)
    generate.add_argument("--talker-source", required=True, type=Path)
    recognize.add_argument("--model", required=True, type=Path)
    recognize.add_argument("--model-sha256", required=True)
    args = parser.parse_args()
    {"render": render, "screen": screen}[args.action](args, registered_rows(args.registration))


if __name__ == "__main__":
    main()
