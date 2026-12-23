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


def normalize_numbers(value):
    from num2words import num2words

    return re.sub(r"\b[0-9]{1,2}\b", lambda match: num2words(int(match[0])), value)


def canonical_identifier_words(value):
    """Preserve literal identifiers across spoken punctuation and ASR notation."""
    value = value.casefold()
    value = re.sub(r"\b([\w+-]+)\s+dot\s+((?:[a-z]\b\s+){1,7}[a-z]\b|[a-z0-9]+\b)",
                   lambda match: match[1] + "." + ("json" if match[2] == "jason" else "".join(match[2].split())), value)
    value = re.sub(r"\b([\w.+-]+)\s+at\s+([\w-]+(?:\.[\w-]+)+)\b", r"\1@\2", value)
    digits = dict(zip(("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"), "0123456789"))
    digit_word = "(?:" + "|".join(digits) + ")"
    return re.sub(r"\b" + digit_word + r"(?:\s+" + digit_word + r"){2,}\b",
                  lambda match: "".join(digits[word] for word in match[0].split()), value)


def identifier_equivalent(reference, hypothesis):
    from training_suite.evals.transcription import word_error_rate

    expected, observed = (canonical_identifier_words(value) for value in (reference, hypothesis))
    pattern = r"(?<![\w@])(?:[\w.+-]+@[\w.-]+\.[a-z]{2,}|[\w+-]+(?:\.[a-z0-9_+-]+)+|[0-9]{3,})(?![\w@])"
    identifiers = re.findall(pattern, expected)
    return bool(identifiers and identifiers == re.findall(pattern, observed)
                and word_error_rate(normalize_numbers(expected), normalize_numbers(observed)) == 0)


def waveform_samples(path):
    import numpy as np

    with wave.open(str(path), "rb") as stream:
        if stream.getparams()[:3] != (1, 2, 16000):
            raise ValueError(f"invalid lexical-screen waveform: {path.name}")
        pcm = stream.readframes(stream.getnframes())
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768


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
    prior_rows, prior_outcomes = {}, {}
    prior_identity = None
    if args.prior_screen:
        prior = json.loads(args.prior_screen.read_text())
        if (prior["source_sha256"] != digest(args.prior_registration)
                or prior["renders_sha256"] != digest(args.prior_renders)
                or prior["model_sha256"] != settings["model_sha256"]):
            raise ValueError("cached recognition source or recognizer differs")
        prior_rows = {row["id"]: row for row in json.loads(args.prior_registration.read_text())["rows"]
                      if row["split"] == "train" and row["decision"] == "task"}
        prior_outcomes = prior["outcomes"]
        prior_identity = digest(args.prior_screen)
    model = None

    counts = Counter()
    for row in rows:
        name = row["id"]
        recording = rendered["recordings"][name]
        path = render_path.parent / recording["waveform"]
        identity = digest(path)
        if identity != recording["waveform_sha256"]:
            raise ValueError(f"rendered waveform changed: {name}")
        cached = prior_outcomes.get(name, {})
        if (name in prior_rows and prior_rows[name]["request"] == row["request"]
                and cached.get("waveform_sha256") == identity):
            observed = cached["transcript"]
            outcomes[name] = {"waveform_sha256": identity, "transcript": observed,
                              "word_error_rate": cached["word_error_rate"],
                              "number_normalized_word_error_rate": word_error_rate(normalize_numbers(row["request"]), normalize_numbers(observed)),
                              "cached_screen_sha256": prior_identity}
            counts["reused_prior_recognition"] += 1
        elif name in outcomes:
            if outcomes[name]["waveform_sha256"] != identity:
                raise ValueError(f"cached recognition waveform changed: {name}")
            counts["reused_current_recognition"] += 1
        else:
            # The renderer writes exact 16 kHz mono PCM. Give the recognizer
            # that same waveform directly, avoiding a needless container decode.
            samples = waveform_samples(path)
            if model is None:
                model = WhisperModel(str(args.model), device="cpu", compute_type="int8", cpu_threads=3, local_files_only=True)
            segments, _ = model.transcribe(samples, language="en", beam_size=5, condition_on_previous_text=False)
            observed = " ".join(segment.text.strip() for segment in segments)
            outcomes[name] = {"waveform_sha256": identity, "transcript": observed,
                              "word_error_rate": word_error_rate(row["request"], observed),
                              "number_normalized_word_error_rate": word_error_rate(normalize_numbers(row["request"]), normalize_numbers(observed))}
            counts["new_recognitions"] += 1
        write_json(progress, {"settings": settings, "outcomes": outcomes})
        counts["train_attempted"] += 1
        counts["train_exact"] += int(outcomes[name]["number_normalized_word_error_rate"] == 0)
        print(json.dumps({"id": name, "done": counts["train_attempted"], "total": len(rows),
                          "passed": outcomes[name]["number_normalized_word_error_rate"] == 0}), flush=True)
    write_json(args.output / "lexical-screen.json", {**settings, "counts": dict(counts), "outcomes": outcomes})


def verify_identifiers(args, rows):
    from faster_whisper import WhisperModel

    render_path = args.output / "recordings/renders.json"
    screen_path = args.output / "lexical-screen.json"
    rendered, first = (json.loads(path.read_text()) for path in (render_path, screen_path))
    identity = {"source_sha256": digest(args.registration), "renders_sha256": digest(render_path),
                "first_screen_sha256": digest(screen_path), "first_model_sha256": first["model_sha256"],
                "second_model_sha256": digest(args.model / "model.bin")}
    if (first["source_sha256"] != identity["source_sha256"] or first["renders_sha256"] != identity["renders_sha256"]
            or identity["second_model_sha256"] != args.model_sha256
            or identity["second_model_sha256"] == identity["first_model_sha256"]):
        raise ValueError("identifier verification requires the original receipt and a distinct pinned recognizer")
    eligible = [row for row in rows if first["outcomes"][row["id"]]["number_normalized_word_error_rate"] != 0
                and identifier_equivalent(row["request"], first["outcomes"][row["id"]]["transcript"])]
    progress = args.output / "identifier-progress.json"
    prior = json.loads(progress.read_text()) if progress.exists() else {**identity, "outcomes": {}}
    if any(prior[key] != value for key, value in identity.items()):
        raise ValueError("identifier verifier resume sources changed")
    outcomes = prior["outcomes"]
    model = None
    for index, row in enumerate(eligible, 1):
        name = row["id"]
        recording = rendered["recordings"][name]
        path = render_path.parent / recording["waveform"]
        waveform_hash = digest(path)
        if waveform_hash != recording["waveform_sha256"] or waveform_hash != first["outcomes"][name]["waveform_sha256"]:
            raise ValueError(f"identifier verification waveform changed: {name}")
        if name not in outcomes:
            if model is None:
                model = WhisperModel(str(args.model), device="cpu", compute_type="int8", cpu_threads=3, local_files_only=True)
            segments, _ = model.transcribe(waveform_samples(path), language="en", beam_size=5, condition_on_previous_text=False)
            observed = " ".join(segment.text.strip() for segment in segments)
            outcomes[name] = {"waveform_sha256": waveform_hash, "transcript": observed,
                              "equivalent": identifier_equivalent(row["request"], observed)}
            write_json(progress, {**identity, "outcomes": outcomes})
        elif outcomes[name]["waveform_sha256"] != waveform_hash:
            raise ValueError(f"cached identifier verification waveform changed: {name}")
        else:
            outcomes[name]["equivalent"] = identifier_equivalent(row["request"], outcomes[name]["transcript"])
        print(json.dumps({"id": name, "done": index, "total": len(eligible), "passed": outcomes[name]["equivalent"]}), flush=True)
    write_json(progress, {**identity, "outcomes": outcomes})
    write_json(args.output / "identifier-admission.json", {**identity, "outcomes": outcomes,
               "admitted": [row["id"] for row in eligible if outcomes[row["id"]]["equivalent"]]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    generate = commands.add_parser("render")
    recognize = commands.add_parser("screen")
    identifiers = commands.add_parser("verify-identifiers")
    for command in (generate, recognize, identifiers):
        command.add_argument("--registration", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
    generate.add_argument("--worker", required=True)
    generate.add_argument("--voice-file", required=True, type=Path)
    generate.add_argument("--talker-source", required=True, type=Path)
    for command in (recognize, identifiers):
        command.add_argument("--model", required=True, type=Path)
        command.add_argument("--model-sha256", required=True)
    recognize.add_argument("--prior-screen", type=Path)
    recognize.add_argument("--prior-registration", type=Path)
    recognize.add_argument("--prior-renders", type=Path)
    args = parser.parse_args()
    if args.action == "screen" and any((args.prior_screen, args.prior_registration, args.prior_renders)) and not all((
            args.prior_screen, args.prior_registration, args.prior_renders)):
        parser.error("cached recognition requires the prior screen, registration and render manifest")
    {"render": render, "screen": screen, "verify-identifiers": verify_identifiers}[args.action](args, registered_rows(args.registration))


if __name__ == "__main__":
    main()
