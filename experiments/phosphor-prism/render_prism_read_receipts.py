"""Render fixture queries with the original Talker and independently screen the words."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import re
import shutil
import wave

from training_suite.datasets.sophon_tool_trajectories import sha256
from training_suite.evals.transcription import word_error_rate
from training_suite.sophon_speech import SophonSpeech, render_sophon_pcm16


def render(args):
    args.output.mkdir(mode=0o700)
    source = args.data.read_bytes()
    worker = SophonSpeech(args.worker)
    recordings = {}
    waveform_hashes = set()
    voice = sha256(args.voice_file.read_bytes())
    previous, screen, inherited = None, None, {}
    if args.repair:
        prior, fidelity = args.repair
        previous, screen = (json.loads(path.read_text()) for path in (prior, fidelity))
        if (previous["source_sha256"] != sha256(source)
                or screen["renders_sha256"] != sha256(prior.read_bytes())):
            raise ValueError("repair sources differ from the original fixture input")
    elif args.extend:
        old_data, prior = args.extend
        recorded_source = old_data.read_bytes()
        previous = json.loads(prior.read_text())
        if previous["source_sha256"] != sha256(recorded_source):
            raise ValueError("previous renders do not match the earlier fixture input")
        inherited = {row["id"]: row for row in json.loads(recorded_source)["rows"]}
    for case in json.loads(source)["rows"]:
        name = case["id"]
        output = args.output / f"{case['id']}.wav"
        provenance = {"voice_sha256": voice}
        if name in inherited and inherited[name] != case:
            raise ValueError(f"an existing fixture changed during extension: {name}")
        carry = name in inherited or (screen is not None and (case["split"] != args.repair_split
                                      or screen["outcomes"][name]["number_normalized_word_error_rate"] == 0))
        if carry:
            recorded = previous["recordings"][name]
            original = prior.parent / recorded["waveform"]
            if sha256(original.read_bytes()) != recorded["waveform_sha256"]:
                raise ValueError(f"previous waveform changed for {name}")
            shutil.copyfile(original, output)
            provenance["voice_sha256"] = recorded.get("voice_sha256", previous["voice_sha256"])
        else:
            pcm = render_sophon_pcm16(worker, case["request"], "en", sample_rate=16_000)
            if not pcm or len(pcm) % 2:
                raise ValueError(f"missing native Talker PCM for {name}")
            with wave.open(str(output), "wb") as stream:
                stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                stream.writeframes(pcm)
            if screen is not None:
                provenance["previous_waveform_sha256"] = previous["recordings"][name]["waveform_sha256"]
        digest = sha256(output.read_bytes())
        if digest in waveform_hashes:
            raise ValueError("duplicate fixture waveform")
        waveform_hashes.add(digest)
        recordings[name] = {"waveform": output.name, "waveform_sha256": digest, **provenance}
    manifest = {"source_sha256": sha256(source), "voice_sha256": voice,
                "recordings": recordings}
    (args.output / "renders.json").write_text(json.dumps(manifest, indent=2) + "\n")


def screen(args):
    # This independent CPU ASR is an evaluation process, not part of Prism.
    from faster_whisper import WhisperModel
    from num2words import num2words
    import numpy as np

    source = args.data.read_bytes()
    rendered = json.loads(args.renders.read_text())
    if sha256(source) != rendered["source_sha256"]:
        raise ValueError("fixture source differs from the render manifest")
    with (args.model / "model.bin").open("rb") as file:
        asr_hash = file_digest(file, "sha256").hexdigest()
    previous = None
    if args.prior_screen:
        previous = json.loads(args.prior_screen.read_text())
        if (previous["source_sha256"] != sha256(source) or previous["renders_sha256"] != sha256(args.renders.read_bytes())
                or previous["model_sha256"] != asr_hash):
            raise ValueError("the cached transcription screen has different provenance")
    model = None if previous else WhisperModel(str(args.model), device="cpu", compute_type="int8", cpu_threads=3, local_files_only=True)

    def normalize_numbers(text):
        return re.sub(r"\b[0-9]{1,2}\b", lambda match: num2words(int(match[0])), text)

    outcomes, counts = {}, Counter()
    for row in json.loads(source)["rows"]:
        name = row["id"]
        recording = rendered["recordings"][name]
        path = args.renders.parent / recording["waveform"]
        digest = sha256(path.read_bytes())
        if digest != recording["waveform_sha256"]:
            raise ValueError(f"the screened waveform changed for {name}")
        if previous:
            cached = previous["outcomes"][name]
            if cached["waveform_sha256"] != digest:
                raise ValueError(f"cached ASR waveform changed for {name}")
            observed = cached["transcript"]
        else:
            with wave.open(str(path), "rb") as stream:
                if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, 16000):
                    raise ValueError(f"expected original mono 16 kHz PCM16 for {name}")
                audio = np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(np.float32) / 32768
            segments, _ = model.transcribe(audio, language="en", beam_size=5, condition_on_previous_text=False)
            observed = " ".join(segment.text.strip() for segment in segments)
        wer = word_error_rate(row["request"], observed)
        # Digit spelling does not change which operand was said.
        normalized = word_error_rate(normalize_numbers(row["request"]), normalize_numbers(observed))
        outcomes[name] = {"waveform_sha256": digest, "transcript": observed, "word_error_rate": wer,
                          "number_normalized_word_error_rate": normalized}
        counts[f"{row['split']}_attempted"] += 1
        counts[f"{row['split']}_exact"] += int(normalized == 0)
        print(json.dumps({"id": name, "done": len(outcomes), "total": len(rendered["recordings"]),
                          "passed": normalized == 0}), flush=True)
    with args.output.open("x") as stream:
        json.dump({"source_sha256": sha256(source), "renders_sha256": sha256(args.renders.read_bytes()),
                   "model_sha256": asr_hash, "normalization": "both_reference_and_hypothesis",
                   "cached_recognitions": len(outcomes) if previous else 0,
                   "counts": counts, "outcomes": outcomes}, stream, indent=2)
        stream.write("\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    generate = commands.add_parser("render")
    generate.add_argument("--worker", required=True)
    inspect = commands.add_parser("screen")
    for argument in ("data", "output"):
        generate.add_argument(f"--{argument}", required=True, type=Path)
        inspect.add_argument(f"--{argument}", required=True, type=Path)
    generate.add_argument("--voice-file", required=True, type=Path)
    reuse = generate.add_mutually_exclusive_group()
    reuse.add_argument("--repair", nargs=2, type=Path, metavar=("PREVIOUS_RENDERS", "LEXICAL_SCREEN"))
    reuse.add_argument("--extend", nargs=2, type=Path, metavar=("PREVIOUS_DATA", "PREVIOUS_RENDERS"))
    generate.add_argument("--repair-split", choices=("train", "validation", "holdout"), default="validation")
    inspect.add_argument("--renders", required=True, type=Path)
    inspect.add_argument("--prior-screen", type=Path)
    inspect.add_argument("--model", required=True, type=Path)
    options = cli.parse_args()
    {"render": render, "screen": screen}[options.action](options)
