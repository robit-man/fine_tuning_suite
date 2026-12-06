"""Render fixture queries with the original Talker and independently screen the words."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import re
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
    for case in json.loads(source)["rows"]:
        output = args.output / f"{case['id']}.wav"
        pcm = render_sophon_pcm16(worker, case["request"], "en", sample_rate=16_000)
        if not pcm or len(pcm) % 2:
            raise ValueError(f"missing native Talker PCM for {case['id']}")
        with wave.open(str(output), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            stream.writeframes(pcm)
        digest = sha256(output.read_bytes())
        if digest in waveform_hashes:
            raise ValueError("duplicate fixture waveform")
        waveform_hashes.add(digest)
        recordings[case["id"]] = {"waveform": output.name, "waveform_sha256": digest}
    manifest = {"source_sha256": sha256(source), "voice_sha256": sha256(args.voice_file.read_bytes()),
                "recordings": recordings}
    (args.output / "renders.json").write_text(json.dumps(manifest, indent=2) + "\n")


def screen(args):
    # This independent CPU ASR is an evaluation process, not part of Prism.
    from faster_whisper import WhisperModel
    from num2words import num2words

    source = args.data.read_bytes()
    rendered = json.loads(args.renders.read_text())
    if sha256(source) != rendered["source_sha256"]:
        raise ValueError("fixture source differs from the render manifest")
    model = WhisperModel(str(args.model), device="cpu", compute_type="int8", cpu_threads=3, local_files_only=True)
    outcomes, counts = {}, Counter()
    for row in json.loads(source)["rows"]:
        name = row["id"]
        recording = rendered["recordings"][name]
        path = args.renders.parent / recording["waveform"]
        digest = sha256(path.read_bytes())
        if digest != recording["waveform_sha256"]:
            raise ValueError(f"the screened waveform changed for {name}")
        segments, _ = model.transcribe(str(path), language="en", beam_size=5, condition_on_previous_text=False)
        observed = " ".join(segment.text.strip() for segment in segments)
        wer = word_error_rate(row["request"], observed)
        # Digit spelling does not change which operand was said.
        normalized = word_error_rate(row["request"], re.sub(r"\b[0-9]{1,2}\b",
                                                           lambda match: num2words(int(match[0])), observed))
        outcomes[name] = {"waveform_sha256": digest, "transcript": observed, "word_error_rate": wer,
                          "number_normalized_word_error_rate": normalized}
        counts[f"{row['split']}_attempted"] += 1
        counts[f"{row['split']}_exact"] += int(normalized == 0)
    with (args.model / "model.bin").open("rb") as file:
        asr_hash = file_digest(file, "sha256").hexdigest()
    with args.output.open("x") as stream:
        json.dump({"source_sha256": sha256(source), "renders_sha256": sha256(args.renders.read_bytes()),
                   "model_sha256": asr_hash, "counts": counts, "outcomes": outcomes}, stream, indent=2)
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
    inspect.add_argument("--renders", required=True, type=Path)
    inspect.add_argument("--model", required=True, type=Path)
    options = cli.parse_args()
    {"render": render, "screen": screen}[options.action](options)
