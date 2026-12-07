"""Verify recognized words against the captured per-turn Prism speaker recordings."""

import argparse
import json
from pathlib import Path
import unicodedata
import wave

from replay_prism_visual_history import MONITOR_PEAK_FLOOR, digest, write_json
from training_suite.sophon_speech import SAMPLE_RATE


def turns(root, panel):
    for episode in panel["episodes"]:
        name = episode["id"]
        directory = root / name
        cases = json.loads((directory / "cases.json").read_text())
        for index, (case, expected) in enumerate(zip(cases, episode["expected"], strict=True), 1):
            if case["turn"] != index or case["expected"] != expected:
                raise ValueError(f"recorded turn does not match the frozen panel: {name}/{index}")
            yield name, index, case


def stage(root, panel, output):
    cases = []
    for name, index, case in turns(root, panel):
        speaker = case["speaker_capture"]
        if speaker is None or speaker["peak_pcm16"] < MONITOR_PEAK_FLOOR:
            continue
        audio = root / name / f"speaker-{index}.wav"
        if audio.name != speaker["path"] or digest(audio) != speaker["sha256"]:
            raise ValueError(f"speaker recording changed: {name}/{index}")
        with wave.open(str(audio)) as source:
            if (source.getnchannels(), source.getsampwidth(), source.getframerate(), source.getnframes()) != (
                    1, 2, SAMPLE_RATE, speaker["samples"]):
                raise ValueError(f"unexpected speaker PCM contract: {name}/{index}")
        cases.append({"id": f"{name}-{index}", "file": f"{name}/{audio.name}", "waveform_sha256": speaker["sha256"],
                      "text": " ".join(case["expected"]), "samples": speaker["samples"], "sample_rate_hz": SAMPLE_RATE,
                      "max_arrival_gap_ms": None})
    write_json(output, {"cases": cases})


def spoken_words(text):
    return "".join(" " if unicodedata.category(character).startswith("P") else character
                   for character in text.casefold()).split()


def score(root, panel, recognized, catalog_sha256):
    if recognized["catalog_sha256"] != catalog_sha256:
        raise ValueError("recognizer processed a different speaker inventory")
    heard = {}
    for row in recognized["rows"]:
        if row["id"] in heard:
            raise ValueError(f"duplicate speaker recognition: {row['id']}")
        heard[row["id"]] = row
    rows = []
    for name, index, case in turns(root, panel):
        speaker = case["speaker_capture"]
        heard_row = heard.pop(f"{name}-{index}", None)
        transcript = heard_row["transcript"] if heard_row else None
        if heard_row and (not speaker or heard_row["input_sha256"] != speaker["sha256"]
                          or heard_row["input_sha256"] != digest(root / name / f"speaker-{index}.wav")):
            raise ValueError(f"recognition does not match the speaker capture: {name}/{index}")
        spoken_match = bool(transcript and spoken_words(transcript) == case["expected"])
        rows.append({"episode": name, "turn": index, "expected": case["expected"], "text_reply": case["reply"],
                     "speaker_transcript": transcript, "spoken_exact": spoken_match,
                     "audio_and_turn_passed": spoken_match and case["automated_passed"]})
    if heard:
        raise ValueError("recognizer returned recordings outside the frozen panel")
    return {"scope": "Independent recognizer of per-turn virtual speaker recordings. Physical audio and human listening are separate.",
            "catalog_sha256": catalog_sha256, "recognizer_model_sha256": recognized["asr_model_sha256"],
            "cases": len(rows), "audio_and_turn_passes": sum(row["audio_and_turn_passed"] for row in rows), "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("stage", "score"))
    for name in ("replay", "panel", "catalog"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--panel-sha256", required=True)
    parser.add_argument("--recognized", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if digest(args.panel) != args.panel_sha256:
        parser.error("the registered scene panel changed")
    panel = json.loads(args.panel.read_text())
    if args.mode == "stage":
        if args.catalog.resolve().parent != args.replay.resolve():
            parser.error("stage the recognizer catalog beside the episode directories")
        stage(args.replay, panel, args.catalog)
    else:
        if args.recognized is None or args.out is None:
            parser.error("score requires --recognized and --out")
        write_json(args.out, score(args.replay, panel, json.loads(args.recognized.read_text()), digest(args.catalog)))
