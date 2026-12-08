"""Verify recognized words against the captured per-turn Prism speaker recordings."""

import argparse
from array import array
import json
from pathlib import Path
import sys
import unicodedata
import wave

from replay_prism_visual_history import MONITOR_PEAK_FLOOR, digest, write_json
from training_suite.sophon_speech import SAMPLE_RATE


WINDOW_ACTIVITY_PCM16 = 4
WINDOW_PADDING_SAMPLES = SAMPLE_RATE // 4


def turns(root, panel):
    for episode in panel["episodes"]:
        name = episode["id"]
        directory = root / name
        cases = json.loads((directory / "cases.json").read_text())
        for index, (case, expected) in enumerate(zip(cases, episode["expected"], strict=True), 1):
            if case["turn"] != index or case["expected"] != expected:
                raise ValueError(f"recorded turn does not match the frozen panel: {name}/{index}")
            yield name, index, case


def capture_pcm(path, capture):
    if path.name != capture["path"] or digest(path) != capture["sha256"]:
        raise ValueError(f"speaker recording changed: {path}")
    with wave.open(str(path)) as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate(), source.getnframes()) != (
                1, 2, SAMPLE_RATE, capture["samples"]):
            raise ValueError(f"unexpected speaker PCM contract: {path}")
        return source.readframes(source.getnframes())


def activity_window(pcm):
    samples = array("h", pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    leading = next((index for index, sample in enumerate(samples) if abs(sample) > WINDOW_ACTIVITY_PCM16), None)
    if leading is None:
        raise ValueError("no active samples in the recorded speaker PCM")
    trailing = next(index for index, sample in enumerate(reversed(samples)) if abs(sample) > WINDOW_ACTIVITY_PCM16)
    return max(0, leading - WINDOW_PADDING_SAMPLES), min(len(samples), len(samples) - trailing + WINDOW_PADDING_SAMPLES)


def window_data(pcm, output):
    start, end = activity_window(pcm)
    with output.open("xb") as file, wave.open(file, "wb") as wav:
        wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        wav.writeframes(pcm[start * 2:end * 2])
    return {"start_sample": start, "end_sample": end}


def stage(root, panel, output, *, window=False):
    window_dir = root / f"{output.stem}-audio"
    if window:
        window_dir.mkdir(mode=0o700)
    cases = []
    for name, index, case in turns(root, panel):
        speaker = case["speaker_capture"]
        if speaker is None or speaker["peak_pcm16"] < MONITOR_PEAK_FLOOR:
            continue
        audio = root / name / f"speaker-{index}.wav"
        pcm = capture_pcm(audio, speaker)
        record = {"id": f"{name}-{index}", "file": str(audio.relative_to(root)), "waveform_sha256": speaker["sha256"],
                  "text": " ".join(case["expected"]), "samples": speaker["samples"], "sample_rate_hz": SAMPLE_RATE,
                  "max_arrival_gap_ms": None}
        if window:
            cropped = window_dir / f"{name}-{index}.wav"
            bounds = window_data(pcm, cropped)
            record.update(file=str(cropped.relative_to(root)), waveform_sha256=digest(cropped),
                          samples=bounds["end_sample"] - bounds["start_sample"],
                          window={**bounds, "source_sha256": speaker["sha256"]})
        cases.append(record)
    catalog = {"cases": cases}
    if window:
        catalog.update(input_scope="activity_window", activity_pcm16=WINDOW_ACTIVITY_PCM16,
                       padding_samples=WINDOW_PADDING_SAMPLES)
    write_json(output, catalog)


def spoken_words(text):
    return "".join(" " if unicodedata.category(character).startswith("P") else character
                   for character in text.casefold()).split()


def verified_window(root, name, index, speaker, item):
    if not speaker or speaker["sha256"] != item["window"]["source_sha256"]:
        raise ValueError(f"activity window has the wrong source capture: {name}/{index}")
    original = capture_pcm(root / name / f"speaker-{index}.wav", speaker)
    start, end = activity_window(original)
    derived = (root / item["file"]).resolve()
    if not derived.is_relative_to(root.resolve()) or (start, end) != (
            item["window"]["start_sample"], item["window"]["end_sample"]):
        raise ValueError(f"activity window does not match the source bounds: {name}/{index}")
    cropped = capture_pcm(derived, {"path": f"{name}-{index}.wav", "sha256": item["waveform_sha256"],
                                    "samples": end - start})
    if cropped != original[start * 2:end * 2]:
        raise ValueError(f"activity window changed the speaker PCM: {name}/{index}")


def score(root, panel, recognized, catalog_sha256, *, window_catalog=None):
    if recognized["catalog_sha256"] != catalog_sha256:
        raise ValueError("recognizer processed a different speaker inventory")
    windows = {}
    if window_catalog is not None:
        if (window_catalog["input_scope"], window_catalog["activity_pcm16"], window_catalog["padding_samples"]) != (
                "activity_window", WINDOW_ACTIVITY_PCM16, WINDOW_PADDING_SAMPLES):
            raise ValueError("the catalog uses different activity window thresholds")
        windows = {item["id"]: item for item in window_catalog["cases"]}
        if len(windows) != len(window_catalog["cases"]):
            raise ValueError("duplicate activity window")
    heard = {}
    for row in recognized["rows"]:
        if row["id"] in heard:
            raise ValueError(f"duplicate speaker recognition: {row['id']}")
        heard[row["id"]] = row
    rows = []
    for name, index, case in turns(root, panel):
        case_id = f"{name}-{index}"
        speaker = case["speaker_capture"]
        heard_row = heard.pop(case_id, None)
        transcript = heard_row["transcript"] if heard_row else None
        item = windows.pop(case_id, None)
        if item is not None:
            verified_window(root, name, index, speaker, item)
        if window_catalog is not None and speaker and speaker["peak_pcm16"] >= MONITOR_PEAK_FLOOR and item is None:
            raise ValueError(f"activity window is missing for audible speaker capture: {name}/{index}")
        if heard_row and window_catalog is not None and (item is None or heard_row["input_sha256"] != item["waveform_sha256"]):
            raise ValueError(f"recognition does not match the activity window: {name}/{index}")
        if heard_row and window_catalog is None and (not speaker or heard_row["input_sha256"] != speaker["sha256"]
                                                   or heard_row["input_sha256"] != digest(root / name / f"speaker-{index}.wav")):
            raise ValueError(f"recognition does not match the speaker capture: {name}/{index}")
        spoken_match = bool(transcript and spoken_words(transcript) == case["expected"])
        rows.append({"episode": name, "turn": index, "expected": case["expected"], "text_reply": case["reply"],
                     "speaker_transcript": transcript, "spoken_exact": spoken_match,
                     "audio_and_turn_passed": spoken_match and case["automated_passed"]})
    if heard or windows:
        raise ValueError("recognizer returned recordings outside the frozen panel")
    result = {"scope": "Independent recognizer of per-turn virtual speaker recordings. Physical audio and human listening are separate.",
              "catalog_sha256": catalog_sha256, "recognizer_model_sha256": recognized["asr_model_sha256"],
              "cases": len(rows), "rows": rows}
    count = sum(row["audio_and_turn_passed"] for row in rows)
    if window_catalog is None:
        result["audio_and_turn_passes"] = count
    else:
        result.update(input_scope="activity_window", diagnostic_audio_and_turn_matches=count)
        for row in rows:
            row["diagnostic_audio_and_turn_match"] = row.pop("audio_and_turn_passed")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("stage", "score"))
    for name in ("replay", "panel", "catalog"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--panel-sha256", required=True)
    parser.add_argument("--recognized", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--activity-window", action="store_true", help="Stage or score a separate near-silence diagnostic")
    args = parser.parse_args()
    if digest(args.panel) != args.panel_sha256:
        parser.error("the registered scene panel changed")
    panel = json.loads(args.panel.read_text())
    if args.mode == "stage":
        if args.catalog.resolve().parent != args.replay.resolve():
            parser.error("stage the recognizer catalog beside the episode directories")
        stage(args.replay, panel, args.catalog, window=args.activity_window)
    else:
        if args.recognized is None or args.out is None:
            parser.error("score requires --recognized and --out")
        catalog = json.loads(args.catalog.read_text())
        if (catalog.get("input_scope") == "activity_window") != args.activity_window:
            parser.error("match --activity-window to the recognizer catalog")
        write_json(args.out, score(args.replay, panel, json.loads(args.recognized.read_text()), digest(args.catalog),
                                   window_catalog=catalog if args.activity_window else None))
