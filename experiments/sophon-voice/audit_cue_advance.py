"""Relate independently timed words to stock Talker cursor and emission clocks."""

from argparse import ArgumentParser
from pathlib import Path
from unicodedata import category

import numpy as np
import soundfile
from tokenizers import Tokenizer

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, words, write_json
from confirm_four_affect_strength import clock_transcripts
from prepare_talker_codec_alignment import emitted_codes
from training_suite.sophon_speech import MARKUP


def stage(root, capture, pin):
    stock = read_pinned(capture / "summary.json", pin)
    if stock["completed"] != stock["replay_exact"] or stock["planned"] != stock["completed"]:
        raise ValueError("Require exact native replay for every registered take")
    entries = []
    for row in stock["rows"]:
        name = row["id"]
        if Path(name).name != name or name in (".", ".."):
            raise ValueError("Invalid capture identifier")
        path = capture / f"{name}-replay.wav"
        if digest(path) != row["waveform_sha256"] or row["replay_sha256"] != row["waveform_sha256"]:
            raise ValueError(f"Original replay or source waveform changed for {name}")
        relative = f"audio/{name}.wav"
        (root / relative).hardlink_to(path)
        entries.append({"id": name, "text": " ".join(MARKUP.sub("", row["tagged_text"]).split()), "file": relative,
                        "waveform_sha256": row["waveform_sha256"], "language": row["language"],
                        "samples": row["replay_samples"], "max_arrival_gap_ms": None})
    write_json(root / "whisper-input.json", {"capture_sha256": pin, "cases": entries})
    write_json(root / "ctc-input.json", {"capture_sha256": pin, "review": [
        {"parent": row["id"], "speaker": "pinned-clone", "review_stratum": "paired-cue-advance", "annotation": row["text"],
         "playback": {"file": row["file"], "sha256": row["waveform_sha256"]}} for row in entries
    ]})


def phase(tokenizer, token, marker, eos):
    if token == eos:
        return "end_of_input"
    if token == marker:
        return "cue"
    text = tokenizer.decode([token], skip_special_tokens=False).strip()
    if text and all(category(character).startswith("P") for character in text):
        return "punctuation"
    return "other_text"


def audit_take(row, clip, path, tokenizer, marker, a, b):
    clock = row["text_alignment"]
    cursors, tokens = clock["pre_step_cursors"], clock["token_ids"]
    if (not cursors or not tokens or min(cursors) < 0 or max(cursors) >= len(tokens)
            or tokenizer.id_to_token(tokens[-1]) != "<|im_end|>"):
        raise ValueError(f"The original decoder cursor layout changed for {row['id']}")
    edges = np.array([emitted_codes(frame) * 960 for frame in range(len(cursors) + 1)])
    samples, rate = soundfile.read(path, dtype="float32")
    if samples.ndim != 1 or rate != 24000 or len(samples) != edges[-1] or digest(path) != clip["waveform_sha256"]:
        raise ValueError("Replay PCM and the pinned decoder clock must match")
    phases = [phase(tokenizer, tokens[cursor], marker, tokens[-1]) for cursor in cursors]
    by_phase = {label: round(float(np.sum(np.diff(edges)[np.array(phases) == label])) / rate, 3)
                for label in dict.fromkeys(phases)}
    regions = [{"token_index": cursor, "start_s": edges[index] / rate, "end_s": edges[index + 1] / rate}
               for index, cursor in enumerate(cursors) if tokens[cursor] == marker]
    intervals = supported_words(clip["text"], a, b)
    last = intervals.get(len(words(clip["text"])) - 1)
    tail = None
    if last and intervals.get(0):
        start = round(intervals[0]["start_s"] * rate)
        end = round(last["end_s"] * rate)
        rms_reference = np.mean(samples[start:end] ** 2)
        offset = min(len(samples), round((max(last["ctc"]["end_s"], last["whisper"][1]) + .25) * rate))
        count = (len(samples) - offset) // 480
        frames = samples[offset:offset + count * 480].reshape(count, 480)
        levels = (frames ** 2).mean(axis=1)
        active = levels > rms_reference * 10 ** (-25 / 10)
        centers = offset + np.arange(count) * 480 + 240
        production = np.searchsorted(edges[1:], centers, side="right")
        labels = np.asarray(phases)[production]
        tail = {"word_end_s": max(last["ctc"]["end_s"], last["whisper"][1]), "active_s": .02 * np.count_nonzero(active),
                "active_by_phase_s": {label: .02 * np.count_nonzero(active & (labels == label)) for label in by_phase}}
    return {"id": row["id"], "duration_s": len(samples) / rate, "cursor_duration_s": by_phase,
            "cue_emission_windows": regions, "post_word": tail}


def score(args):
    signature = read_pinned(args.capture / "summary.json", args.capture_sha256)
    ctc, whisper, catalog, ctc_inputs = (read_pinned(path, digest(path)) for path in (
        args.root / "ctc/summary.json", args.root / "whisper.json", args.root / "whisper-input.json", args.root / "ctc-input.json"))
    if (catalog["capture_sha256"] != args.capture_sha256 or ctc_inputs["capture_sha256"] != args.capture_sha256
            or ctc["input_sha256"] != digest(args.root / "ctc-input.json") or ctc["aligner_sha256"] != args.aligner_sha256
            or whisper["catalog_sha256"] != digest(args.root / "whisper-input.json") or whisper["asr_model_sha256"] != args.asr_sha256
            or ctc["device"] != "cpu" or whisper["device"] != "cpu" or whisper["temperature_fallback"]):
        raise ValueError("Both frozen CPU word clocks must bind the complete native replay catalog")
    # The Whisper auditor canonicalizes whitespace in its reference field.
    takes = {row["id"]: {**row, "text": " ".join(row["text"].split())} for row in catalog["cases"]}
    for clock, receipt in (("ctc", ctc), ("whisper", whisper)):
        clock_transcripts(receipt, takes, clock)
    a, b = {row["parent"]: row for row in ctc["rows"]}, {row["id"]: row for row in whisper["rows"]}
    if digest(args.tokenizer) != args.tokenizer_sha256:
        raise ValueError("Wrong token mapping for the native trace")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    rows = [audit_take(row, takes[row["id"]], args.root / takes[row["id"]]["file"], tokenizer, args.cue_token,
                       a[row["id"]], b[row["id"]]) for row in signature["rows"]]
    write_json(args.root / "cue-advance.json", {
        "scope": "Original Talker emission clock and paired CPU word timings. Cursor phase describes the emitted frame associated with each window.",
        "sources": {"capture": args.capture_sha256, "ctc": digest(args.root / "ctc/summary.json"),
                    "whisper": digest(args.root / "whisper.json"), "tokenizer": args.tokenizer_sha256},
        "post_word_qualified": sum(row["post_word"] is not None for row in rows), "rows": rows,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("stage", "score"):
        command = commands.add_parser(action)
        for name in ("capture", "root"):
            command.add_argument(f"--{name}", type=Path, required=True)
        command.add_argument("--capture-sha256", required=True)
        if action == "score":
            command.add_argument("--tokenizer", type=Path, required=True)
            for name in ("tokenizer-sha256", "aligner-sha256", "asr-sha256"):
                command.add_argument(f"--{name}", required=True)
            command.add_argument("--cue-token", type=int, required=True)
    args = parser.parse_args()
    if args.action == "stage":
        args.root.mkdir(mode=0o700)
        (args.root / "audio").mkdir()
        stage(args.root, args.capture, args.capture_sha256)
    else:
        score(args)
