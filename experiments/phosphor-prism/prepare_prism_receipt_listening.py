"""Prepare a blind listening packet from every matched Prism replay attempt."""

import argparse
from array import array
import csv
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from random import Random
from secrets import randbits
import sys
import wave

from tool_intent_panel import load_panel


def read_ledger(path, field):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    index = {row[field]: row for row in rows}
    if len(index) != len(rows):
        raise ValueError(f"duplicate case in {path}")
    return index


def write_mono_pcm(path, pcm, rate):
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        output.writeframes(pcm)


def trim_outer_silence(raw, output):
    with wave.open(BytesIO(raw), "rb") as source:
        if (source.getnchannels(), source.getsampwidth(), source.getframerate()) != (1, 2, 24_000):
            raise ValueError("expected the pinned 24 kHz mono PCM16 speaker format")
        pcm = source.readframes(source.getnframes())
    samples = array("h", pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    begin = next((index for index, value in enumerate(samples) if abs(value) > 8), None)
    if begin is None:
        return None
    end = next(len(samples) - index for index, value in enumerate(reversed(samples)) if abs(value) > 8)
    begin, end = max(0, begin - 6_000), min(len(samples), end + 6_000)
    write_mono_pcm(output, pcm[2 * begin:2 * end], 24_000)
    return {"first_sample": begin, "end_sample_exclusive": end,
            "clip_sha256": sha256(output.read_bytes()).hexdigest()}


def prepare(run, panel_path, inputs, screen, output, seed):
    panel = load_panel(panel_path)
    expected = read_ledger(inputs / "inputs.jsonl", "case")
    manifest = json.loads((inputs / "manifest.json").read_text())
    panel_digest = sha256(panel_path.read_bytes()).hexdigest()
    if set(expected) != set(panel) or manifest["panel_sha256"] != panel_digest:
        raise ValueError("the caller inputs differ from the frozen panel")
    arms = ("parent", "candidate")
    turns = {arm: read_ledger(run / arm / "replay.jsonl", "case") for arm in arms}
    screened = {}
    for line in screen.read_text().splitlines():
        row = json.loads(line)
        key = (row["arm"], row["case"])
        if key in screened:
            raise ValueError(f"duplicate independent screen for {key}")
        screened[key] = row
    if any(set(turns[arm]) != set(panel) for arm in arms) or set(screened) != {
        (arm, case) for arm in arms for case in panel
    }:
        raise ValueError("the matched run or independent screen has missing attempts")

    output.mkdir(mode=0o700)
    listening = output / "listening"
    clips = listening / "audio"
    clips.mkdir(mode=0o700, parents=True)
    random = Random(seed)
    cases = list(panel)
    random.shuffle(cases)
    mappings = {}
    comparisons = []
    for index, case in enumerate(cases, 1):
        pair = f"pair-{index:03}"
        recording = (inputs / f"{case}.pcm").read_bytes()
        input_digest = sha256(recording).hexdigest()
        if (input_digest != expected[case]["sha256"] or len(recording) % 2
                or any(turns[arm][case]["spoken_input_sha256"] != input_digest for arm in arms)):
            raise ValueError(f"caller PCM does not match both recorded attempts: {case}")
        caller_file = f"{pair}-caller.wav"
        write_mono_pcm(clips / caller_file, recording, 16_000)
        sides = {}
        for side, arm in zip(("a", "b"), random.sample(arms, k=2), strict=True):
            item = run / arm / case
            raw = (item / "speaker.wav").read_bytes()
            original_digest = sha256(raw).hexdigest()
            trace = item / "events.jsonl"
            trace_digest = sha256(trace.read_bytes()).hexdigest() if trace.is_file() else None
            independently_screened = screened[arm, case]
            if (independently_screened["speaker_sha256"] != original_digest
                    or independently_screened["events_sha256"] != trace_digest
                    or independently_screened["input_sha256"] != input_digest):
                raise ValueError(f"speaker capture differs from the independent screen: {arm}/{case}")
            candidate_clip = f"{pair}-{side}.wav"
            trimmed = trim_outer_silence(raw, clips / candidate_clip)
            row = turns[arm][case]
            sides[side] = {"arm": arm, "file": candidate_clip if trimmed else None,
                           "capture_sha256": original_digest, "events_sha256": trace_digest,
                           "completed_playback": row["playback_acknowledged"] and row["playback_drained"],
                           **(trimmed or {})}
        mappings[pair] = {"case": case, "input_pcm_sha256": input_digest,
                          "caller_sha256": sha256((clips / caller_file).read_bytes()).hexdigest(), "sides": sides}
        comparisons.append([pair, panel[case].prompt, caller_file, sides["a"]["file"], sides["b"]["file"]])
    with (listening / "ratings.csv").open("x", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(["pair", "intended_caller_request", "caller_clip", "a_reply", "b_reply",
                         "a_words_heard", "b_words_heard", "a_addresses_request", "b_addresses_request",
                         "preferred_a_b_tie_neither", "notes"])
        writer.writerows(row + [""] * 6 for row in comparisons)
    (listening / "instructions.txt").write_text(
        "Listen to the caller clip and both replies in the audio folder at a consistent volume.\n"
        "Transcribe the answer you hear, including numbers or device names where intelligible.\n"
        "Clock and host answers come from separate runs. Record what each reply says so it can be checked "
        "against its own receipt.\n"
        "Mark whether each reply addresses the latest request. Flag an unclear caller clip, unsupported "
        "claims, audible reasoning, or an incomplete reply in notes. A blank reply filename means no "
        "above-threshold speaker segment was captured.\n"
        "Record a preference as a, b, tie, or neither. Save your completed ratings as a separate CSV.\n"
    )
    key = {"scope": "Matched Prism digital speaker captures, outer silence trimmed only",
           "seed": seed, "panel_sha256": panel_digest,
           "independent_screen_sha256": sha256(screen.read_bytes()).hexdigest(), "pairs": mappings}
    (output / "private-key.json").write_text(json.dumps(key, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run", "panel", "inputs", "screen", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    args = parser.parse_args()
    seed = args.seed if args.seed is not None else randbits(64)
    prepare(args.run, args.panel, args.inputs, args.screen, args.out, seed)


if __name__ == "__main__":
    main()
