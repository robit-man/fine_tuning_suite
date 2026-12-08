"""Prepare an arm-blind comparison of final speech from a paired Egg replay."""

from __future__ import annotations

import argparse
from array import array
import csv
import hashlib
import json
from pathlib import Path
from random import Random
import wave


def read_arm(folder):
    rows = {}
    receipt = folder / "rows.jsonl"
    if not receipt.is_file():
        return rows
    for line in receipt.read_text().splitlines():
        row = json.loads(line)
        case = row["case"]
        if Path(case).name != case or case in rows:
            raise ValueError(f"invalid or duplicate expression case {case}")
        path = folder / f"{case}.events.json"
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != row["trace_sha256"]:
            raise ValueError(f"expression trace digest changed: {case}")
        rows[case] = row, json.loads(source)
    return rows


def final_reply_duration(row, events):
    generations = row["committed_generations"]
    if len(generations) != 1 or not row["completed_speaker_reply"]:
        return None
    turn = [event for event in events if event.get("generation") == generations[0]]
    start = next((event for event in turn if event["event"] == "first_non_silent_pcm"), None)
    end = next((event for event in turn if event["event"] == "turn_complete"), None)
    if start is None or end is None or end["monotonic_us"] <= start["monotonic_us"]:
        return None
    return (end["monotonic_us"] - start["monotonic_us"]) / 1_000_000


def crop_final_reply(speaker, digest, duration, output):
    if hashlib.sha256(speaker.read_bytes()).hexdigest() != digest:
        raise ValueError(f"speaker capture digest changed: {speaker}")
    with wave.open(str(speaker), "rb") as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, 16_000):
            raise ValueError(f"unexpected Egg speaker capture format: {speaker}")
        pcm = stream.readframes(stream.getnframes())
    samples = array("h", pcm)
    last = next((index for index in range(len(samples) - 1, -1, -1) if abs(samples[index]) >= 200), None)
    if last is None:
        return None
    begin = max(0, last - round((duration + 0.10) * 16_000))
    end = min(len(samples), last + 1_601)
    with wave.open(str(output), "wb") as stream:
        stream.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        stream.writeframes(pcm[begin * 2:end * 2])
    return {"capture_sha256": digest, "clip_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
            "first_sample": begin, "end_sample_exclusive": end}


def prepare(run, output, seed, candidate="expression-adapter"):
    arms = ("reference", candidate)
    traces = {arm: read_arm(run / arm) for arm in arms}
    panel = json.loads((run / "panel.json").read_text())["cases"]
    fixtures = {item["case"]: item for item in panel}
    if len(fixtures) != len(panel) or any(set(rows) - fixtures.keys() for rows in traces.values()):
        raise ValueError("paired replay does not match the pinned expression panel")
    cases = sorted(fixtures)
    rng = Random(seed)
    rng.shuffle(cases)
    output.mkdir(mode=0o700)
    listening = output / "listening"
    listening.mkdir(mode=0o700)
    key = {"seed": seed, "attempted_case_ids": cases, "paired_clips": {}, "ineligible": {}}
    with (listening / "ratings.csv").open("w", newline="") as stream:
        report = csv.writer(stream)
        report.writerow(["pair", "caller_request", "a_prompt_fidelity_0_to_4", "b_prompt_fidelity_0_to_4",
                         "a_expression_fit_0_to_4", "b_expression_fit_0_to_4", "preferred_a_b_tie_neither",
                         "heard_intermediate_or_truncation", "notes"])
        for index, case in enumerate(cases, 1):
            pair = f"pair-{index:03}"
            if any(case not in traces[arm] for arm in arms):
                key["ineligible"][case] = "paired attempt missing"
                continue
            fixture = fixtures[case]
            if any(traces[arm][case][0][field] != fixture[field] for arm in arms
                   for field in ("pcm_sha256", "prompt", "affect")):
                raise ValueError(f"caller fixture differs between arms: {case}")
            order = rng.sample(arms, len(arms))
            mapping = {}
            for arm, side in zip(order, ("a", "b"), strict=True):
                row, events = traces[arm][case]
                duration = final_reply_duration(row, events)
                if duration is None or not row["speaker"]["captured_audible_pcm"]:
                    break
                filename = f"{pair}-{side}.wav"
                if row["speaker"]["path"] != f"{case}.speaker.wav":
                    raise ValueError(f"speaker capture path differs from the case identifier: {case}")
                captured = run / arm / row["speaker"]["path"]
                artifact = crop_final_reply(captured, row["speaker"]["sha256"], duration, listening / filename)
                if artifact is None:
                    break
                mapping[side] = {"arm": arm, "file": filename, **artifact}
            if len(mapping) != len(arms):
                key["ineligible"][case] = "one or both final replies lack completed audible playback"
                for clip in mapping.values():
                    (listening / clip["file"]).unlink()
                continue
            key["paired_clips"][pair] = {"case": case, "intended_affect": fixture["affect"],
                                        "input_pcm_sha256": fixture["pcm_sha256"], "clips": mapping}
            report.writerow([pair, fixture["prompt"]])
    (listening / "instructions.txt").write_text(
        "Use the same playback level for both clips. Listen with the caller's request in view.\n"
        "Rate prompt fidelity and appropriateness of expression from 0 (failed) to 4 (clear and appropriate). "
        "For expression, a neutral delivery may be the best answer.\n"
        "Record A, B, tie, or neither. Flag any audible reasoning, conflicting answer or truncation.\n"
        "The final replies are clipped from the production sink monitor. Flag any leftover audio at a clip boundary.\n"
        "Submit ratings independently before opening the key.\n"
    )
    (output / "private-key.json").write_text(json.dumps(key, indent=2) + "\n")
    print(json.dumps({"attempted": len(cases), "listening_pairs": len(key["paired_clips"]),
                      "unpaired_or_incomplete": len(key["ineligible"])}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1081)
    parser.add_argument("--candidate", choices=("expression-adapter", "dialogue-guidance"), default="expression-adapter")
    args = parser.parse_args()
    prepare(args.run, args.out, args.seed, args.candidate)


if __name__ == "__main__":
    main()
