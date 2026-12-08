"""Render reviewed tool supervision and supplementary held-out speech with the original Talker."""

from __future__ import annotations

import argparse
from array import array
from collections import Counter
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import wave

from prepare_scripted_audio_tools import TOOLS, replay, source_cases, transcript_key
from render_expression_controls import render
from prism_entity_tool_cases import TOOLS as ENTITY_TOOLS, entity_cases, replay_entity_case
from training_suite.datasets.sophon_tool_trajectories import RECORD_SCHEMA, json_bytes, read_audio, sha256
from training_suite.sophon_speech import SophonSpeech


def render_16khz(worker, text, target):
    original = target.with_suffix(".talker.wav")
    receipt = render(worker, text, original)
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(original),
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(target)], check=True)
    return receipt


def write_nonverbal(case, target):
    frequency = case["tone_hz"]
    length = case["samples"]
    samples = array("h", (round(4200 * math.sin(math.tau * frequency * i / 16000)
                                * min(1, i / 240, (length - 1 - i) / 240))
                          for i in range(length)))
    if sys.byteorder != "little":
        samples.byteswap()
    with wave.open(str(target), "wb") as output:
        output.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        output.writeframes(samples.tobytes())


def read_holdout(path):
    source = json.loads(path.read_text())
    if source["schema"] != "robit.sophon-native-tool-holdout.v1":
        raise ValueError("a pinned native spoken-tool holdout manifest is required")
    for row in source["cases"]:
        if row["wav"] != f"{row['id']}.wav" or sha256((path.parent / row["wav"]).read_bytes()) != row["wav_sha256"]:
            raise ValueError("held-out input audio does not match the frozen manifest")
    return source


def render_training(worker, holdout, out, voice, *, entity_phase=None):
    reserved_requests = {transcript_key(row["utterance"]) for row in holdout["cases"] if row.get("utterance")}
    reserved_hashes = {row["wav_sha256"] for row in holdout["cases"]}
    rows, receipts = [], []
    cases = source_cases() if entity_phase is None else entity_cases(entity_phase)
    tools = TOOLS if entity_phase is None else ENTITY_TOOLS
    replayer = replay if entity_phase is None else replay_entity_case
    for index, case in enumerate(cases):
        if case["request"] and transcript_key(case["request"]) in reserved_requests:
            raise ValueError("the training transcript overlaps the held-out tool cohort")
        messages, targets = replayer(case)
        identity = case["id"] if entity_phase is None else f"entity-{entity_phase}-{index:03d}"
        audio = out / f"{identity}.wav"
        if case["request"]:
            receipts.append(render_16khz(worker, case["request"], audio))
        else:
            write_nonverbal(case, audio)
        digest = sha256(audio.read_bytes())
        if digest in reserved_hashes:
            raise ValueError("the training waveform overlaps an existing recording")
        reserved_hashes.add(digest)
        media = read_audio(out, {"audio_path": audio.name, "audio_sha256": digest})
        rows.append({
            "schema": RECORD_SCHEMA, "id": identity, "group_id": case.get("group_id", identity),
            "split": entity_phase or "train", "task": "audio_conditioned_tool_call", "tools": tools, "messages": messages, "media": [media],
            "supervision": {"assistant_message_indices": targets, "requires_audio": True,
                            "expected_tool_policy": "read_only", "transcript": case["request"] or ""},
            "provenance": {"judged": True, "source_kind": "scripted_sandbox", "behavior": case["behavior"],
                           "synthesis_conditioning_sha256": voice if case["request"] else None,
                           "scenario_sha256": sha256(json_bytes(case)),
                           "recording_fidelity": "pending_independent_review"},
        })
    (out / "trajectories.jsonl").write_bytes(b"".join(json_bytes(row) + b"\n" for row in rows))
    return {"recordings": len(rows), "assistant_targets": sum(len(row["supervision"]["assistant_message_indices"]) for row in rows),
            "groups_by_behavior": dict(Counter(row["provenance"]["behavior"] for row in rows)), "renders": receipts}


def render_holdout(worker, source, source_path, out, voice):
    receipts = []
    end = []
    for row in source["cases"]:
        target = out / row["wav"]
        if row.get("utterance"):
            receipts.append(render_16khz(worker, row["utterance"], target))
        else:
            shutil.copyfile(source_path.parent / row["wav"], target)
        end.append({**row, "wav_sha256": sha256(target.read_bytes())})
    report = {**source, "cases": end, "synthesis": {"engine": "original Sophon 32B E2E Talker",
              "voice_sha256": voice, "input_manifest_sha256": sha256(source_path.read_bytes())}}
    (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return {"recordings": len(end), "speech_renders": len(receipts), "renders": receipts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, required=True)
    parser.add_argument("--voice-file", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "holdout"), required=True)
    parser.add_argument("--entity-phase", choices=("train", "validation"))
    args = parser.parse_args()
    if args.entity_phase and args.split != "train":
        parser.error("--entity-phase renders independent trajectories through --split train")
    holdout = read_holdout(args.holdout)
    voice = sha256(args.voice_file.read_bytes())
    args.out.mkdir(mode=0o700)
    worker = SophonSpeech(args.worker)
    if args.split == "train":
        results = render_training(worker, holdout, args.out.resolve(), voice, entity_phase=args.entity_phase)
    else:
        results = render_holdout(worker, holdout, args.holdout, args.out, voice)
    receipt = {"scope": "authored tool targets and original Talker waveform renders",
               "split": args.entity_phase or args.split, "voice_sha256": voice,
               "held_out_source_sha256": sha256(args.holdout.read_bytes()), **results}
    (args.out / "summary.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
