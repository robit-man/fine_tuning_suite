"""Replay frozen original 4B language-head turn decisions on ICSI and CANDOR."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys
import time
import wave

import numpy as np

from collect_duplexjev_turn_teacher import distribution, load_teacher
from qualify_native_acoustic_checkpoint import digest, run_scoped
from replay_learned_duplex_candor import load_cohort, load_recording, replay, summarize


PINS = {
    "test.jsonl": "7b379be5191a3f93188af1b04482316a4e146f1d548b209f4faff3254441c3cd",
    "backchannel-test.jsonl": "03e0f405a7107db5faf4f9c90da110b76d300d5cd8438178d5f267840516b5a6",
    "headset-inventory.json": "e509a10787d00d5b75f0b6a0b6ec095c0c8f3a9d32868d91e3e8eca029b1589d",
    "selection.json": "42ff2b11cf64542401441c07bb8a9607512e723efc31f96d36521ed71b46d3f1",
    "readout.json": "da12206a2f5e77f86ded98a25b122e55f51393537af6f6a251459bf1deb35252",
    "cases.jsonl": "bb9afb92f439b465160d7e4ac062ef752625924c5c992debc9588c6581b6185b",
    "cohort.json": "c354f1cbe1a5146f6d638412787374d34cbaa83c4939195894b7659a53007b8c",
}
COUNTS = {"within_act_pause": 269, "speaker_handoff": 269, "backchannel": 500}


def checked(path):
    if digest(path) != PINS[path.name]:
        raise ValueError(f"Frozen input changed: {path}")
    return path.read_text()


def inputs(args):
    selection = json.loads(checked(args.floor / "readout/selection.json"))
    head = json.loads(checked(args.floor / "readout/readout.json"))
    if selection["readout_sha256"] != PINS["readout.json"]:
        raise ValueError("Readout is not the selected calibration head")
    for name, field in (("config.json", "model_config_sha256"),
                        ("model.safetensors.index.json", "model_index_sha256")):
        if digest(args.model / name) != selection["provenance"][field]:
            raise ValueError(f"Original teacher changed: {name}")
    seen = {json.loads(line)["group"] for line in checked(args.floor / "results/cases.jsonl").splitlines()}
    tracks, rows = icsi_inputs(args.inventory, args.teacher, seen)
    cohort = load_cohort(args.cohort, PINS["cohort.json"])
    if len(cohort["cases"]) != 335:
        raise ValueError("CANDOR coverage changed")
    return head, tracks, rows, cohort


def icsi_inputs(inventory_path, teacher, seen):
    inventory = json.loads(checked(inventory_path))
    tracks = {(t["meeting"], t["channel"]): t for t in inventory["tracks"]}
    rows = [json.loads(line) for name in ("test.jsonl", "backchannel-test.jsonl")
            for line in checked(teacher / name).splitlines()]
    if Counter(row["label"] for row in rows) != COUNTS or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("ICSI test coverage changed")
    if any(row["partition"] != "test" or row["meeting"] in seen for row in rows):
        raise ValueError("ICSI training or calibration overlap")
    return tracks, rows


def windows(rows, tracks, inventory):
    import hashlib

    verified = set()
    for row in rows:
        track = tracks[row["meeting"], row["channel"]]
        path = inventory.parent / track["path"]
        if path not in verified:
            if digest(path) != track["sha256"]:
                raise ValueError(f"Headset changed: {path}")
            verified.add(path)
        if row["headset_sha256"] != track["sha256"]:
            raise ValueError("Headset receipt mismatch")
        start, end = row["start_sample"], row["end_sample"]
        with wave.open(str(path)) as stream:
            if stream.getparams()[:3] != (1, 2, 16000) or not 0 <= start < end <= stream.getnframes():
                raise ValueError(f"Invalid headset window: {row['id']}")
            stream.setpos(start)
            pcm = stream.readframes(end - start)
        if hashlib.sha256(pcm).hexdigest() != row["pcm_sha256"]:
            raise ValueError(f"PCM changed: {row['id']}")
        yield row, pcm


class SemanticPolicy:
    def __init__(self, model, processor, head):
        self.model = model
        self.processor = processor
        self.weight = np.asarray(head["weight"], dtype=np.float64)
        self.bias = head["bias"]
        self.schedule = {entry["silence_ms"]: entry["threshold"] for entry in head["causal_schedule"]}
        self.checkpoints = tuple(self.schedule)

    def threshold_at(self, silence_ms):
        return self.schedule[silence_ms]

    def score(self, pcm):
        captured = []
        original, tokens, _, _ = distribution(self.model, self.processor, pcm, semantic_capture=captured)
        if len(captured) != 1 or captured[0].shape != self.weight.shape or not np.isfinite(captured[0]).all():
            raise ValueError("Missing or invalid native language-head input")
        value = float(captured[0] @ self.weight + self.bias)
        return float(np.exp(-np.logaddexp(0, -value))), original, tokens

    def __call__(self, pcm):
        return {"finished": self.score(pcm)[0]}


def evaluate(args):
    from training_suite.sophon_native_server import configure_scoped_cuda

    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        raise ValueError("Expected the exact scoped CUDA device")
    head, tracks, rows, cohort = inputs(args)
    configure_scoped_cuda(10488)
    model, processor = load_teacher(args.model, args.upstream, threads=4, device="cuda:0")
    scorer = SemanticPolicy(model, processor, head)
    (args.output / "ready").write_text("original 4B resident\n")
    results = []
    with (args.output / "icsi.jsonl").open("x", buffering=1) as stream:
        for row, pcm in windows(rows, tracks, args.inventory):
            start = time.monotonic()
            probability, original, tokens = scorer.score(pcm)
            result = {"id": row["id"], "label": row["label"], "pcm_sha256": row["pcm_sha256"],
                      "elapsed_s": time.monotonic() - start, "probability": probability,
                      "release": probability >= scorer.threshold_at(200), "audio_tokens": tokens,
                      "teacher_probabilities": original,
                      "archived_max_error": max(abs(original[k] - row["teacher_probabilities"][k]) for k in original)}
            stream.write(json.dumps(result, allow_nan=False) + "\n")
            results.append(result)
            print(json.dumps({"completed": len(results), "panel": "ICSI"}), flush=True)
    releases = Counter(r["label"] for r in results if r["release"])
    report = {"pins": PINS, "schedule": scorer.schedule, "counts": COUNTS,
              "releases": {label: releases[label] for label in COUNTS},
              "exact_teacher_matches": sum(r["archived_max_error"] == 0 for r in results),
              "max_teacher_error": max(r["archived_max_error"] for r in results),
              "safety_pass": all(releases[label] / COUNTS[label] <= .025
                                 for label in ("within_act_pause", "backchannel"))}
    (args.output / "icsi-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"icsi": report}), flush=True)
    records = []
    with (args.output / "candor.jsonl").open("x", buffering=1) as stream:
        for row in cohort["cases"]:
            _, pcm, labels = load_recording(args.dataset / row["subset"] / str(row["case"]), row)
            policies, decisions = replay(pcm, args.vad, scorer)
            result = {"subset": row["subset"], "id": row["case"], "input_sha256": row["input_sha256"],
                      "intervals": [label["timestamp"] for label in labels], "policies": policies,
                      "decisions": decisions}
            stream.write(json.dumps(result, allow_nan=False) + "\n")
            records.append(result)
            print(json.dumps({"completed": len(results) + len(records), "panel": "CANDOR"}), flush=True)
    report["candor"] = summarize(records, ("learned", "vad"))
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "upstream", "floor", "inventory", "teacher", "cohort", "vad", "dataset", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--gpu")
    args = parser.parse_args()
    if args.gpu:
        evaluate(args)
        return
    args.gpus = "1"
    args.stage = "duplex-semantic-independent"
    args.output.mkdir(parents=True, exist_ok=True)
    inputs(args)
    command = [sys.executable, str(Path(__file__).resolve()), *sys.argv[1:], "--gpu", "{gpu}"]
    ok = run_scoped(args, "phosphor-4b-semantic-independent", args.output, command, args.output / "run.log",
                    args.output / "ready", wanted=11000, floor=11000, total=1373, require="completed",
                    title="Original 4B semantic floor on ICSI and CANDOR", expected_duration=1080)
    if not ok:
        raise SystemExit("Independent floor qualification did not finish cleanly")


if __name__ == "__main__":
    main()
