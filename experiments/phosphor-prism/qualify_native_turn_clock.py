"""Score the active model's four-way native floor on the untouched ICSI and CANDOR splits."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import time

from qualify_native_acoustic_checkpoint import digest
from qualify_original_semantic_floor import COUNTS, PINS, icsi_inputs, windows
from replay_learned_duplex_candor import NativeEndpointPolicy, load_cohort, load_recording, replay, summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "teacher", "inventory", "cohort", "dataset", "vad", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--native-endpoint", required=True)
    args = parser.parse_args()
    qualify(args, NativeEndpointPolicy(args.native_endpoint))


def qualify(args, scorer):
    """Use the same frozen panels and measured decision clock for either native model."""
    if digest(args.manifest) != "f48832c2d1d319325bf33b8e685cd6335a72c6ff490a19c1416883c08491d6b3":
        raise ValueError("native training manifest changed")
    seen = {row["group"] for row in map(json.loads, args.manifest.read_text().splitlines())
            if row["objective"] == "native_floor_decision"}
    tracks, rows = icsi_inputs(args.inventory, args.teacher, seen)
    cohort = load_cohort(args.cohort, PINS["cohort.json"])
    if len(cohort["cases"]) != 335:
        raise ValueError("CANDOR coverage changed")
    args.output.mkdir(parents=True, exist_ok=False)
    releases = Counter()
    with (args.output / "icsi.jsonl").open("x", buffering=1) as stream:
        for index, (row, pcm) in enumerate(windows(rows, tracks, args.inventory), 1):
            start = time.monotonic()
            probs = scorer(pcm)
            released = probs["finished"] >= scorer.threshold_at(200)
            if released:
                releases[row["label"]] += 1
            event = {"id": row["id"], "label": row["label"], "pcm_sha256": row["pcm_sha256"],
                     "elapsed_s": time.monotonic() - start, "probabilities": probs, "release": released}
            stream.write(json.dumps(event, allow_nan=False) + "\n")
            print(json.dumps({"completed": index, "panel": "ICSI"}), flush=True)
    report = {"pins": PINS, "counts": COUNTS, "releases": {key: releases[key] for key in COUNTS},
              "protocol_misses": scorer.protocol_misses, "schedule": [list(row) for row in zip(scorer.checkpoints, scorer.thresholds)],
              "safety_pass": all(releases[key] / COUNTS[key] <= .025 for key in ("within_act_pause", "backchannel"))}
    (args.output / "icsi-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    qualify_candor(args, scorer, cohort, report)


def qualify_candor(args, scorer, cohort, report):
    """Finish the independent event panel after a completed ICSI measurement."""
    if len(cohort["cases"]) != 335 or report["counts"] != COUNTS or report["pins"] != PINS:
        raise ValueError("the frozen qualification panels changed")
    if report["schedule"] != [list(row) for row in zip(scorer.checkpoints, scorer.thresholds)]:
        raise ValueError("native turn schedules differ across panels")
    records = []
    with (args.output / "candor.jsonl").open("x", buffering=1) as stream:
        for row in cohort["cases"]:
            _, pcm, labels = load_recording(args.dataset / row["subset"] / str(row["case"]), row)
            policies, decisions = replay(pcm, args.vad, scorer, native_timing=True)
            result = {"subset": row["subset"], "id": row["case"], "input_sha256": row["input_sha256"],
                      "intervals": [label["timestamp"] for label in labels], "policies": policies,
                      "decisions": decisions}
            stream.write(json.dumps(result, allow_nan=False) + "\n")
            records.append(result)
            print(json.dumps({"completed": sum(COUNTS.values()) + len(records), "candor_completed": len(records),
                              "panel": "CANDOR"}), flush=True)
    report["protocol_misses"] = scorer.protocol_misses
    report["candor"] = summarize(records, ("learned", "vad"))
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
