"""Compare two official Full-Duplex-Bench v3 tool reports by recording and scenario."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from math import isfinite
from pathlib import Path
from random import Random
from statistics import mean

from prepare_duplex_v3 import digest
from score_duplex_v3_tools import SCORERS


METRICS = ("complete_tool_pass", "selection_f1", "argument_accuracy")
BOOTSTRAP_SEED = 3127
BOOTSTRAP_SAMPLES = 10_000


def load_scores(path, inventory, manifest_sha256, *, allow_partial):
    report = json.loads(path.read_text())
    if (report["schema"] != "robit.full-duplex-bench-v3-offline-tools.v1"
            or report["recording_manifest_sha256"] != manifest_sha256
            or report["upstream_scorer_sha256"] != SCORERS):
        raise ValueError(f"report does not use the frozen recordings and official scorer: {path}")
    scores = {}
    for row in report["rows"]:
        name = row["recording_id"]
        if name not in inventory or name in scores:
            raise ValueError(f"unknown or repeated recording in {path}: {name}")
        expected = inventory[name]
        if any(row[key] != expected[key] for key in ("scenario_id", "domain", "upstream_fixture_gaps")):
            raise ValueError(f"recording metadata changed in {path}: {name}")
        if not all(isinstance(row[key], (int, float)) and isfinite(row[key]) and 0 <= row[key] <= 1 for key in METRICS):
            raise ValueError(f"invalid official tool metrics in {path}: {name}")
        scores[name] = row
    if not allow_partial and scores.keys() != inventory.keys():
        raise ValueError(f"report is missing frozen recordings: {path}")
    return report["runtime"], scores


def paired_metrics(recordings, before, after):
    groups = defaultdict(list)
    totals = {metric: [[], []] for metric in METRICS}
    for row in recordings:
        name = row["recording_id"]
        reference, candidate = before.get(name, {}), after.get(name, {})
        changes = []
        for metric in METRICS:
            left, right = reference.get(metric, 0), candidate.get(metric, 0)
            totals[metric][0].append(left)
            totals[metric][1].append(right)
            changes.append(right - left)
        groups[row["scenario_id"]].append(changes)
    random = Random(BOOTSTRAP_SEED)
    cluster_totals = [(len(rows), [sum(values) for values in zip(*rows, strict=True)]) for rows in groups.values()]
    draws = {metric: [] for metric in METRICS}
    for _ in range(BOOTSTRAP_SAMPLES):
        selected = random.choices(cluster_totals, k=len(cluster_totals))
        size = sum(count for count, _ in selected)
        for index, metric in enumerate(METRICS):
            draws[metric].append(sum(values[index] for _, values in selected) / size)
    outcomes = {}
    for metric, (left, right) in totals.items():
        samples = sorted(draws[metric])
        outcomes[metric] = {"reference_mean": mean(left), "candidate_mean": mean(right),
                            "paired_mean_change": mean(new - old for old, new in zip(left, right, strict=True)),
                            "scenario_cluster_bootstrap_95": [samples[250], samples[9749]]}
    return {"recordings": len(recordings), "scenario_clusters": len(groups), "metrics": outcomes}


def compare(args):
    manifest_sha = digest(args.manifest)
    recordings = json.loads(args.manifest.read_text())["recordings"]
    inventory = {row["recording_id"]: row for row in recordings}
    if len(recordings) != 100 or len(inventory) != len(recordings):
        raise ValueError("paired scoring requires the unique 100-recording v3 manifest")
    before_runtime, before = load_scores(args.reference, inventory, manifest_sha, allow_partial=args.allow_partial)
    after_runtime, after = load_scores(args.candidate, inventory, manifest_sha, allow_partial=args.allow_partial)
    if before_runtime["trailing_seconds"] != after_runtime["trailing_seconds"]:
        raise ValueError("paired tool scoring requires equal post-recording capture windows")
    by_domain = defaultdict(list)
    for row in recordings:
        by_domain[row["domain"]].append(row)
    unmatched_before = sorted(inventory.keys() - before.keys())
    unmatched_after = sorted(inventory.keys() - after.keys())
    return {"schema": "robit.full-duplex-bench-v3-paired-offline-tools.v1",
            "recording_manifest_sha256": manifest_sha,
            "reference": {"runtime": before_runtime, "score_sha256": digest(args.reference)},
            "candidate": {"runtime": after_runtime, "score_sha256": digest(args.candidate)},
            "reference_uncaptured": unmatched_before, "candidate_uncaptured": unmatched_after,
            "paired_captures": len(before.keys() & after.keys()),
            "complete": not (unmatched_before or unmatched_after),
            "missing_recording_policy": "zero for each official metric in the frozen denominator",
            "bootstrap": {"cluster": "scenario_id", "samples": BOOTSTRAP_SAMPLES, "seed": BOOTSTRAP_SEED},
            "overall": paired_metrics(recordings, before, after),
            "domains": {key: paired_metrics(rows, before, after) for key, rows in by_domain.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("manifest", "reference", "candidate", "out"):
        parser.add_argument(f"--{path}", required=True, type=Path)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    report = compare(args)
    with args.out.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")
    print(json.dumps(report["overall"]))


if __name__ == "__main__":
    main()
