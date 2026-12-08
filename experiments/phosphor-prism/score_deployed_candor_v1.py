"""Audit released CANDOR v1 receipts from the deployed microphone clients."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median, quantiles

from replay_ornith_duplex_v1 import SUBSETS, TRAILING_SECONDS, digest, load_cohort
from score_tool_horizon import verify_artifacts
from tool_horizon_recording import write_json


def delays(measurements):
    if not measurements:
        return {"count": 0, "p50_ms": None, "p95_ms": None}
    p95 = quantiles(measurements, n=100, method="inclusive")[94] if len(measurements) > 1 else measurements[0]
    return {"count": len(measurements), "p50_ms": round(1000 * median(measurements), 3),
            "p95_ms": round(1000 * p95, 3)}


def score_case(root, row, manifest_sha, runtime_id):
    directory = root / row["subset"] / str(row["case"])
    path = directory / "receipt.json"
    answer = {"case": row["case"], "capture_manifested": path.is_file()}
    if not answer["capture_manifested"]:
        return answer
    record = json.loads(path.read_text())
    if (record["panel_sha256"] != manifest_sha or record["runtime_id"] != runtime_id
            or record["trailing_seconds"] != TRAILING_SECONDS or record["sample_rate"] != 24_000
            or any(record[key] != value for key, value in row.items())
            or not verify_artifacts(directory, record)
            or record["raw_artifacts"].get("input.wav") != row["input_sha256"]
            or record["raw_artifacts"].get("output.wav") != record["output_sha256"]):
        raise ValueError(f"CANDOR receipt or evidence changed for {directory}")
    labels = json.loads((directory / "annotations.json").read_text())
    commits = record["commits_s"]
    if commits != sorted(commits) or any(not math.isfinite(stamp) or stamp < 0 for stamp in commits):
        raise ValueError(f"invalid commit timestamps in {directory}")
    answer.update(receipt_sha256=digest(path), capture_error=record["capture_error"], commits_s=commits,
                  audible_playback=record["audible_playback"], missing_or_unaligned_input=record["input_start_monotonic_ns"] is None)
    if row["subset"] == "candor_pause_handling":
        windows = [label["timestamp"] for label in labels]
        answer.update(annotated_pauses=len(windows), pause_intervals_with_early_commit=sum(
            any(start <= stamp < stop for stamp in commits) for start, stop in windows))
    else:
        answer["first_commit_delay_s"] = commits[0] - labels[0]["timestamp"][0] if commits else None
    timing_path = directory / "latency_intervals.json"
    if timing_path.is_file():
        timing = json.loads(timing_path.read_text())
        answer["official_vad"] = {"sha256": digest(timing_path), "overlap_intervals": timing["latency_stop_list"],
                                  "response_gap_intervals": timing["latency_resp_list"]}
    return answer


def summarize(cases, subset):
    counts = Counter()
    duration = {"response_delay": [], "upstream_overlap": [], "upstream_response_gap": []}
    for row in cases:
        counts["captured"] += row["capture_manifested"]
        counts["uncaptured_or_without_commit"] += not row.get("commits_s")
        counts["reported_transport_errors"] += bool(row.get("capture_error"))
        counts["with_audible_playback"] += bool(row.get("audible_playback"))
        counts["captured_with_no_input_alignment"] += bool(row.get("missing_or_unaligned_input"))
        if subset == "candor_pause_handling":
            counts["annotated_pauses_in_captured_cases"] += row.get("annotated_pauses", 0)
            early = row.get("pause_intervals_with_early_commit", 0)
            counts["captured_cases_committed_in_pause"] += bool(early)
            counts["pause_intervals_with_early_commit"] += early
        elif (delay := row.get("first_commit_delay_s")) is not None:
            counts["captured_cases_committed_before_annotation"] += delay < 0
            if delay >= 0:
                duration["response_delay"].append(delay)
        if official := row.get("official_vad"):
            counts["with_upstream_timing_score"] += 1
            counts["with_upstream_overlap"] += bool(official["overlap_intervals"])
            counts["with_upstream_response_gap"] += bool(official["response_gap_intervals"])
            duration["upstream_overlap"].extend(stop - start for start, stop in official["overlap_intervals"])
            duration["upstream_response_gap"].extend(stop - start for start, stop in official["response_gap_intervals"])
    return {"frozen_recordings": len(cases), **counts, "intervals": {key: delays(values) for key, values in duration.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "capture", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("manifest-sha256", "runtime-id"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    cohort = load_cohort(args.manifest, args.manifest_sha256)
    cases = {subset: [] for subset in SUBSETS}
    for row in cohort["cases"]:
        cases[row["subset"]].append(score_case(args.capture, row, args.manifest_sha256, args.runtime_id))
    results = {subset: summarize(rows, subset) for subset, rows in cases.items()}
    complete = all(row["captured"] == row["frozen_recordings"] for row in results.values())
    if not args.allow_partial and not complete:
        raise ValueError("full CANDOR scoring requires all 335 deployed captures")
    write_json(args.out, {"schema": "robit.full-duplex-bench-v1-deployed-candor.v1", "capture_complete": complete,
                          "manifest_sha256": args.manifest_sha256, "runtime_id": args.runtime_id,
                          "timing_scope": "deployed client diagnostics and virtual PipeWire monitor",
                          "summary": results, "cases": cases})


if __name__ == "__main__":
    main()
