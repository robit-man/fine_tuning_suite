"""Compare two complete native acoustic WebSocket replays of the same tool cohort."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median


def committed_pcm_stats(rows):
    values = [row["capture"]["first_nonsilent_client_pcm_ms"] for row in rows
              if "first_nonsilent_client_pcm_ms" in row["capture"]]
    return {"trials_with_pcm": len(values), "median_ms": median(values) if values else None,
            "min_ms": min(values) if values else None, "max_ms": max(values) if values else None}


def replay_lane(path, expected):
    summary = json.loads((path / "summary.json").read_text())
    if summary["cases"] != len(expected):
        raise ValueError("paired evaluation requires both complete replay lanes")
    rows = {}
    for outcome in summary["outcomes"]:
        identity = outcome["id"]
        if identity not in expected or identity in rows or outcome["receipt"] != f"{identity}.json":
            raise ValueError("mismatched or duplicate replay receipt")
        receipt = json.loads((path / outcome["receipt"]).read_text())
        if receipt["case"] != expected[identity] or receipt["outcome"]["passed"] != outcome["passed"]:
            raise ValueError("replay case or scoring disagrees with the pinned lane")
        rows[identity] = receipt
    if rows.keys() != expected.keys():
        raise ValueError("a replay lane omits held-out cases")
    if summary["passed"] != sum(row["outcome"]["passed"] for row in rows.values()):
        raise ValueError("the replay summary pass count disagrees with the individual cases")
    summary["passed_by_kind"] = dict(Counter(row["case"]["kind"] for row in rows.values() if row["outcome"]["passed"]))
    return summary, rows


def diagnose(receipt):
    checks = receipt["outcome"]["checks"]
    events = receipt["capture"]["events"]
    calls = [{"name": event["name"], "arguments": event["arguments"]}
             for event in events if event["type"] == "response.tool.call"]
    timing = {kind: [event["elapsed_since_commit_ms"] for event in events if event["type"] == kind]
              for kind in ("response.tool.call", "tool.result", "response.text.final")}
    return {"passed": receipt["outcome"]["passed"], "failed_checks": [name for name, value in checks.items() if not value],
            "calls": calls, "status": receipt["capture"]["turn_status"], "response": receipt["outcome"]["final_text"],
            "commit_to_first_pcm_ms": receipt["capture"].get("first_nonsilent_client_pcm_ms"), "commit_event_ms": timing}


def evaluate(manifest, baseline, candidate):
    raw_manifest = manifest.read_bytes()
    manifest_data = json.loads(raw_manifest)
    cohort = manifest_data["cases"]
    expected = {row["id"]: row for row in cohort}
    if len(expected) != len(cohort):
        raise ValueError("duplicate case IDs in frozen tool cohort")
    prior, prior_rows = replay_lane(baseline, expected)
    next_summary, next_rows = replay_lane(candidate, expected)
    expected_digest = hashlib.sha256(raw_manifest).hexdigest()
    if prior["manifest_sha256"] != expected_digest or next_summary["manifest_sha256"] != expected_digest:
        raise ValueError("the replay lanes must use the pinned manifest")
    cases = {}
    for identity in expected:
        baseline_row, candidate_row = prior_rows[identity], next_rows[identity]
        if baseline_row["capture"]["fixture_pcm_sha256"] != candidate_row["capture"]["fixture_pcm_sha256"]:
            raise ValueError(f"played input PCM differs between lanes for {identity}")
        cases[identity] = {"kind": expected[identity]["kind"], "legacy": diagnose(baseline_row),
                           "native": diagnose(candidate_row)}
    agreement = Counter((row["legacy"]["passed"], row["native"]["passed"]) for row in cases.values())
    paired_times = [(row["legacy"]["commit_to_first_pcm_ms"], row["native"]["commit_to_first_pcm_ms"])
                    for row in cases.values()]
    deltas = [native - legacy for legacy, native in paired_times if legacy is not None and native is not None]
    scope = "same committed acoustic input through native WebSocket and deterministic local MCP"
    if "clips" in manifest_data:
        scope = "same committed audio and video fixtures through native WebSocket and deterministic local MCP"
    return {"scope": scope,
            "timing_boundary": "client commit to first nonsilent PCM at client",
            "manifest_sha256": prior["manifest_sha256"], "cases": len(cases),
            "legacy": {"passed": prior["passed"], "passed_by_kind": prior["passed_by_kind"],
                       "pcm": committed_pcm_stats(prior_rows.values())},
            "native": {"passed": next_summary["passed"], "passed_by_kind": next_summary["passed_by_kind"],
                       "pcm": committed_pcm_stats(next_rows.values())},
            "both_pass": agreement[True, True], "both_fail": agreement[False, False],
            "native_only_pass": agreement[False, True], "legacy_only_pass": agreement[True, False],
            "paired_pcm_delta": {"pairs": len(deltas), "median_native_minus_legacy_ms": median(deltas) if deltas else None},
            "case_results": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "baseline", "candidate", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.manifest, args.baseline, args.candidate)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
