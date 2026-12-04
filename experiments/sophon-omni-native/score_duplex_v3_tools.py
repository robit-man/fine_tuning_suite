"""Score a frozen v3 capture using the upstream offline tool metrics."""

from __future__ import annotations

import argparse
import json
import runpy
from pathlib import Path
from statistics import mean

from prepare_duplex_v3 import digest, load_upstream


SCORERS = {
    "evaluate_tool_calls.py": "5320e223b9cda55ec19255af7464d905788fdd3b09c206ff8aa29ede87753877",
    "evaluate_pass_rate.py": "ad76a156d8bb0bb05629331993e2fcced22ba82fb096535b11fd194423ec9894",
}


def score_calls(expected: dict, calls: list[dict], metrics: dict, binary: dict) -> dict:
    """Use the original tool scoring, including the upstream dynamic-reference behavior."""
    selection = metrics["evaluate_tool_selection"](expected["expected_tool_calls"], calls)
    arguments = metrics["evaluate_argument_accuracy"](expected["expected_tool_calls"], calls, use_llm=False)
    passed = binary["evaluate_scenario_pass"](expected, calls, use_llm=False)
    return {
        "selection_f1": selection["score"], "argument_accuracy": arguments["score"],
        "complete_tool_pass": passed["passed"], "tool_selection": selection,
        "arguments": arguments["details"], "failure_reason": passed["failure_reason"],
    }


def score(source: Path, manifest: Path, capture: Path, *, allow_partial: bool) -> dict:
    scenarios, _, _ = load_upstream(source)
    for name, expected in SCORERS.items():
        if digest(source / name) != expected:
            raise ValueError(f"upstream offline scorer hash changed for {name}")
    metrics = runpy.run_path(str(source / "evaluate_tool_calls.py"))
    binary = runpy.run_path(str(source / "evaluate_pass_rate.py"))
    manifest_hash = digest(manifest)
    recordings = json.loads(manifest.read_text())["recordings"]
    rows = []
    runtime = None
    for item in recordings:
        folder = capture / item["recording_id"]
        path = folder / "replay.json"
        if not path.exists() and allow_partial:
            continue
        trace = json.loads(path.read_text())
        identity = trace["identity"]
        fixed = {"manifest_sha256": manifest_hash, "recording_id": item["recording_id"], "input_sha256": item["input_sha256"]}
        if any(identity[key] != value for key, value in fixed.items()) or digest(folder / "output.wav") != trace["output_sha256"]:
            raise ValueError(f"replay identity or output digest changed for {item['recording_id']}")
        profile = {key: identity[key] for key in ("runtime_id", "trailing_seconds", "realtime", "bridge", "instructions")}
        if runtime is None:
            runtime = profile
        elif runtime != profile:
            raise ValueError("scoring requires a common runtime and replay profile")
        expected = scenarios[item["scenario_id"]]
        if expected["expected_tool_calls"] != item["expected_calls"]:
            raise ValueError("canonical upstream tool expectations changed")
        delivered = [call for call in trace["calls"] if call["status"] == "result_delivered"]
        generation_errors = sum(
            event["type"] == "response.done" and event.get("status") == "error" for event in trace["events"]
        )
        speech_errors = sum(event["type"] == "response.speech_error" for event in trace["events"])
        if (trace.get("generation_error_count", generation_errors) != generation_errors
                or trace.get("speech_error_count", speech_errors) != speech_errors):
            raise ValueError("runtime error count disagrees with the replay events")
        rows.append({
            "recording_id": item["recording_id"], "scenario_id": item["scenario_id"], "domain": item["domain"],
            "calls_observed": len(trace["calls"]), "results_delivered": len(delivered),
            "bridge_connected": trace["tool_bridge_connected"],
            "generation_errors": generation_errors,
            "speech_errors": speech_errors,
            "upstream_fixture_gaps": item["upstream_fixture_gaps"], "receipt_sha256": digest(path),
            **score_calls(expected, delivered, metrics, binary),
        })
    if not rows:
        raise ValueError("no frozen recording receipts were available")
    return {
        "schema": "robit.full-duplex-bench-v3-offline-tools.v1",
        "scoring_scope": "Upstream offline tool metrics on calls receiving a local tool result. Includes captures without calls.",
        "semantic_response_and_audio_latency": "pending_independent_audio_scoring",
        "recording_manifest_sha256": manifest_hash, "runtime": runtime, "upstream_scorer_sha256": SCORERS,
        "summary": {
            "captured_recordings": len(rows), "frozen_recordings": len(recordings),
            "tool_passes": sum(row["complete_tool_pass"] for row in rows),
            "mean_selection_f1": mean(row["selection_f1"] for row in rows),
            "mean_argument_accuracy": mean(row["argument_accuracy"] for row in rows),
            "recordings_with_upstream_fixture_gaps": sum(bool(row["upstream_fixture_gaps"]) for row in rows),
            "recordings_without_bridge": sum(not row["bridge_connected"] for row in rows),
            "recordings_with_generation_errors": sum(bool(row["generation_errors"]) for row in rows),
            "recordings_with_speech_errors": sum(bool(row["speech_errors"]) for row in rows),
            "tool_passes_without_runtime_errors": sum(
                row["complete_tool_pass"] and not (row["generation_errors"] or row["speech_errors"]) for row in rows
            ),
        },
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("source", "manifest", "capture", "out"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    report = score(args.source.resolve(strict=True), args.manifest, args.capture, allow_partial=args.allow_partial)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(report["summary"]))


if __name__ == "__main__":
    main()
