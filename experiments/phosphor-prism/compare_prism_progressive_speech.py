"""Compare first PCM, native replies and tool receipts from two matched acoustic replays."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from compare_prism_candor import load_server_timing
from compare_spoken_tool_replays import evaluate as compare_tools


def read(path):
    return json.loads(path.read_text())


def acoustic_identity(capture, timing, used_sessions):
    sessions, inputs = timing
    session = capture["contract"]["turn_timing_trace_id"]
    if session in used_sessions:
        raise ValueError("replay receipts reused a server timing session")
    used_sessions.add(session)
    phases = sessions[session]
    final = capture["events"][-1]
    if final["type"] != "response.done":
        raise ValueError("acoustic capture has no terminal event")
    generation = final["generation"]
    expected_generations = {generation}
    if "interruption" in capture:
        expected_generations.add(capture["interruption"]["generation"])
    if set(inputs[session]) != expected_generations:
        raise ValueError("server committed generations differ from the acoustic receipt")
    if any(pcm["pcm_sha256"] != capture["fixture_pcm_sha256"] for pcm in inputs[session].values()):
        raise ValueError("server input PCM digest differs from the frozen replay")
    return inputs[session], phases[generation]


def measured_turn(capture, phases):
    visible = [event["text"] for event in capture["events"] if event["type"] == "response.text.final"]
    client_ms = capture.get("first_nonsilent_client_pcm_ms")
    speech_errors = sum(event["type"] == "response.speech_error" for event in capture["events"])
    pcm = phases.get("first_nonzero_pcm")
    final = phases.get("first_reply")
    return {
        "status": capture["turn_status"],
        "reply_texts": visible,
        "speech_errors": speech_errors,
        "commit_to_client_pcm_ms": client_ms,
        "commit_to_server_pcm_ms": (pcm - phases["committed"]) / 1e6 if pcm is not None else None,
        "server_first_text_event_to_pcm_ms": (pcm - final) / 1e6 if pcm is not None and final is not None else None,
        "server_pcm_before_first_text_event": pcm is not None and final is not None and pcm < final,
        "tool_calls": [[event["name"], event["arguments"]] for event in capture["events"]
                       if event["type"] == "response.tool.call"],
        "tool_results": [[event["name"], event["status"], event["data"]] for event in capture["events"]
                         if event["type"] == "tool.result"],
        "interruption": capture.get("interruption"),
    }


def compare(root, tool_manifest):
    baseline, candidate = root / "baseline", root / "progressive"
    baseline_config, candidate_config = read(baseline / "ready"), read(candidate / "ready")
    if (baseline_config.get("progressive_speech") or candidate_config.pop("progressive_speech", None) is not True
            or baseline_config != candidate_config or baseline_config.get("status") != "ready"):
        raise ValueError("the two ready server configurations must differ only in progressive speech")
    baseline_times = load_server_timing(baseline / "model.log")
    candidate_times = load_server_timing(candidate / "model.log")
    used_baseline, used_candidate = set(), set()
    long_cases = read(root / "waves/manifest.json")
    enhanced = compare_tools(tool_manifest, baseline / "tools", candidate / "tools")
    groups = {
        "long": [row["id"] for row in long_cases] + [long_cases[0]["id"] + "-interrupted"],
        "tools": list(enhanced["case_results"]),
    }
    cases = {}
    for group, names in groups.items():
        for name in names:
            left = read(baseline / group / f"{name}.json")["capture"]
            right = read(candidate / group / f"{name}.json")["capture"]
            lhs, left_phases = acoustic_identity(left, baseline_times, used_baseline)
            rhs, right_phases = acoustic_identity(right, candidate_times, used_candidate)
            if lhs != rhs:
                raise ValueError(f"unmatched PCM in {group}/{name}")
            original, progressive = measured_turn(left, left_phases), measured_turn(right, right_phases)
            a, b = original["commit_to_client_pcm_ms"], progressive["commit_to_client_pcm_ms"]
            cases[f"{group}/{name}"] = {
                "baseline": original,
                "progressive": progressive,
                "progressive_minus_baseline_ms": b - a if a is not None and b is not None else None,
                "same_replies": original["reply_texts"] == progressive["reply_texts"],
                "same_tool_receipts": (original["tool_calls"], original["tool_results"])
                == (progressive["tool_calls"], progressive["tool_results"]),
            }
    metrics = {}
    for group, names in groups.items():
        paired = [cases[f"{group}/{name}"] for name in names]
        deltas = [row["progressive_minus_baseline_ms"] for row in paired if row["progressive_minus_baseline_ms"] is not None]
        metrics[group] = {
            "cases": len(paired),
            "paired_with_pcm": len(deltas),
            "paired_median_delta_ms": median(deltas) if deltas else None,
            "progressive_pcm_before_first_text_event": sum(
                row["progressive"]["server_pcm_before_first_text_event"] for row in paired
            ),
            "same_replies": sum(row["same_replies"] for row in paired),
            "same_tool_receipts": sum(row["same_tool_receipts"] for row in paired),
        }
    return {"scope": "frozen acoustic PCM over native WebSocket with the original Talker",
            "profile_sha256": sha256((root / "profile.json").read_bytes()).hexdigest(),
            "metrics": metrics, "tool_holdout": enhanced, "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--tools-manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = compare(args.run, args.tools_manifest)
    with args.out.open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
