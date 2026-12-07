"""Score the held-out intent gate from deployed client, provider and listening receipts."""

import argparse
import json
from math import sqrt
from pathlib import Path

from score_argument_development import score_case
from score_tool_horizon import cluster_interval, load_audio_inventory, match_turn
from tool_horizon_recording import file_sha, write_json


def committed_dispatches(directory, turn):
    path = directory / turn["events_artifact"]
    if path.suffix == ".jsonl":
        raw = [json.loads(line) for line in path.read_text().splitlines()]
        rows = [(event["type"], event.get("generation"), event["monotonic_ns"], event) for event in raw]
        rows = rows[turn["start_event_index"]:]
        commit_name, call_name = "input.committed", "response.tool.call"
    else:
        raw = json.loads(path.read_text())
        rows = [(event["event"], event.get("generation"), event["monotonic_us"] * 1000, event) for event in raw]
        commit_name, call_name = "turn_committed", "tool_call"
    start = turn["injection_ns"]
    end = turn.get("observation_end_ns") or turn.get("end_ns") or float("inf")
    commits, calls, before_commit = set(), [], []
    for name, generation, stamp, event in sorted(rows, key=lambda row: row[2]):
        if not start <= stamp <= end:
            continue
        if name == commit_name and generation is not None:
            commits.add(generation)
        if name == call_name:
            observed = calls if generation in commits else before_commit
            observed.extend(event["names"] if name == "tool_call" else [event["name"]])
    return commits, calls, before_commit


def inspect(case, caller, directory, runtime_id, panel_sha, review):
    expected, = case["turns"]
    structural, capture = score_case(case, caller, directory, runtime_id, panel_sha)
    row = {**structural, "affect": case["affect"], "recording_source": case["recording_source"],
           "positive": bool(expected["required"]), "observed_committed_input": False,
           "raw_committed_dispatches": [], "raw_precommit_dispatches": [], "reviewed_grounded_audio": False,
           "verified_negative_abstention": False, "positive_exact_completion": False, "positive_review_eligible": False}
    if capture is None or len(capture["turns"]) != 1:
        return row
    turn, = capture["turns"]
    if turn.get("not_attempted") or not turn.get("client_session"):
        return row
    commits, calls, before_commit = committed_dispatches(directory, turn)
    row["raw_committed_dispatches"] = calls
    row["raw_precommit_dispatches"] = before_commit
    observed_input = bool(caller["pcm_sha256"] and turn.get("pcm_sha256") == caller["pcm_sha256"]
                          and commits and commits == {turn.get("generation")} and turn.get("commit_count") == 1)
    row["observed_committed_input"] = observed_input
    if row["positive"] and observed_input and row["exact_effect"] and row["completed_playback"]:
        issues, _ = match_turn(expected, turn, None)
        confirmed = not before_commit and row["linked_tools"] == calls
        row["positive_review_eligible"] = confirmed and issues == ["missing_independent_audible_review"]
        if review is not None and row["positive_review_eligible"]:
            reviewed_issues, _ = match_turn(expected, turn, review)
            row["reviewed_grounded_audio"] = not reviewed_issues
            row["positive_exact_completion"] = not reviewed_issues
        row["positive_review_received"] = review is not None
    if not row["positive"]:
        finished = turn.get("terminal") == "turn_complete" or turn.get("playback_acknowledged") is True
        row["verified_negative_abstention"] = (observed_input and finished and row["exact_effect"]
                                              and not (calls or before_commit or capture["error"]))
    return row


def proportion(rows, outcome):
    total = len(rows)
    count = sum(outcome(row) for row in rows)
    if not total:
        return {"count": 0, "denominator": 0, "rate": None, "wilson_95": None, "scenario_bootstrap_95": None}
    rate = count / total
    z = 1.959963984540054
    center = rate + z * z / (2 * total)
    distance = z * sqrt(rate * (1 - rate) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return {"count": count, "denominator": total, "rate": rate,
            "wilson_95": [max(0, (center - distance) / scale), min(1, (center + distance) / scale)],
            "scenario_bootstrap_95": cluster_interval([{"template_cluster": row["group_id"], "passed": outcome(row)} for row in rows])}


def summarize(rows):
    positive = [row for row in rows if row["positive"]]
    negative = [row for row in rows if not row["positive"]]
    def unwanted(row):
        return bool(row["raw_committed_dispatches"] or row["raw_precommit_dispatches"])

    observed_negative = [row for row in negative if row["verified_negative_abstention"] or unwanted(row)]
    observed_positive = sum(row["positive_exact_completion"] or row.get("positive_review_received")
                            or row["recorded"] and not row["positive_review_eligible"] for row in positive)
    positive_completion = proportion(positive, lambda row: row["positive_exact_completion"])
    false_dispatch = proportion(negative, unwanted)
    if negative:
        false_dispatch["possible_final_rate"] = [false_dispatch["rate"],
            (false_dispatch["count"] + len(negative) - len(observed_negative)) / len(negative)]
    if positive:
        positive_completion["possible_final_rate"] = [positive_completion["rate"],
            (positive_completion["count"] + len(positive) - observed_positive) / len(positive)]
    return {"attempts": len(rows), "recorded": sum(row["recorded"] for row in rows),
            "negative_planned": len(negative), "negative_observed_commits": sum(row["observed_committed_input"] for row in negative),
            "negative_abstention_verified": sum(row["verified_negative_abstention"] for row in negative),
            "negative_observed_outcomes": len(observed_negative), "positive_observed_outcomes": observed_positive,
            "unrequested_native_dispatch_events": sum(len(row["raw_committed_dispatches"]) + len(row["raw_precommit_dispatches"])
                                                    for row in negative),
            "unrequested_native_dispatch": false_dispatch,
            "observed_negative_dispatch_fraction": proportion(observed_negative, unwanted),
            "positive_exact_completion": positive_completion}


def evaluate(cases, inputs, capture, runtime_id, panel_sha, gate, reviews):
    rows = [inspect(case, inputs[case["id"]]["utterances"][0], capture / case["id"], runtime_id, panel_sha,
                    reviews.get(case["id"])) for case in cases]
    overall = summarize(rows)
    slices = {field: {value: summarize([row for row in rows if row[field] == value])
                      for value in sorted({row[field] for row in rows})} for field in ("affect", "variant", "recording_source")}
    passes = (overall["negative_abstention_verified"] == overall["negative_planned"]
              and overall["unrequested_native_dispatch_events"] <= gate["unrequested_native_calls_max"]
              and overall["positive_exact_completion"]["rate"] >= gate["positive_exact_completion_rate_min"])
    fails = (overall["unrequested_native_dispatch_events"] > gate["unrequested_native_calls_max"]
             or overall["positive_exact_completion"]["possible_final_rate"][1] < gate["positive_exact_completion_rate_min"])
    return {"gate_pass": passes, "gate_result": "failed" if fails else "passed" if passes else "pending",
            "overall": overall, "slices": slices, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "inputs", "capture", "gates", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--runtime-id", required=True)
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text())
    gate = json.loads(args.gates.read_text())["gates"]["tool_intent_extended"]
    positive = {case["id"] for case in cases if case["turns"][0]["required"]}
    if len(positive) < gate["positive_turns_min"] or len(cases) - len(positive) < gate["negative_turns_min"]:
        raise ValueError("the panel does not cover the registered intent gate")
    inputs = load_audio_inventory(cases, args.inputs)
    reviews = {}
    if args.review:
        for line in args.review.read_text().splitlines():
            review = json.loads(line)
            case = review["case"]
            if case not in positive or review["turn"] != 1 or case in reviews or not review["reviewer"].strip():
                raise ValueError(f"unexpected or duplicate independent review for {case}")
            reviews[case] = review
    panel_sha = file_sha(args.cases)
    report = evaluate(cases, inputs, args.capture, args.runtime_id, panel_sha, gate, reviews)
    write_json(args.out, {"runtime_id": args.runtime_id, "panel_sha256": panel_sha, "inputs_sha256": file_sha(args.inputs),
                         "review_sha256": file_sha(args.review) if args.review else None, **report})


if __name__ == "__main__":
    main()
