"""Attribute receipt replay latency using matched local client and server clocks."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

from compare_prism_candor import digest, intervals_for_capture, load_server_timing
from replay_prism_deployed_tools import events
from tool_intent_panel import load_panel


def elapsed(start, end):
    if isinstance(start, int) and isinstance(end, int) and start <= end:
        return (end - start) / 1e6
    return None


def load_decode_timing(path):
    rounds = defaultdict(dict)
    with path.open() as log:
        for line in log:
            if not line.startswith('{"type": "trace.turn.decode",'):
                continue
            row = json.loads(line)
            key = (row["session"], row["generation"])
            index = row["round"]
            if type(index) is not int or index < 0 or index in rounds[key]:
                raise ValueError("duplicate or invalid native decode round")
            rounds[key][index] = {
                "round": index, "prompt_tokens": row["prompt_tokens"], "generated_tokens": row["generated_tokens"],
                "reasoning_tokens": row["reasoning_tokens"], "stop_reason": row["stop_reason"],
                "reused_prefix_tokens": row.get("reused_prefix_tokens", 0),
                "built_prefix_tokens": row.get("built_prefix_tokens", 0),
                "pack_ms": elapsed(row["pack_started_ns"], row["prefill_started_ns"]),
                "prefill_to_first_token_ms": elapsed(row["prefill_started_ns"], row["first_token_ns"]),
                "first_token_to_reasoning_close_ms": elapsed(row["first_token_ns"], row["reasoning_closed_ns"]),
                "reasoning_close_to_stop_ms": elapsed(row["reasoning_closed_ns"], row["decode_finished_ns"]),
                "total_decode_ms": elapsed(row["prefill_started_ns"], row["decode_finished_ns"]),
            }
    return {key: [rows[index] for index in sorted(rows)] for key, rows in rounds.items()}


def trace_row(path, receipt, server_trace, seen, decode_timing):
    rows = events(path) if path.is_file() else []
    commits = [row for row in rows if row["type"] == "input.committed"]
    item = {"case": receipt["case"], "client_commits": len(commits), "events_sha256": digest(path) if rows else None,
            "input_pcm_sha256": receipt["spoken_input_sha256"],
            "playback_acknowledged": receipt["playback_acknowledged"], "error": receipt["error"]}
    if len(commits) != 1:
        return {**item, "timing_status": "unresolved_client_commit"}
    commit, = commits
    generation = commit["generation"]
    timing = intervals_for_capture({"events": rows}, {generation}, server_trace, seen)
    trace, = timing["committed_turns"]

    def times(kind):
        return [row["monotonic_ns"] for row in rows if row.get("generation") == generation and row["type"] == kind]

    before_tools = [row for row in rows if row.get("generation") == generation and row["type"] == "response.tool.call"]
    outcomes = {row["id"]: row for row in rows if row.get("generation") == generation and row["type"] == "tool.result"}
    first_pcm = next(iter(times("client.first_pcm_received")), None)
    first_open = next(iter(times("client.playback_opened")), None)
    first_final = next(iter(times("response.text.final")), None)
    first_call = next(iter(before_tools), None)
    first_result = outcomes.get(first_call["id"]) if first_call else None
    last_result = max((outcomes[call["id"]]["monotonic_ns"] for call in before_tools if call["id"] in outcomes),
                      default=None)
    phases = server_trace[0][timing["session"]][generation]
    item.update(trace)
    item.update({
        "timing_status": "first_client_pcm_observed" if first_pcm is not None else "first_client_pcm_unobserved",
        "session": timing["session"],
        "calls": len(before_tools),
        "completed_tool_results": len(outcomes),
        "commit_to_encoder_start_ms": elapsed(phases["committed"], phases.get("encode_start")),
        "encoder_started_before_commit": phases.get("encode_start", phases["committed"]) < phases["committed"],
        "commit_to_first_call_ms": elapsed(commit["monotonic_ns"], first_call["monotonic_ns"] if first_call else None),
        "first_call_to_receipt_ms": elapsed(first_call["monotonic_ns"], first_result["monotonic_ns"]) if first_result else None,
        "last_receipt_to_final_ms": elapsed(last_result, first_final),
        "final_to_client_pcm_ms": elapsed(first_final, first_pcm),
        "first_client_pcm_before_final": bool(first_pcm is not None and first_final is not None and first_pcm < first_final),
        "commit_to_client_pcm_ms": elapsed(commit["monotonic_ns"], first_pcm),
        "first_client_pcm_to_player_open_ms": elapsed(first_pcm, first_open),
    })
    if rounds := decode_timing.get((timing["session"], generation)):
        item["decode_rounds"] = rounds
    return item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "run", "ledger", "server-log", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    panel = load_panel(args.panel)
    server_trace = load_server_timing(args.server_log)
    decode_timing = load_decode_timing(args.server_log)
    receipts = events(args.ledger)
    identifiers = [receipt["case"] for receipt in receipts]
    if len(identifiers) != len(set(identifiers)) or not set(identifiers) <= panel.keys():
        raise ValueError("replay ledger does not match the pinned case names")
    seen = set()
    rows = [trace_row(args.run / receipt["case"] / "events.jsonl", receipt, server_trace, seen, decode_timing)
            for receipt in receipts]
    totals = {}
    for label, selected in {
        "action_requested": [row for row in rows if panel[row["case"]].expected_tool],
        "conversational": [row for row in rows if panel[row["case"]].expected_tool is None],
    }.items():
        fields = sorted({key for row in selected for key, value in row.items()
                         if key.endswith("_ms") and value is not None})
        medians = {}
        for field in fields:
            values = [row[field] for row in selected if row.get(field) is not None]
            medians[field] = {"observed": len(values), "median": median(values)}
        totals[label] = {"attempted": len(selected), "timing_status": dict(Counter(row["timing_status"] for row in selected)),
                         "observed_interval_ms": medians}
    result = {
        "scope": "Same-host client and server monotonic traces. PCM arrival and player opening are software events. "
                 "Medians describe observed intervals. The status counts retain missing output.",
        "planned_cases": len(panel), "attempted_cases": len(rows), "panel_sha256": digest(args.panel),
        "replay_ledger_sha256": digest(args.ledger), "server_log_sha256": digest(args.server_log),
        "groups": totals, "cases": rows,
    }
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
