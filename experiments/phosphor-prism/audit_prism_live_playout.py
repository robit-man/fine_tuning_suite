"""Attribute production Prism playout using the client and server monotonic clocks."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median

from compare_prism_candor import SERVER_INTERVALS, digest, elapsed, intervals_for_capture, load_server_timing, write


_CLIENT_INTERVALS = {
    "commit_ack_to_reply_text_ms": ("input.committed", "response.text.final"),
    "commit_ack_to_pcm_received_ms": ("input.committed", "client.first_pcm_received"),
    "commit_ack_to_player_open_ms": ("input.committed", "client.playback_opened"),
    "reply_text_to_pcm_received_ms": ("response.text.final", "client.first_pcm_received"),
    "pcm_received_to_player_open_ms": ("client.first_pcm_received", "client.playback_opened"),
}


def playout_state(client):
    if "playback.acknowledged" in client:
        return "playback_acknowledged"
    if "response.cancel" in client or client.get("response.done", {}).get("status") == "cancelled":
        return "cancelled_after_pcm" if "client.first_pcm_received" in client else "cancelled_before_pcm"
    if "client.first_pcm_received" in client:
        return "pcm_without_playback_acknowledgement"
    if "response.done" in client:
        return "finished_without_pcm"
    return "pending_at_capture_end"


def audit(client_events, server_trace):
    by_generation = defaultdict(dict)
    counts = defaultdict(Counter)
    route_events = []
    meaningful = {"input.committed", "response.text.final", "client.first_pcm_received", "client.playback_opened",
                  "playback.acknowledged", "response.cancel", "response.done", "client.playback_aborted"}
    for row in client_events:
        kind = row["type"]
        if kind == "client.audio_route":
            route_events.append({name: row[name] for name in ("source", "sink")})
        elif kind in meaningful:
            generation = row["generation"]
            if kind in by_generation[generation]:
                raise ValueError(f"duplicate {kind} for generation {generation}")
            by_generation[generation][kind] = row
        elif kind in {"response.tool.call", "tool.result"}:
            counts[row["generation"]][kind] += 1
    if len(route_events) != 1:
        raise ValueError("supply one capture of a stable client audio route")
    commits = {generation for generation, items in by_generation.items() if "input.committed" in items}
    matched = intervals_for_capture({"events": client_events}, commits, server_trace, set())
    session = matched["session"]
    phases = server_trace[0][session]
    server_commits = {generation for generation, marks in phases.items() if "committed" in marks}
    rows = []
    for server in matched["committed_turns"]:
        generation = server["generation"]
        client = by_generation[generation]
        marks = phases[generation]
        stamps = {kind: row["monotonic_ns"] for kind, row in client.items()}
        server_commit = marks["committed"]
        model_start, reply = marks.get("model_start"), marks.get("reply_ready")
        active_start = max(server_commit, model_start) if model_start is not None else None
        model_ms = elapsed(active_start, reply)
        server_before_pcm_ms = server.get("commit_to_server_pcm_ms")
        client_stats = {label: elapsed(stamps.get(start), stamps.get(stop))
                        for label, (start, stop) in _CLIENT_INTERVALS.items()}
        rows.append({
            "generation": generation, "outcome": playout_state(client),
            "input_audio_verified": "audio" in server,
            "tool_call_events": counts[generation]["response.tool.call"],
            "tool_result_events": counts[generation]["tool.result"],
            "post_commit_model_to_validated_reply_ms": model_ms,
            "post_commit_model_fraction_to_first_server_pcm": (
                model_ms / server_before_pcm_ms
                if model_ms is not None and server_before_pcm_ms and model_ms <= server_before_pcm_ms else None
            ),
            "model_started_before_server_commit": model_start < server_commit if model_start is not None else None,
            "commit_ack_to_playback_abort_ms": elapsed(stamps["input.committed"], stamps.get("client.playback_aborted")),
            **{field: server.get(field) for field in SERVER_INTERVALS},
            **client_stats,
        })
    summary = {}
    for name in ("post_commit_model_to_validated_reply_ms", "post_commit_model_fraction_to_first_server_pcm",
                 *SERVER_INTERVALS, *_CLIENT_INTERVALS):
        values = [row[name] for row in rows if row[name] is not None]
        if values:
            summary[name] = {"count": len(values), "median": median(values), "min": min(values), "max": max(values)}
    return {
        "scope": "Observed production route. Client PCM and player opening are software milestones. "
                 "There is no independently timed acoustic recording or fixed trial registration.",
        "route": route_events[0], "session": session,
        "committed": len(commits), "outcomes": dict(Counter(row["outcome"] for row in rows)),
        "server_commits_without_client_ack": sorted(server_commits - commits),
        "model_started_before_commit": sum(row["model_started_before_server_commit"] is True for row in rows),
        "player_opened_under_3_seconds": sum(
            row["commit_ack_to_player_open_ms"] is not None and row["commit_ack_to_player_open_ms"] < 3000
            for row in rows
        ),
        "observed_stage_summary": summary, "generations": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("client", "server", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    with args.client.open() as log:
        client = [json.loads(line) for line in log]
    result = audit(client, load_server_timing(args.server))
    write(args.output, {**result, "client_sha256": digest(args.client), "server_sha256": digest(args.server)})


if __name__ == "__main__":
    main()
