"""Locate Prism acoustic horizon delays using the deployed server and client traces."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from statistics import median


def checked_artifact(directory, receipt, name):
    path = (directory / name).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise ValueError(f"trace artifact outside its case: {path}")
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != receipt["raw_artifacts"][name]:
        raise ValueError(f"trace artifact changed: {path}")
    return raw


def server_trace(path):
    raw = path.read_bytes()
    generations = defaultdict(list)
    for line in raw.splitlines():
        # The server mixes startup diagnostics with structured timing records.
        if not line.startswith(b'{"type": "trace.turn.timing"'):
            continue
        event = json.loads(line)
        generations[event["session"], event["generation"]].append(event)
    return generations, sha256(raw).hexdigest()


def first_stamps(events, field):
    stamps = {}
    for event in sorted(events, key=lambda row: row["monotonic_ns"]):
        stamps.setdefault(event[field], event["monotonic_ns"])
    return stamps


def elapsed_ms(start, end):
    if start is not None and end is not None:
        return round((end - start) / 1e6, 3)
    return None


def between_rounds(calls, results):
    pending = set()
    previous_result = None
    gaps = []
    for event in sorted([*calls, *results], key=lambda row: row["monotonic_ns"]):
        stamp = event["monotonic_ns"]
        if event["type"] == "response.tool.call":
            if not pending and previous_result is not None:
                gaps.append(elapsed_ms(previous_result, stamp))
            pending.add(event["id"])
        elif event["id"] in pending:
            pending.remove(event["id"])
            previous_result = stamp
    return gaps


def before_final_budget(start, end, model_start, final, calls, results):
    """Account for observed tool waits without summing overlapping calls."""
    stop = final if final is not None else end
    if model_start is None or not start <= stop <= end or model_start > stop:
        return None
    active = max(model_start, start)

    seen, pending, boundaries = set(), {}, []
    for event in sorted([*calls, *results], key=lambda row: row["monotonic_ns"]):
        stamp = event["monotonic_ns"]
        if stamp > stop:
            break
        key = event["id"], event["name"]
        if event["type"] == "response.tool.call":
            if key[0] in seen:
                return None
            seen.add(key[0])
            pending[key] = stamp
        elif key not in pending:
            return None
        else:
            boundaries.append((pending.pop(key), stamp))
    boundaries.extend((called, stop) for called in pending.values())
    clock, waited = active, 0
    for called, returned in sorted(boundaries):
        begin, finish = max(called, clock), min(returned, stop)
        if finish > begin:
            waited += finish - begin
            clock = finish
    return {
        "commit_to_model_entry_ms": elapsed_ms(start, active),
        "tool_outstanding_ms": elapsed_ms(0, waited),
        "after_model_entry_to_final_or_cut_ms": elapsed_ms(active, stop),
        "after_model_entry_without_outstanding_tool_ms": elapsed_ms(active, stop - waited),
        "after_final_to_cut_ms": elapsed_ms(stop, end),
        "tools_outstanding_at_final_or_cut": len(pending),
    }


def turn_timing(turn, raw_events, trace):
    generation, start, end = (turn[key] for key in ("generation", "commit_ns", "observation_end_ns"))
    client = [event for event in raw_events[turn["start_event_index"]:]
              if event.get("generation") == generation and start <= event["monotonic_ns"] <= end]
    server = first_stamps((event for event in trace if event["monotonic_ns"] <= end), "phase")
    stamps = first_stamps(client, "type")
    calls = [event for event in client if event["type"] == "response.tool.call"]
    results = [event for event in client if event["type"] == "tool.result"]
    distinct_calls = Counter(event["id"] for event in calls)
    distinct_results = Counter(event["id"] for event in results)
    result_by_id = {event["id"]: event for event in results}
    tool_rounds = []
    for call in calls:
        result = result_by_id.get(call["id"])
        if (distinct_calls[call["id"]] == distinct_results[call["id"]] == 1
                and result["name"] == call["name"] and result["monotonic_ns"] >= call["monotonic_ns"]):
            tool_rounds.append(elapsed_ms(call["monotonic_ns"], result["monotonic_ns"]))

    final = stamps.get("response.text.final")
    pcm = stamps.get("client.first_pcm_received")
    last_result = max((event["monotonic_ns"] for event in results), default=None)
    if turn.get("cancelled_while_pending"):
        outcome = "verified_pending_cancel"
    elif turn.get("completed_playback"):
        outcome = "completed_playback"
    elif stamps.get("response.speech_error") is not None:
        outcome = "speech_error"
    elif pcm is not None:
        outcome = "pcm_without_completed_playback"
    elif final is not None or "response.done" in stamps:
        outcome = "response_finished_without_pcm"
    elif last_result is not None:
        outcome = "tool_result_without_final_response"
    elif calls:
        outcome = "tool_call_without_result"
    else:
        outcome = "commit_without_visible_response"

    return {
        "outcome": outcome,
        "commit_ns": start,
        "observation_end_ns": end,
        "server_commit_trace_linked": "committed" in server,
        "tool_calls": len(calls),
        "tool_results": len(results),
        "client_call_to_result_ms": tool_rounds,
        "client_result_to_next_call_ms": between_rounds(calls, results),
        "provider_execution_ms": [elapsed_ms(row["start_monotonic_ns"], row["result_monotonic_ns"])
                                  for row in turn["executions"] if row.get("model_native")
                                  and row["status"] != "cancelled" and "start_monotonic_ns" in row],
        "before_final_budget": before_final_budget(start, end, server.get("model_start"), final, calls, results),
        "elapsed_ms": {
            "commit_to_observation_end": elapsed_ms(start, end),
            "server_commit_to_model_start": elapsed_ms(server.get("committed"), server.get("model_start")),
            "server_audio_encode": elapsed_ms(server.get("encode_start"), server.get("encode_end")),
            "model_start_to_first_client_call": elapsed_ms(server.get("model_start"), stamps.get("response.tool.call")),
            "commit_to_first_client_call": elapsed_ms(start, stamps.get("response.tool.call")),
            "commit_to_last_client_result": elapsed_ms(start, last_result),
            "last_client_result_to_final_text": elapsed_ms(last_result, final),
            "last_client_result_to_observation_end": elapsed_ms(last_result, end),
            "commit_to_final_text": elapsed_ms(start, final),
            "final_text_to_first_server_pcm": elapsed_ms(final, server.get("first_nonzero_pcm")),
            "first_server_pcm_to_client_pcm": elapsed_ms(server.get("first_nonzero_pcm"), pcm),
            "client_pcm_to_playback_ack": elapsed_ms(pcm, stamps.get("playback.acknowledged")),
        },
    }


def stats(values):
    return {"n": len(values), "median_ms": round(median(values), 3), "max_ms": max(values)}


def deadline_budget(rows, timeout):
    expired = [row for row in rows if row["case_error"] == "Prism did not acknowledge playback"
               and row["outcome"] not in {"completed_playback", "verified_pending_cancel"}
               and row["elapsed_ms"]["commit_to_observation_end"] >= timeout * 1_000]
    complete = [row["before_final_budget"] for row in expired if row["before_final_budget"] is not None]
    result = {"timeout_seconds": timeout, "expired_turns": len(expired), "turns_with_budget": len(complete),
              "outcomes": dict(Counter(row["outcome"] for row in expired))}
    if complete:
        result["timing"] = {key: stats([row[key] for row in complete]) for key in complete[0] if key.endswith("_ms")}
        result["turns_with_tool_outstanding_at_final_or_cut"] = sum(
            row["tools_outstanding_at_final_or_cut"] > 0 for row in complete)
        observed = sum(row["commit_to_model_entry_ms"] + row["after_model_entry_to_final_or_cut_ms"]
                       + row["after_final_to_cut_ms"] for row in complete)
        result["pooled_fraction_with_tool_outstanding"] = (
            sum(row["tool_outstanding_ms"] for row in complete) / observed if observed else None)
    return result


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["outcome"]].append(row)
    round_metrics = ("client_call_to_result_ms", "client_result_to_next_call_ms", "provider_execution_ms")
    return {outcome: {
        "turns": len(turns),
        "turns_with_server_commit_trace": sum(row["server_commit_trace_linked"] for row in turns),
        "tool_calls": sum(row["tool_calls"] for row in turns),
        "tool_results": sum(row["tool_results"] for row in turns),
        "round_timing": {name: stats(values) for name in round_metrics
                         if (values := [value for row in turns for value in row[name]])},
        "elapsed_ms": {name: stats(values) for name in turns[0]["elapsed_ms"]
                       if (values := [row["elapsed_ms"][name] for row in turns if row["elapsed_ms"][name] is not None])},
    } for outcome, turns in sorted(groups.items())}


def audit(capture, server_log):
    # Only atomic final case receipts enter the cut.
    receipts = sorted(capture.glob("*/receipt.json"))
    identity_raw = (capture / "capture-identity.json").read_bytes()
    identity = json.loads(identity_raw)
    generations, log_sha = server_trace(server_log)
    rows, case_evidence = [], {}
    counts = Counter()
    for path in receipts:
        case = path.parent.name
        raw = path.read_bytes()
        receipt = json.loads(raw)
        if (receipt["runtime_id"], receipt["panel_sha256"]) != (identity["runtime_id"], identity["panel_sha256"]):
            raise ValueError(f"foreign capture: {path}")
        case_evidence[case] = {"receipt_sha256": sha256(raw).hexdigest(), "trace_sha256": {}}
        event_files = {}
        for index, turn in enumerate(receipt["turns"], 1):
            if turn.get("not_attempted"):
                counts["skipped_later_turns"] += 1
                continue
            counts["attempted_turns"] += 1
            if turn.get("generation") is None:
                counts["attempted_without_commit"] += 1
                continue
            name = turn["events_artifact"]
            if name not in event_files:
                event_files[name] = [json.loads(line) for line in checked_artifact(path.parent, receipt, name).splitlines()]
                case_evidence[case]["trace_sha256"][name] = receipt["raw_artifacts"][name]
            if turn["executions"]:
                provider = turn["provider_artifact"]
                if provider not in case_evidence[case]["trace_sha256"]:
                    checked_artifact(path.parent, receipt, provider)
                    case_evidence[case]["trace_sha256"][provider] = receipt["raw_artifacts"][provider]
            trace = generations.get((turn["client_session"], turn["generation"]), ())
            rows.append({"case": case, "turn": index, "session": turn["client_session"], "generation": turn["generation"],
                         "case_error": receipt.get("error"), **turn_timing(turn, event_files[name], trace)})
    return {
        "capture": str(capture), "capture_identity_sha256": sha256(identity_raw).hexdigest(),
        "runtime_id": identity["runtime_id"], "panel_sha256": identity["panel_sha256"],
        "server_log": str(server_log), "server_log_sha256": log_sha,
        "cases_captured": len(receipts), "cases": case_evidence,
        "counts": {"committed_turns": len(rows), **counts}, "outcomes": summarize(rows),
        "deadline_budget": deadline_budget(rows, identity["timeout"]), "turns": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--server-log", type=Path, required=True, help="Frozen copy of the native server timing log")
    args = parser.parse_args()
    print(json.dumps(audit(args.capture.resolve(), args.server_log.resolve()), indent=2))
