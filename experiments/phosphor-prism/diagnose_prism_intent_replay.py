"""Locate observed failures in a sealed paired production-client replay."""

import argparse
from collections import Counter
from hashlib import file_digest
import json
from pathlib import Path
import re

from replay_prism_deployed_tools import events
from tool_intent_panel import load_panel
from training_suite.sophon_runtime import _tool_validators


_ERROR_START = re.compile(r"Native acoustic generation (\d+) failed$")
_EXCEPTION = re.compile(r"([\w.]+(?:Error|Exception)): (.+)$")


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def index(rows):
    by_case = {row["case"]: row for row in rows}
    if len(rows) != len(by_case):
        raise ValueError("duplicate canonical replay case")
    return by_case


def read_worker_timing(paths):
    """Index server traces and associate only an adjacent, generation-matched traceback."""
    timing = {}
    for path in paths:
        pending = None
        in_traceback = False
        with path.open(errors="replace") as stream:
            for line in stream:
                line = line.rstrip()
                if line.startswith('{"type": "trace.turn.timing"'):
                    row = json.loads(line)
                    key = row["session"], row["generation"]
                    trace = timing.setdefault(key, {"phases": {}})
                    trace["phases"][row["phase"]] = row["monotonic_ns"]
                    pending = key if row["phase"] == "worker_error" else None
                    in_traceback = False
                elif pending is not None:
                    if match := _ERROR_START.fullmatch(line):
                        in_traceback = not in_traceback and int(match[1]) == pending[1]
                        if not in_traceback:
                            pending = None
                    elif in_traceback and (match := _EXCEPTION.fullmatch(line)):
                        timing[pending]["exception"] = {"type": match[1], "message": match[2]}
                        pending = None
                    elif not in_traceback and line:
                        pending = None
    return timing


def worker_outcome(rows, timing):
    sessions = {row["session"] for row in rows if row["type"] == "client.trace_session"}
    commits = [row["generation"] for row in rows if row["type"] == "input.committed"]
    if len(sessions) != 1 or len(commits) != 1:
        return {"state": "unmatched"}
    session, = sessions
    generation, = commits
    trace = timing.get((session, generation))
    if trace is None:
        return {"state": "unmatched"}
    phases = trace["phases"]
    if "worker_error" in phases:
        state = "worker_error"
    elif "worker_done" in phases:
        state = "worker_done"
    elif "connection_closed" in phases:
        state = "connection_closed_without_worker_terminal"
    elif "interrupted" in phases:
        state = "interrupted_without_worker_terminal"
    else:
        state = "worker_terminal_unobserved"
    return {"state": state, **trace}


def diagnosis(case, rows, replay, validators):
    commits = {row["generation"]: row["monotonic_ns"] for row in rows if row["type"] == "input.committed"}
    all_calls = [row for row in rows if row["type"] == "response.tool.call"]
    completed = all(replay[key] for key in ("playback_drained", "playback_acknowledged", "nonzero_speaker_pcm"))
    if any(call["generation"] not in commits or call["monotonic_ns"] < commits[call["generation"]]
           for call in all_calls):
        return {"stage": "uncommitted_tool_event", "completed_speaker": completed}
    if len(commits) != 1:
        return {"stage": "unresolved_turn_boundary", "completed_speaker": completed}
    generation, = commits
    selected, successful = [], set()
    results = {}
    repeated_success = 0
    call_keys = {}
    for row in rows:
        if row.get("generation") != generation:
            continue
        if row["type"] == "response.tool.call":
            key = row["name"], json.dumps(row.get("arguments"), sort_keys=True, separators=(",", ":"))
            if row["id"] in call_keys:
                raise ValueError("duplicate native call ID")
            call_keys[row["id"]] = key
            repeated_success += key in successful
            selected.append(row)
        elif row["type"] == "tool.result":
            if row["id"] not in call_keys or row["name"] != call_keys[row["id"]][0] or row["id"] in results:
                raise ValueError("unmatched or repeated native tool receipt")
            results[row["id"]] = row
            if row["status"] == "ok":
                successful.add(call_keys[row["id"]])

    target = case.expected_tool
    correct_calls = [call for call in selected if call["name"] == target]
    schema_calls = [call for call in correct_calls if validators[target].is_valid(call.get("arguments"))]
    successful_receipts = [receipt for call in schema_calls if (receipt := results.get(call["id"]))
                           and receipt["status"] == "ok" and isinstance(receipt.get("data"), dict)]
    correct_result = case.expected_result is None or any(
        type(receipt["data"].get("result")) in (int, float) and receipt["data"]["result"] == case.expected_result
        for receipt in successful_receipts
    )

    if target is None:
        stage = ("unrequested_tool" if selected else
                 "no_tool_speaker_completed" if completed else "no_completed_speaker_playback")
    elif not selected:
        stage = "no_native_tool"
    elif selected[0]["name"] != target:
        stage = "wrong_first_tool"
    elif not validators[target].is_valid(selected[0].get("arguments")):
        stage = "first_tool_arguments_invalid"
    elif not successful_receipts:
        stage = "no_successful_expected_receipt"
    elif not correct_result:
        stage = "incorrect_arithmetic_receipt"
    elif not completed:
        stage = "no_completed_speaker_playback"
    else:
        stage = "independent_effect_and_audio_review_required"
    return {
        "stage": stage, "completed_speaker": completed, "native_calls": len(selected),
        "first_tool": selected[0]["name"] if selected else None,
        "any_expected_tool": bool(correct_calls),
        "expected_receipt_success": bool(successful_receipts),
        "repeated_calls_after_success": repeated_success,
        "final_text_event": any(row["type"] == "response.text.final" and row.get("generation") == generation
                                for row in rows),
        "first_client_pcm_event": any(row["type"] == "client.first_pcm_received"
                                      and row.get("generation") == generation for row in rows),
    }


def run(args):
    panel = load_panel(args.panel)
    lexical_file = args.run / "frozen-input-asr.jsonl"
    catalog = args.run / "deployed-portal-catalog.json"
    validators = _tool_validators(json.loads(catalog.read_text())["tools"])
    lexical = index(events(lexical_file))
    if lexical.keys() != panel.keys():
        raise ValueError("frozen input lexical screen differs from the replay panel")
    output = {
        "scope": "Observed event order and independent source-recording ASR, which does not show what Prism perceived.",
        "source_sha256": {"panel": sha256(args.panel), "lexical": sha256(lexical_file), "catalog": sha256(catalog)},
        "arms": {},
    }
    for arm in ("parent", "candidate"):
        folder = args.run / arm
        replay_file = folder / "replay.jsonl"
        logs = [path for path in (args.run / "admission-recovery" / f"first-{arm}-process" / f"{arm}-model.log",
                                  args.run / f"{arm}-model.log") if path.is_file()]
        timing = read_worker_timing(logs)
        replays = index(events(replay_file))
        if replays.keys() != panel.keys():
            raise ValueError(f"{arm} lacks canonical outcomes for the complete frozen panel")
        details = {}
        for name, case in panel.items():
            replay = replays[name]
            if replay["spoken_input_sha256"] != lexical[name]["pcm_sha256"]:
                raise ValueError(f"frozen input recording changed for {name}")
            trace = folder / name / "events.jsonl"
            rows = events(trace)
            details[name] = {
                **diagnosis(case, rows, replay, validators), "worker": worker_outcome(rows, timing),
                "expected_tool": case.expected_tool, "affect": case.affect,
                "source_word_error_rate": lexical[name]["wer"], "trace_sha256": sha256(trace),
            }
        output["arms"][arm] = {
            "replay_sha256": sha256(replay_file), "cases": details,
            "worker_trace_sources": [{"path": str(path), "sha256": sha256(path)} for path in logs],
            "stages": Counter(row["stage"] for row in details.values()),
            "exact_source_asr_stages": Counter(row["stage"] for row in details.values()
                                              if row["source_word_error_rate"] == 0),
            "cases_with_repeated_successful_call": sum(int(row.get("repeated_calls_after_success", 0) > 0)
                                                       for row in details.values()),
        }
    transitions = Counter()
    for name in panel:
        before, after = (output["arms"][arm]["cases"][name]["stage"] for arm in ("parent", "candidate"))
        transitions[before, after] += 1
    output["paired_stage_transitions"] = [
        {"parent": before, "candidate": after, "count": count} for (before, after), count in sorted(transitions.items())
    ]
    parent, candidate = (output["arms"][arm]["cases"] for arm in ("parent", "candidate"))
    playback_losses = [name for name in panel if parent[name]["stage"] == "independent_effect_and_audio_review_required"
                       and candidate[name]["stage"] == "no_completed_speaker_playback"]
    output["candidate_playback_losses_after_expected_receipt"] = {
        "cases": playback_losses,
        "worker_states": Counter(candidate[name]["worker"]["state"] for name in playback_losses),
        "missing_final_text_event": sum(not candidate[name]["final_text_event"] for name in playback_losses),
        "missing_first_client_pcm_event": sum(not candidate[name]["first_client_pcm_event"]
                                              for name in playback_losses),
    }
    with args.output.open("x") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("panel", "run", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    run(parser.parse_args())
