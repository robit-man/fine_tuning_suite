"""Replay pinned speech through the Egg's running Phosphor microphone service."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
import socket
import stat
import subprocess
import time


UNIT = "_SYSTEMD_USER_UNIT=sophon9b-ornith.service"
TERMINAL = {"turn_complete", "turn_failed"}


def journal(*options):
    output = subprocess.check_output(
        ["journalctl", UNIT, "--no-pager", "--output=json", *options], text=True,
    )
    return [json.loads(line) for line in output.splitlines()]


def voice_event(entry):
    message = entry.get("MESSAGE")
    if not isinstance(message, str) or not message.startswith('{"event":'):
        return None
    return {
        **json.loads(message), "journal_cursor": entry["__CURSOR"],
        "monotonic_us": int(entry["__MONOTONIC_TIMESTAMP"]),
        "realtime_us": int(entry["__REALTIME_TIMESTAMP"]),
    }


def runtime():
    events = [event for row in journal("--since=15 minutes ago") if (event := voice_event(row))]
    sockets = [event for event in events if event["event"] == "voice_validation_ready"
               and Path(event["socket"]).is_socket()]
    if len(sockets) != 1:
        raise RuntimeError("require exactly one freshly started deployed voice validation socket")
    endpoint = Path(sockets[0]["socket"])
    if endpoint.parent.parent != Path("/tmp") or not endpoint.parent.name.startswith("phosphor-voice-check-"):
        raise RuntimeError("unexpected live validation socket path")
    if not stat.S_ISSOCK(endpoint.lstat().st_mode) or stat.S_IMODE(endpoint.parent.stat().st_mode) != 0o700:
        raise RuntimeError("live validation socket is not private")
    if sockets[0]["frame_bytes"] != 640:
        raise RuntimeError("unexpected PCM clock")
    model = next(item for item in reversed(events) if item["event"] == "voice_ready")
    route = next(item for item in reversed(events) if item["event"] == "listening")
    if model["backplane"] != "ornith-1.5-9b" or model["catalog_size"] < 54:
        raise RuntimeError("expected the production Ornith model with the full tool catalog")
    return endpoint, {"model": model, "route": route}


def pin_cases(panel, pcm, pairs):
    manifest = json.loads((pcm / "manifest.json").read_text())
    source = panel.read_bytes()
    if hashlib.sha256(source).hexdigest() != manifest["panel_sha256"]:
        raise ValueError("utterance panel digest changed")
    rows = json.loads(source)
    recordings = [json.loads(line) for line in (pcm / "inputs.jsonl").read_text().splitlines()]
    digests = {recording["case"]: recording for recording in recordings}
    if len(digests) != len(recordings) or len(digests) != 2 * len(rows):
        raise ValueError("PCM inventory does not match the panel")

    families = defaultdict(list)
    for row in rows:
        families[row["expected_tool"]].append(row)
    for family in families.values():
        family.sort(key=lambda row: hashlib.sha256(row["id"].encode()).digest())
    if pairs % len(families):
        raise ValueError("pair count must balance the requested-tool families")
    quota = pairs // len(families)
    if any(len(family) < quota for family in families.values()):
        raise ValueError("each requested-tool family needs the same number of pairs")
    chosen = []
    for i in range(quota):
        for family in sorted(families):
            row = families[family][i]
            for variant in ("converse", "act"):
                name = f"{row['id']}-{variant}"
                recording = digests[name]
                audio = (pcm / f"{name}.pcm").read_bytes()
                if len(audio) != 2 * recording["frames"] or hashlib.sha256(audio).hexdigest() != recording["sha256"]:
                    raise ValueError(f"PCM integrity failure for {name}")
                chosen.append({
                    "case": name, "pair": row["id"], "affect": row["affect"], "variant": variant,
                    "prompt": row["no_tool" if variant == "converse" else "with_tool"],
                    "expected_tool": row["expected_tool"] if variant == "act" else None,
                    "expected_result": row.get("expected_result") if variant == "act" else None,
                    "sha256": recording["sha256"], "pcm": audio,
                })
    chosen.sort(key=lambda row: hashlib.sha256(("egg-production-v1\0" + row["case"]).encode()).digest())
    return manifest, chosen


def inject(endpoint, audio, *, trailing_seconds=1.5):
    data = audio + bytes(round(trailing_seconds * 32_000))
    with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sender:
        sender.settimeout(2)
        start_ns = time.monotonic_ns()
        for index, offset in enumerate(range(0, len(data), 640)):
            sender.sendto(data[offset:offset + 640].ljust(640, b"\0"), str(endpoint))
            deadline_ns = start_ns + (index + 1) * 20_000_000
            time.sleep(max(0, deadline_ns - time.monotonic_ns()) / 1e9)
    return start_ns


def turn_boundary(events):
    commits = [event["generation"] for event in events if event["event"] == "turn_committed"]
    terminal = [event for event in events if event["event"] in TERMINAL]
    if len(commits) == 1 and len(terminal) == 1 and terminal[0].get("generation") == commits[0]:
        return commits, terminal[0]
    return commits, None


def drained_terminal(events):
    """Find the final terminal after all prior committed generations have drained or barged."""
    active = set()
    latest = None
    terminal = None
    for row in events:
        event, generation = row["event"], row.get("generation")
        if event == "turn_committed":
            latest = generation
            active.add(generation)
            terminal = None
        elif event in TERMINAL or event == "barge_in":
            if generation in active:
                active.remove(generation)
                if generation == latest and event in TERMINAL:
                    terminal = row
    return terminal if not active else None


def play_case(endpoint, audio, timeout, drain_timeout, *, drain_superseded=False):
    cursor = journal("-n", "1")[-1]["__CURSOR"]
    inject(endpoint, audio)
    events = []
    deadline_us = time.monotonic_ns() // 1000 + round(timeout * 1_000_000)
    drain_until_us = deadline_us + round(drain_timeout * 1_000_000)
    while True:
        for entry in journal("--after-cursor", cursor):
            cursor = entry["__CURSOR"]
            if event := voice_event(entry):
                events.append(event)
        commits, terminal = turn_boundary(events)
        if drain_superseded and terminal is None:
            terminal = drained_terminal(events)
        if terminal is not None:
            return events, terminal["monotonic_us"] > deadline_us
        if (len(commits) > 1 and not drain_superseded) or time.monotonic_ns() // 1000 >= drain_until_us:
            return events, time.monotonic_ns() // 1000 >= deadline_us
        time.sleep(.6)


def assess(case, events, deadline_expired=False):
    commits, terminal = turn_boundary(events)
    all_calls = [name for event in events if event["event"] == "tool_call" for name in event["names"]]
    raw_proposals = [call["name"] for event in events if event["event"] == "voice_native_decision"
                     and event.get("committed") is True and event.get("generation") in commits
                     for call in event.get("calls", ())]
    result = {key: value for key, value in case.items() if key != "pcm"}
    result.update(committed_generations=commits, native_calls=[], returned_success=False,
                  all_native_calls=all_calls, raw_committed_tool_proposals=raw_proposals, completed_speaker_reply=False,
                  unexpected_dispatch=case["expected_tool"] is None and bool(all_calls),
                  unexpected_call=case["expected_tool"] is None and bool(all_calls or raw_proposals),
                  exact_effect_verified=False, missed_replay_deadline=deadline_expired,
                  terminal_event=terminal["event"] if terminal else None,
                  terminal_error=terminal.get("error_type") if terminal else None,
                  failure_stage=terminal.get("failure_stage") if terminal else None)
    if len(commits) != 1:
        result["diagnosis"] = "no_commit" if not commits else "multiple_commits"
        return result
    turn = [event for event in events if event.get("generation") == commits[0]]
    committed_tools = sorted({
        name for event in turn if event["event"] == "voice_model_request" and event.get("committed")
        for name in event.get("tools", [])
    })
    calls = [name for event in turn if event["event"] == "tool_call" for name in event["names"]]
    receipts = [{"name": event["name"], "status": event["status"]} for event in turn if event["event"] == "tool_result"]
    generated = next((event for event in turn if event["event"] == "first_generated_pcm"), None)
    pcm = next((event for event in turn if event["event"] == "first_non_silent_pcm" and event.get("speaker_stream")), None)
    finished = terminal is not None and terminal["event"] == "turn_complete"
    transcript = next((event.get("transcript") for event in turn if event["event"] == "voice_transcript"), None)
    reply = [event["text"] for event in turn if event["event"] == "voice_reply_prepared"]
    tool = case["expected_tool"]
    expected = [tool] if tool else []
    selection_ok = calls == expected
    receipt_ok = not tool or receipts == [{"name": tool, "status": "ok"}]
    synthesis_errors = [event.get("error_type") for event in turn if event["event"] == "voice_synthesis_failed"]
    diagnostics = (
        "unrequested_native_call" if result["unexpected_call"] else
        "wrong_native_tool_selection" if not selection_ok else
        "unsuccessful_or_ambiguous_receipt" if not receipt_ok else
        "no_completed_speaker_playback" if not (pcm and finished) else
        "completed_after_replay_deadline" if deadline_expired else
        "exact_effect_requires_independent_review" if tool else
        "no_tool_with_completed_speaker_playback"
    )
    result.update(transcript=transcript, final_reply=reply, exposed_tool_names=committed_tools,
                  native_calls=calls, receipts=receipts,
                  extra_native_calls=list((Counter(calls) - Counter(expected)).elements()),
                  returned_success=bool(tool and selection_ok and receipt_ok),
                  completed_speaker_reply=bool(pcm and finished),
                  synthesis_error_types=synthesis_errors,
                  reasoning_rebuffers=sum(event["event"] == "reasoning_playback_rebuffered" for event in turn),
                  commit_to_first_generated_pcm_seconds=generated["after_turn_commit_s"] if generated else None,
                  commit_to_first_speaker_pcm_seconds=pcm["after_turn_commit_s"] if pcm else None,
                  diagnosis=diagnostics)
    decisions = [event for event in turn if event["event"] == "voice_native_decision" and event.get("committed")]
    proposals = {(call["name"], call["id_sha256"]) for event in decisions for call in event["calls"]}
    issued = [call for event in turn if event["event"] == "tool_call" for call in event.get("calls", ())]
    receipt_ids = {(event["name"], event["id_sha256"]) for event in turn if event["event"] == "tool_result"
                   and event["status"] == "ok" and "id_sha256" in event}
    result["model_call_decisions"] = decisions
    result["attributed_model_dispatches"] = [
        {**call, "successful_receipt": key in receipt_ids}
        for call in issued if (key := (call["name"], call["id_sha256"])) in proposals
    ]
    result["native_auto_decision_observed"] = any(event.get("tool_choice") == "auto" for event in decisions)
    commit_us = next(event.get("monotonic_us") for event in turn if event["event"] == "turn_committed")
    if commit_us is not None:
        stages = {}
        for event in turn:
            name = event["event"]
            if name in {"voice_transcript", "tool_call", "tool_result", "voice_reply_prepared",
                        "voice_synthesis_failed", "turn_complete", "turn_failed"}:
                stages.setdefault(name, []).append(round((event["monotonic_us"] - commit_us) / 1_000_000, 3))
        result["stage_seconds_after_commit"] = stages
    return result


def run(args):
    manifest, cases = pin_cases(args.panel, args.pcm, args.pairs)
    if args.case:
        selected = set(args.case)
        cases = [case for case in cases if case["case"] in selected]
        if len(cases) != len(selected):
            raise ValueError("selected cases must be in the pinned replay cohort")
    endpoint, provenance = runtime()
    args.out.mkdir(mode=0o700)
    if args.verify_effects:
        from egg_intent_effects import assess_effect, host_observation

    if args.speaker_monitor:
        from replay_egg_duplex_barge import SpeakerMonitor

    start = {
        "configuration": provenance, "source": manifest, "planned_cases": len(cases),
        "input_path": "private PCM socket of the running production Phosphor microphone service",
        "output_path": "configured production speaker stream with sink monitor capture"
        if args.speaker_monitor else "configured production speaker stream",
        "post_input_deadline_seconds": args.timeout,
        "passive_terminal_drain_seconds": args.drain_timeout,
        "tool_effect_scope": (
            "native arguments and receipt checked against independent same-host observations; spoken grounding needs review"
            if args.verify_effects else "native tool names and receipt status only"
        ),
    }
    (args.out / "manifest.json").write_text(json.dumps(start, indent=2) + "\n")
    attempted = 0
    with (args.out / "rows.jsonl").open("x", buffering=1) as results:
        for case in cases:
            if args.verify_effects:
                before = host_observation(case)
            speaker = args.out / f"{case['case']}.speaker.wav"
            capture = SpeakerMonitor(provenance["route"]["sink"], speaker) if args.speaker_monitor else nullcontext()
            with capture as monitor:
                if monitor is not None:
                    deadline = time.monotonic() + 5
                    while not monitor.blocks and time.monotonic() < deadline:
                        time.sleep(0.05)
                    if not monitor.blocks:
                        raise RuntimeError("the production speaker monitor returned no PCM")
                events, deadline_expired = play_case(endpoint, case["pcm"], args.timeout, args.drain_timeout,
                                                    drain_superseded=True)
                if monitor is not None:
                    time.sleep(0.3)
            outcome = assess(case, events, deadline_expired)
            outcome["resolved_for_collection"] = drained_terminal(events) is not None
            if monitor is not None:
                outcome["speaker"] = {
                    "capture_path": speaker.name, "sha256": hashlib.sha256(speaker.read_bytes()).hexdigest(),
                    "captured_audible_pcm": any(block["peak"] >= 200 for block in monitor.blocks),
                }
            if args.verify_effects:
                after = host_observation(case)
                effect = assess_effect(case, events, before, after)
                outcome["exact_effect_verified"] = effect["verified"]
                outcome["effect_evidence"] = effect
                witness = args.out / f"{case['case']}.witness.json"
                witness.write_text(json.dumps({"before": before, "after": after}, indent=2) + "\n")
                outcome["witness_sha256"] = hashlib.sha256(witness.read_bytes()).hexdigest()
            path = args.out / f"{case['case']}.events.json"
            path.write_text(json.dumps(events, indent=2) + "\n")
            outcome["trace_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            results.write(json.dumps(outcome) + "\n")
            attempted += 1
            print(json.dumps({name: outcome[name] for name in ("case", "diagnosis", "native_calls",
                                                               "completed_speaker_reply", "missed_replay_deadline",
                                                               "terminal_event", "terminal_error")}), flush=True)
            if not outcome["resolved_for_collection"]:
                break

    rows = [json.loads(row) for row in (args.out / "rows.jsonl").read_text().splitlines()]
    complete = attempted == len(cases) and all(row["resolved_for_collection"] for row in rows)
    summary = {
        "planned": len(cases), "attempted": attempted,
        "collection_complete": complete,
        "completed_replies": sum(row["completed_speaker_reply"] for row in rows),
        "replay_deadline_misses": sum(row["missed_replay_deadline"] for row in rows),
        "timely_completed_replies": sum(row["completed_speaker_reply"] and not row["missed_replay_deadline"]
                                        for row in rows),
        "terminal_failures": sum(row["terminal_event"] == "turn_failed" for row in rows),
        "unexpected_calls": sum(row["unexpected_call"] for row in rows),
        "unexpected_dispatches": sum(row["unexpected_dispatch"] for row in rows),
        "tool_receipt_successes": sum(row["returned_success"] for row in rows),
        "exact_verified_tool_effects": sum(row["exact_effect_verified"] for row in rows),
        "diagnoses": dict(Counter(row["diagnosis"] for row in rows)),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    return 0 if complete else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("panel", type=Path)
    parser.add_argument("pcm", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--pairs", default=48, type=int)
    parser.add_argument("--case", action="append", help="Replay a named case from the selected cohort", default=[])
    parser.add_argument("--timeout", default=80, type=float)
    parser.add_argument("--drain-timeout", default=65, type=float)
    parser.add_argument("--verify-effects", action="store_true", help="Verify allowlisted receipts on the Egg")
    parser.add_argument("--speaker-monitor", action="store_true", help="Capture digital audio from the production sink")
    args = parser.parse_args()
    if args.pairs < 1 or args.timeout <= 0:
        parser.error("pairs and timeout must be positive")
    if args.drain_timeout < 0:
        parser.error("drain timeout may be zero or positive")
    raise SystemExit(run(args))


if __name__ == "__main__":
    main()
