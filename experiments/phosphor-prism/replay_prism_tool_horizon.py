"""Replay tool horizon tasks through the deployed Prism microphone client."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import time
from typing import NamedTuple
from urllib.parse import urlsplit

from ornith_duplex_v3_portal import isolated_client_command
from replay_egg_duplex_barge import MAX_MONITOR_TAIL_MS, SpeakerMonitor
from replay_ornith_tool_horizon import clip_playback
from run_prism_intent_replay import PCM_OPTIONS, admitted_prism_client, isolated_replay_sinks, stop
from score_tool_horizon import load_audio_inventory
from tool_horizon_portal import HeldCall, horizon_portal_listener
from tool_horizon_recording import file_sha, next_attempt, publish_receipt, recording_directory, write_json
from verify_tool_horizon_provider import materialize


def read_trace(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.endswith("\n")]


class VoiceTrace(NamedTuple):
    client: subprocess.Popen
    path: Path
    session: str

    def wait(self, predicate, message, timeout):
        deadline = time.monotonic() + timeout
        while self.client.poll() is None and time.monotonic() < deadline:
            if result := predicate(read_trace(self.path)):
                return result
            time.sleep(.04)
        raise TimeoutError(message)


def first_event(events, kind, generation=None):
    return next((row for row in events if row["type"] == kind
                 and (generation is None or row.get("generation") == generation)), None)


def latest_finished(events):
    commit = next((row for row in reversed(events) if row["type"] == "input.committed"), None)
    if commit:
        return first_event(events, "playback.acknowledged", commit["generation"])
    return None


@contextmanager
def production_client(args, directory, capture_source, speaker_sink):
    directory.mkdir(mode=0o700)
    trace = directory / "events.jsonl"
    command = [str(args.client_python), "-u", "-m", "training_suite", "sophon-live-mic", "--url", args.url,
               "--token-file", str(args.token_file), "--commit-silence-ms", "1024", "--playback-prebuffer-ms", "900",
               "--trace-tools", "--source", capture_source, "--sink", speaker_sink,
               "--vad-model", str(args.vad), "--events", str(trace)]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    with isolated_client_command(command, directory, [args.decoder_port]) as invocation, admitted_prism_client(
            invocation, directory=directory, source=capture_source, cwd=args.deployed_suite, env=env) as client:
        identity = first_event(read_trace(trace), "client.trace_session")
        yield VoiceTrace(client, trace, identity["session"])


@contextmanager
def send_turn(pcm, sink):
    command = ["pacat", "--playback", *PCM_OPTIONS, "--rate=16000", f"--device={sink}"]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as player, ThreadPoolExecutor(max_workers=1) as worker:
        delivery = worker.submit(player.communicate, pcm + bytes(16_000), timeout=max(35, len(pcm) / 32_000 + 10))
        try:
            yield
            delivery.result()
            if player.returncode:
                raise RuntimeError(f"caller PCM player exited with status {player.returncode}")
        finally:
            stop(player)


def provider_arguments_match(tool, wire, served):
    if tool == "shell":
        # The deployed Prism dispatcher clamps the foreground timeout before calling Portal.
        return ({key: val for key, val in wire.items() if key != "timeout_seconds"}
                == {key: val for key, val in served.items() if key != "timeout_seconds"})
    return wire == served


def runtime_result_matches(tool, provider, event):
    if event is None:
        return False
    expected = provider["result"]
    data = event.get("data")
    if not isinstance(data, dict):
        return False
    if provider["status"] == "denied":
        return event["status"] == "error" and data.get("http_status") == 403
    if provider["status"] != event["status"]:
        return False
    if event["status"] == "error":
        fields = {key for key in ("error", "message", "exit_code", "stderr") if key in expected}
    else:
        fields = {
            "workspace_file": {"sha256", "content", "entries"}, "shell": {"exit_code", "stdout"},
            "safe_math_eval": {"result"}, "tool_search": {"available_tools"}, "regex_build": {"pattern"},
        }.get(tool, set()) & expected.keys()
    return bool(fields and all(data.get(key) == expected[key] for key in fields))


def native_executions(events, providers, generation, commit_ns, fence_ns):
    calls = [row for row in events if row["type"] == "response.tool.call" and row.get("generation") == generation]
    results = [row for row in events if row["type"] == "tool.result" and row.get("generation") == generation]
    linked, unlinked, used = [], [], set()
    for call in calls:
        name, identity = call["name"], call["id"]
        call_ns = call["monotonic_ns"]
        valid_results = [row for row in results if row["id"] == identity and row["name"] == name
                         and call_ns <= row["monotonic_ns"] and (not fence_ns or row["monotonic_ns"] < fence_ns)]
        result = valid_results[0] if len(valid_results) == 1 else None
        unique = sum(other["id"] == identity for other in calls) == 1 and len(valid_results) <= 1
        possible = []
        provider_observed = False
        for entry in providers:
            if (entry["id"] in used or entry["tool"] != name or entry["start_monotonic_ns"] <= commit_ns
                    or not provider_arguments_match(name, call["arguments"], entry["arguments"])):
                continue
            provider_observed = True
            pending = entry.get("pending_monotonic_ns")
            if entry["status"] == "cancelled":
                valid = (fence_ns and pending and result is None
                         and entry["start_monotonic_ns"] <= pending < fence_ns <= entry["result_monotonic_ns"])
            else:
                valid = (result is not None and entry["result_monotonic_ns"] <= result["monotonic_ns"]
                         and runtime_result_matches(name, entry, result))
            if valid:
                possible.append(entry)
        if unique and len(possible) == 1:
            entry, = possible
            used.add(entry["id"])
        elif unique and name == "regex_build" and result is not None and not provider_observed:
            # This provider runs locally inside the deployed harness and carries its receipt on the wire.
            entry = {"tool": name, "arguments": call["arguments"], "result": result["data"], "status": result["status"],
                     "authority": "native_harness_regex_provider"}
        else:
            unlinked.append({"dispatch_id": identity, "tool": name, "matching_provider_receipts": len(possible),
                             "after_commit": call_ns > commit_ns})
            continue
        linked.append({**entry, "dispatch_id": identity, "generation": generation, "model_native": True,
                       "dispatch_after_commit": call_ns > commit_ns})
    return linked, unlinked, [row["id"] for row in providers if row["id"] not in used]


def record_completion(row, events, end):
    row.update(end_ns=end["monotonic_ns"], commit_count=sum(event["type"] == "input.committed" for event in events))
    generation = row["generation"]
    opening = first_event(events, "client.first_pcm_received", generation)
    row["client_first_pcm_ns"] = opening["monotonic_ns"] if opening else None
    row["playback_drained"] = first_event(events, "client.playback_drained", generation) is not None
    row["playback_acknowledged"] = end["generation"] == generation


def capture_case(args, case, input_row, panel_sha, input_sink, output_sink, use_workspace):
    directory = args.out / case["id"]
    directory.mkdir(mode=0o700)
    workspace = directory / "workspace"
    workspace.mkdir(mode=0o700)
    materialize(workspace, case["initial_files"])
    raw = directory / "speaker.wav"
    providers, turns = [], []
    fault = None
    scope = None
    with SpeakerMonitor(output_sink, raw, sample_rate=24000) as monitor:
        try:
            with ExitStack() as gateway, ExitStack() as clients:
                tracker = hold = None
                session_count = 0
                for index, (step, fixture) in enumerate(zip(case["turns"], input_row["utterances"], strict=True), 1):
                    if tracker is None or step.get("restart_before"):
                        clients.close()
                        session_count += 1
                        session_dir = directory / f"session-{session_count:02}"
                        tracker = clients.enter_context(production_client(args, session_dir, f"{input_sink}.monitor", output_sink))
                    if scope is None:
                        # The single-session server joins the previous worker before admitting this client.
                        scope = gateway.enter_context(use_workspace(workspace, providers.append))
                    if not fixture["pcm_sha256"]:
                        raise RuntimeError("a frozen caller recording is missing")
                    pcm = (args.inputs.parent / f"{fixture['prompt_sha256']}.pcm").read_bytes()
                    if not pcm or len(pcm) % 2 or sha256(pcm).hexdigest() != fixture["pcm_sha256"]:
                        raise ValueError("the frozen caller waveform changed")
                    materialize(workspace, step.get("fixture_write_before", {}))
                    marker = len(read_trace(tracker.path))
                    row = {"pcm_sha256": fixture["pcm_sha256"], "client_session": tracker.session,
                           "events_artifact": f"{session_dir.name}/events.jsonl", "provider_artifact": "provider.json",
                           "start_event_index": marker, "commit_count": 0, "executions": [], "injection_ns": time.monotonic_ns()}
                    turns.append(row)
                    if step.get("interrupt_pending"):
                        if hold is None or not hold.started.is_set() or hold.settled.is_set():
                            raise RuntimeError("the previous provider call is not pending")
                        previous = turns[-2]
                        with send_turn(pcm, input_sink):
                            fence = tracker.wait(lambda rows: first_event(rows[marker:], "response.cancel", previous["generation"]),
                                                 "Prism did not fence the pending call", 10)
                            scope.settle(hold, cancelled=True)
                            if not hold.finished.wait(4):
                                raise TimeoutError("the previous provider call did not settle")
                            previous.update(cancelled_while_pending=True, workspace_sha256_after=scope.snapshot(),
                                            fence_ns=fence["monotonic_ns"], end_ns=fence["monotonic_ns"])
                            row["input_injected_during_pending_tool"] = True
                        hold = None
                    else:
                        if step.get("hold_before_effect") or step.get("delay_required_receipt"):
                            action = step["required"][0]["arguments"]
                            hold = HeldCall(action["action"], action["path"], bool(step.get("hold_before_effect")))
                            scope.arm(hold)
                        with send_turn(pcm, input_sink):
                            pass
                    commit = tracker.wait(lambda rows: first_event(rows[marker:], "input.committed"), "Prism did not commit caller PCM", 10)
                    row.update(generation=commit["generation"], commit_ns=commit["monotonic_ns"], commit_count=1)
                    if hold:
                        tracker.wait(lambda rows: hold.started.is_set() or latest_finished(rows[marker:]),
                                     "Prism did not dispatch the pending operation", args.timeout)
                        if not hold.started.is_set():
                            events = read_trace(tracker.path)[marker:]
                            record_completion(row, events, latest_finished(events))
                            raise RuntimeError("Prism completed the turn without triggering the held provider")
                        row["hold_receipt_id"] = hold.receipt_id
                    else:
                        end = tracker.wait(lambda rows: latest_finished(rows[marker:]), "Prism did not acknowledge playback", args.timeout)
                        record_completion(row, read_trace(tracker.path)[marker:], end)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            fault = str(error)

    end_files = scope.snapshot() if scope else {}
    capture_end = time.monotonic_ns()
    write_json(directory / "provider.json", providers)
    write_json(directory / "speaker-blocks.json", monitor.blocks)
    attempted = len(turns)
    for index, row in enumerate(turns, 1):
        if row.get("generation") is None:
            continue
        events = read_trace(directory / row["events_artifact"])[row["start_event_index"]:]
        before = row["commit_ns"]
        after = row.get("end_ns") or (turns[index]["injection_ns"] if index < attempted else capture_end)
        row["observation_end_ns"] = after
        phase = [entry for entry in providers if before < entry["start_monotonic_ns"] < after
                 or entry["id"] == row.get("hold_receipt_id")]
        linked, unlinked, orphaned = native_executions(events, phase, row["generation"], before, row.get("fence_ns"))
        unlinked.extend({"dispatch_id": event["id"], "tool": event["name"], "generation": event.get("generation"),
                         "reason": "dispatch_outside_current_generation"}
                        for event in events if event["type"] == "response.tool.call" and event.get("generation") != row["generation"]
                        and row["injection_ns"] <= event["monotonic_ns"] <= after)
        row.update(executions=linked, unlinked_dispatches=unlinked, unlinked_provider_ids=orphaned,
                   commit_count=sum(item["type"] == "input.committed" and before <= item["monotonic_ns"] <= after for item in events))
        if row.get("cancelled_while_pending"):
            quiet_from = row["fence_ns"] + MAX_MONITOR_TAIL_MS * 1_000_000
            replacement = turns[index]
            quiet_until = replacement.get("client_first_pcm_ns") or replacement.get("end_ns")
            row["previous_audio_drained"] = bool(quiet_until and quiet_from <= quiet_until
                                                  and not monitor.audible(quiet_from, quiet_until))
            continue
        clip = directory / f"turn-{index:02}.wav"
        clip_playback(raw, monitor.blocks, clip, before, after)
        first = row.get("client_first_pcm_ns")
        row.update(speaker_artifact=clip.name, speaker_sha256=sha256(clip.read_bytes()).hexdigest(),
                   completed_playback=bool(row.get("playback_drained") and row.get("playback_acknowledged")
                                           and row["commit_count"] == 1 and first and monitor.audible(first, after)))
    turns.extend({"events_artifact": "speaker-blocks.json", "executions": [], "not_attempted": True}
                 for _ in range(len(case["turns"]) - len(turns)))
    artifacts = {path.relative_to(directory).as_posix(): sha256(path.read_bytes()).hexdigest()
                 for path in directory.rglob("*") if path.is_file() and not path.is_relative_to(workspace)}
    publish_receipt(directory, {"runtime_id": args.runtime_id, "panel_sha256": panel_sha, "turns": turns,
                    "independent_end_files_sha256": end_files, "raw_artifacts": artifacts, "error": fault})
    print(json.dumps({"case": case["id"], "turns": attempted, "error": fault}), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "inputs", "out", "catalog", "token-file", "deployed-suite", "client-python", "vad", "gateway-ready"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    cli.add_argument("--portal-port", required=True, type=int)
    cli.add_argument("--url", required=True)
    cli.add_argument("--runtime-id", required=True)
    cli.add_argument("--case", action="append")
    cli.add_argument("--timeout", type=float, default=180)
    cli.add_argument("--startup-timeout", type=float, default=180)
    cli.add_argument("--speech-ready", type=Path, help="Wait for the isolated Talker readiness receipt before feeding audio")
    cli.add_argument("--resume", action="store_true", help="Continue the identical capture, preserving completed case receipts")
    args = cli.parse_args()
    endpoint = urlsplit(args.url)
    if endpoint.scheme != "ws" or endpoint.hostname != "127.0.0.1" or endpoint.port is None:
        raise ValueError("the Prism replay requires an explicit IPv4 loopback acoustic endpoint")
    args.decoder_port = endpoint.port
    args.out = args.out.resolve()
    panel = args.cases.read_bytes()
    cases = json.loads(panel)
    keys = {case["id"] for case in cases}
    if len(keys) != len(cases) or any(re.fullmatch(r"[a-z0-9_-]+", key) is None for key in keys):
        raise ValueError("case IDs must be unique workspace labels")
    if args.case and not set(args.case) <= keys:
        raise ValueError("the selected case is outside the caller manifest")
    inventory = load_audio_inventory(cases, args.inputs)
    catalog = json.loads(args.catalog.read_text())
    token = args.token_file.read_text().strip()
    if not token:
        raise ValueError("the replay requires a private portal and acoustic token")
    panel_sha = sha256(panel).hexdigest()
    identity = {"runtime_id": args.runtime_id, "panel_sha256": panel_sha, "inputs_sha256": file_sha(args.inputs),
                "catalog_sha256": file_sha(args.catalog), "vad_sha256": file_sha(args.vad), "url": args.url,
                "portal_port": args.portal_port, "deployed_suite": str(args.deployed_suite.resolve(strict=True)),
                "timeout": args.timeout}
    with (recording_directory(args.out, identity, resume=args.resume),
          horizon_portal_listener(catalog, token, port=args.portal_port) as (portal, use_workspace)):
        ready = {"scoped_portal": portal, "catalog_sha256": identity["catalog_sha256"]}
        if args.resume and args.gateway_ready.is_file():
            if json.loads(args.gateway_ready.read_text()) != ready:
                raise ValueError("gateway readiness artifact differs from the resumed replay")
        else:
            write_json(args.gateway_ready, ready)
        deadline = time.monotonic() + args.startup_timeout
        while True:
            try:
                if args.speech_ready and json.loads(args.speech_ready.read_text()).get("ok") is not True:
                    raise OSError("the original Talker has not reported readiness")
                with socket.create_connection((endpoint.hostname, endpoint.port), timeout=1):
                    break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("the isolated Prism decoder or Talker missed its startup deadline")
                time.sleep(.25)
        with isolated_replay_sinks() as (input_sink, output_sink):
            for case in cases:
                if not args.case or case["id"] in args.case:
                    if next_attempt(args.out, case["id"], args.runtime_id, panel_sha):
                        capture_case(args, case, inventory[case["id"]], panel_sha, input_sink, output_sink, use_workspace)


def terminate_replay(signum, _frame):
    """Unwind client, portal and audio contexts on a supervisor's termination signal."""
    signal.signal(signum, signal.SIG_IGN)
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate_replay)
    main()
