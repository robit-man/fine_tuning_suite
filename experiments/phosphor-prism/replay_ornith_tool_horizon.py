"""Capture sealed multi-turn horizon tasks through the deployed Ornith client."""

import argparse
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
from secrets import token_hex
import socket
import subprocess
import sys
from threading import Thread
import time
import wave

from replay_egg_duplex_barge import MAX_MONITOR_TAIL_MS, SpeakerMonitor, one_event
from replay_egg_production_voice import inject
from replay_ornith_workspace_development import client_invocation
from replay_ornith_workstation_duplex import ClientEvents, terminal
from run_prism_intent_replay import PCM_OPTIONS, isolated_replay_sinks, stop
from score_tool_horizon import load_audio_inventory
from tool_horizon_portal import HeldCall, horizon_portal
from tool_horizon_recording import file_sha, next_attempt, publish_receipt, recording_directory, write_json
from verify_tool_horizon_provider import materialize


@contextmanager
def production_client(args, session_dir, capture_source, speaker_sink):
    session_dir.mkdir(mode=0o700)
    entry = ["-m", "sophon_harness.cli"]
    if args.caller_transport == "pipewire":
        trace = "trace_ornith_caller_pcm.py" if args.stage_lora_id is None else "trace_ornith_stage_adapter.py"
        entry = [str(Path(__file__).with_name(trace)), str(session_dir / "caller.pcmtrace")]
        if args.stage_lora_id is not None:
            entry.append(str(args.stage_lora_id))
    command = [
        str(args.client_python), "-u", *entry, "--tools-url", args.tools_url,
        "--token-file", str(args.token_file), "voice", "--suite", str(args.suite), "--profile", str(args.profile),
        "--ornith-url", args.ornith_url, "--source", capture_source, "--sink", speaker_sink,
        "--vad", str(args.vad), "--echo-cancelled-input",
    ]
    with client_invocation(command, args, session_dir) as invocation, (session_dir / "client.log").open("x") as log:
        client = subprocess.Popen(invocation, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        tracker = ClientEvents(client, log)
        try:
            ready = tracker.wait(lambda: one_event(tracker.rows, "listening"), "client did not listen", timeout=15)
            socket = one_event(tracker.rows, "voice_validation_ready")
            endpoint = Path(socket["socket"]) if socket else None
            if args.caller_transport == "validation_socket" and (
                not endpoint or not endpoint.is_socket() or endpoint.parent.stat().st_mode & 0o077
                or socket["frame_bytes"] != 640
            ):
                raise RuntimeError("client did not expose its private PCM clock")
            session = f"{client.pid}:{ready['monotonic_us']}"
            yield tracker, endpoint, session
        finally:
            stop(client)
            tracker.reader.join(timeout=5)
            client.stdout.close()
            write_json(session_dir / "events.json", tracker.rows)


def play_caller(pcm, transport, endpoint, input_sink):
    if transport == "validation_socket":
        return inject(endpoint, pcm)
    subprocess.run(["pacat", "--playback", *PCM_OPTIONS, "--rate=16000", f"--device={input_sink}"],
                   input=pcm + bytes(48_000), check=True, timeout=max(35, len(pcm) / 32_000 + 10))


@contextmanager
def production_episodic_portal(directory, workspace, adapters, token):
    if adapters is None:
        yield None
        return
    from sophon_harness.tools import PortalTools

    state = directory / "episodic-portal"
    state.mkdir(mode=0o700)
    token_file = state / "portal.token"
    with open(token_file, "x", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
        stream.write(token + "\n")
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    command = [sys.executable, "-u", "-m", "sophon_harness.portal_server", "--adapters", str(adapters),
               "--state", str(state), "--workspace", str(workspace), "--port", str(port),
               "--episodic-memory", "--episodic-memory-root", str(state / "episodes")]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMNI_CALL_MEMORY": str(state / "unused-legacy.sqlite3")}
    try:
        with (state / "portal.log").open("x") as log:
            server = subprocess.Popen(command, cwd=state, env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 20
                while True:
                    try:
                        with socket.create_connection(("127.0.0.1", port), timeout=.5):
                            break
                    except OSError:
                        if server.poll() is not None or time.monotonic() >= deadline:
                            raise RuntimeError("the production episodic Portal failed to start")
                        time.sleep(.1)
                with PortalTools(f"http://127.0.0.1:{port}", token_file) as stored:
                    yield stored
            finally:
                stop(server)
    finally:
        token_file.unlink(missing_ok=True)


def native_executions(events, provider, generation, commit, fence):
    """Pair each unique client dispatch with an executor result inside its generation."""
    tool_start = commit * 1000
    proposals = {}
    dispatches = {}
    results = {}
    repeated = set()
    for event in events:
        if event.get("generation") != generation:
            continue
        kind, stamp = event["event"], event["monotonic_us"]
        if kind == "voice_native_decision" and event.get("committed") and event.get("tool_choice") == "auto":
            for call in event.get("calls", []):
                proposals[call["id_sha256"]] = (stamp, call["name"])
        if kind == "tool_call":
            for call in event.get("calls", []):
                key = call["id_sha256"]
                if key in dispatches:
                    repeated.add(key)
                dispatches[key] = (stamp, call)
        if kind == "tool_result" and event.get("id_sha256"):
            key = event["id_sha256"]
            if key in results:
                repeated.add(key)
            results[key] = event

    linked, unlinked, used = [], [], set()
    for key, (dispatch_us, call) in dispatches.items():
        proposed_us, proposed_name = proposals.get(key, (0, None))
        native = proposed_name == call["name"] and commit < proposed_us <= dispatch_us
        result = results.get(key)
        result_us = result["monotonic_us"] if result else 0
        possible = []
        for row in provider:
            if row["id"] in used or row["tool"] != call["name"] or row["start_monotonic_ns"] <= tool_start:
                continue
            if call.get("arguments_sha256", row["arguments_sha256"]) != row["arguments_sha256"]:
                continue
            if row["status"] == "cancelled":
                pending = row.get("pending_monotonic_ns")
                valid = bool(fence and pending and not result and
                             row["start_monotonic_ns"] <= pending < fence * 1000 <= row["result_monotonic_ns"])
            else:
                valid = bool(result and result["name"] == call["name"] and result_us > dispatch_us
                             and row["result_monotonic_ns"] < (result_us + 1) * 1000
                             and (not fence or result_us < fence))
            if valid:
                possible.append(row)
        local = result.get("validation_regex_receipt") if result else None
        if (key not in repeated and not possible and call["name"] == "regex_build" and isinstance(local, dict)
                and isinstance(local.get("arguments"), dict) and isinstance(local.get("result"), dict)
                and result["name"] == "regex_build" and result["status"] in {"ok", "error"}
                and result_us > dispatch_us and (not fence or result_us < fence)
                and not any(entry["tool"] == "regex_build" for entry in provider)):
            linked.append({**local, "tool": "regex_build", "status": result["status"], "dispatch_id": key,
                           "generation": generation, "model_native": native, "dispatch_after_commit": dispatch_us > commit,
                           "authority": "native_harness_regex_provider"})
            continue
        if key in repeated or len(possible) != 1:
            unlinked.append({"dispatch_id": key, "tool": call["name"], "model_native": native,
                             "matching_provider_receipts": len(possible), "after_commit": dispatch_us > commit})
            continue
        row, = possible
        used.add(row["id"])
        linked.append({**row, "dispatch_id": key, "generation": generation, "model_native": native,
                       "dispatch_after_commit": dispatch_us > commit})
    orphaned = [row["id"] for row in provider if row["id"] not in used]
    return linked, unlinked, orphaned


def clip_playback(source, blocks, target, start_ns, end_ns):
    # Each block timestamp marks when the monitor read its final sample.
    offset = 0
    start = end = None
    for row in blocks:
        if start_ns <= row["read_ns"] <= end_ns:
            if start is None:
                start = offset
            end = offset + row["pcm_bytes"] // 2
        offset += row["pcm_bytes"] // 2
    with wave.open(str(source), "rb") as recording, wave.open(str(target), "wb") as clip:
        clip.setparams(recording.getparams())
        if start is not None:
            recording.setpos(start)
            clip.writeframes(recording.readframes(end - start))


def record_terminal(row, events, end):
    row.update(end_ns=end["monotonic_us"] * 1000, terminal=end["event"])
    first_pcm = one_event(events, "first_non_silent_pcm", row["generation"])
    row["client_first_pcm_ns"] = first_pcm["monotonic_us"] * 1000 if first_pcm else None


def latest_terminal(events):
    committed = next((row for row in reversed(events) if row["event"] == "turn_committed"), None)
    return terminal(events, committed["generation"]) if committed else None


def capture_case(args, case, input_row, panel_sha, input_sink, output_sink):
    directory = args.out / case["id"]
    directory.mkdir(mode=0o700)
    workspace = directory / "workspace"
    workspace.mkdir(mode=0o700)
    materialize(workspace, case["initial_files"])
    provider_rows, turns = [], []
    raw = directory / "speaker.wav"
    fault = None
    token = token_hex(24)
    args.token_file = directory / "portal.token"
    with open(args.token_file, "x", opener=lambda path, flags: os.open(path, flags, 0o600)) as stream:
        stream.write(token)
    try:
        with (production_episodic_portal(directory, workspace, args.episode_adapters, token) as episode_provider,
              horizon_portal(workspace, args.catalog, token, provider_rows.append, hold_timeout=30,
                             episodic_provider=episode_provider) as (url, scope),
              SpeakerMonitor(output_sink, raw, sample_rate=24000) as monitor, ExitStack() as clients):
            args.tools_url = url
            tracker = None
            hold = None
            generation = None
            session_number = 0
            episode_count_before_input = 0
            for index, (step, fixture) in enumerate(zip(case["turns"], input_row["utterances"], strict=True), 1):
                if step.get("restart_before") and tracker is not None and episode_provider is not None:
                    try:
                        confirmed = tracker.wait(lambda: scope.recorded_episodes()[episode_count_before_input:],
                                                 "episode write was not acknowledged before restart", timeout=6)
                    except TimeoutError:
                        confirmed = []
                    turns[-1]["episode_write_ids_before_restart"] = [episode["id"] for episode in confirmed]
                if tracker is None or step.get("restart_before"):
                    clients.close()
                    session_number += 1
                    session_dir = directory / f"session-{session_number:02}"
                    tracker, endpoint, session = clients.enter_context(production_client(
                        args, session_dir, f"{input_sink}.monitor", output_sink))
                if not fixture["pcm_sha256"]:
                    raise RuntimeError("the frozen caller recording did not render")
                pcm = (args.inputs.parent / f"{fixture['prompt_sha256']}.pcm").read_bytes()
                if not pcm or len(pcm) % 2 or sha256(pcm).hexdigest() != fixture["pcm_sha256"]:
                    raise ValueError("the frozen caller waveform changed")
                materialize(workspace, step.get("fixture_write_before", {}))
                if episode_provider is not None:
                    episode_count_before_input = len(scope.recorded_episodes())
                marker = len(tracker.rows)
                entered_ns = time.monotonic_ns()
                row = {"pcm_sha256": fixture["pcm_sha256"], "client_session": session,
                       "events_artifact": f"{session_dir.name}/events.json", "provider_artifact": "provider.json",
                       "injection_ns": entered_ns, "executions": [], "commit_count": 0}
                if args.caller_transport == "pipewire":
                    row["caller_pcm_trace_artifact"] = f"{session_dir.name}/caller.pcmtrace"
                turns.append(row)
                if step.get("interrupt_pending"):
                    if hold is None or not hold.started.is_set() or hold.settled.is_set():
                        raise RuntimeError("the requested earlier provider call is not pending")
                    prior = turns[-2]
                    need_fence = prior["generation"]
                    errors = []

                    def play_correction():
                        try:
                            play_caller(pcm, args.caller_transport, endpoint, input_sink)
                        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                            errors.append(error)

                    sender = Thread(target=play_correction)
                    sender.start()
                    try:
                        fence = tracker.wait(lambda: one_event(tracker.rows[marker:], "barge_in", need_fence),
                                             "client did not cancel the pending generation", timeout=8)
                        scope.settle(hold, cancelled=True)
                        if not hold.finished.wait(4):
                            raise TimeoutError("the pending provider did not settle")
                        prior.update(cancelled_while_pending=True, workspace_sha256_after=scope.snapshot(),
                                     fence_ns=fence["monotonic_us"] * 1000, end_ns=fence["monotonic_us"] * 1000)
                        row["input_injected_during_pending_tool"] = True
                    finally:
                        sender.join()
                    if errors:
                        raise errors[0]
                    hold = None
                else:
                    if step.get("hold_before_effect") or step.get("delay_required_receipt"):
                        action = step["required"][0]["arguments"]
                        hold = HeldCall(action["action"], action["path"], bool(step.get("hold_before_effect")))
                        scope.arm(hold)
                    play_caller(pcm, args.caller_transport, endpoint, input_sink)
                commit = tracker.wait(lambda: one_event(tracker.rows[marker:], "turn_committed"),
                                      "caller did not commit", timeout=10)
                generation = commit["generation"]
                row.update(generation=generation, commit_us=commit["monotonic_us"],
                           commit_count=sum(event["event"] == "turn_committed" for event in tracker.rows[marker:]))
                if hold:
                    tracker.wait(lambda: hold.started.is_set() or latest_terminal(tracker.rows[marker:]),
                                 "client did not dispatch the required pending operation", timeout=args.timeout)
                    if not hold.started.is_set():
                        events = tracker.rows[marker:]
                        record_terminal(row, events, latest_terminal(events))
                        row["commit_count"] = sum(event["event"] == "turn_committed" for event in events)
                        raise RuntimeError("the reply finished without triggering the pending operation")
                    row["hold_receipt_id"] = hold.receipt_id
                else:
                    end = tracker.wait(lambda: latest_terminal(tracker.rows[marker:]),
                                       "client did not finish", timeout=args.timeout)
                    record_terminal(row, tracker.rows[marker:], end)
                row["commit_count"] = sum(event["event"] == "turn_committed" for event in tracker.rows[marker:])
        end_files = scope.snapshot()
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        fault = str(error)
        end_files = scope.snapshot() if "scope" in locals() else {}
    finally:
        args.token_file.unlink(missing_ok=True)

    write_json(directory / "provider.json", provider_rows)
    if args.episode_adapters is not None and "scope" in locals():
        write_json(directory / "episode-writes.json", scope.recorded_episodes())
    write_json(directory / "speaker-blocks.json", monitor.blocks if "monitor" in locals() else [])
    observed = list(turns)
    for index, row in enumerate(turns, 1):
        if row.get("generation") is None:
            continue
        start_ns = row["commit_us"] * 1000
        following_input = observed[index]["injection_ns"] if index < len(observed) else None
        capture_end = row.get("end_ns") or following_input or time.monotonic_ns()
        ceiling = (following_input if following_input and row.get("cancelled_while_pending") else capture_end)
        phase = [event for event in provider_rows if start_ns < event["start_monotonic_ns"]
                 and (event["start_monotonic_ns"] < ceiling or event["id"] == row.get("hold_receipt_id"))]
        events = json.loads((directory / row["events_artifact"]).read_text())
        linked, unlinked, orphaned = native_executions(events, phase, row["generation"], row["commit_us"],
                                                       row.get("fence_ns", 0) // 1000)
        row.update(executions=linked, unlinked_dispatches=unlinked, unlinked_provider_ids=orphaned)
        if row.get("cancelled_while_pending"):
            after = row["fence_ns"] + MAX_MONITOR_TAIL_MS * 1_000_000
            correction = observed[index]
            until = correction.get("client_first_pcm_ns") or correction.get("end_ns")
            row["previous_audio_drained"] = bool(until and after <= until and not monitor.audible(after, until))
            continue
        first_pcm = row.get("client_first_pcm_ns")
        clip_name = f"turn-{index:02}.wav"
        clip_playback(raw, monitor.blocks, directory / clip_name, start_ns, capture_end)
        row.update(speaker_artifact=clip_name, speaker_sha256=sha256((directory / clip_name).read_bytes()).hexdigest(),
                   completed_playback=bool(row["commit_count"] == 1 and row.get("terminal") == "turn_complete" and first_pcm
                                           and monitor.audible(first_pcm, capture_end)))
    if len(turns) < len(case["turns"]):
        turns.extend({"events_artifact": "speaker-blocks.json", "executions": [], "not_attempted": True}
                     for _ in range(len(case["turns"]) - len(turns)))
    artifacts = {path.relative_to(directory).as_posix(): sha256(path.read_bytes()).hexdigest()
                 for path in directory.rglob("*") if path.is_file() and not path.is_relative_to(workspace)
                 and not path.name.endswith(".sqlite3-shm")}
    result = {"runtime_id": args.runtime_id, "panel_sha256": panel_sha, "turns": turns,
              "independent_end_files_sha256": end_files, "raw_artifacts": artifacts, "error": fault}
    publish_receipt(directory, result)
    print(json.dumps({"case": case["id"], "turns": len(observed), "error": fault}), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("cases", "inputs", "out", "catalog", "profile", "suite", "client-python", "vad"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    cli.add_argument("--ornith-url", required=True)
    cli.add_argument("--runtime-id", required=True)
    cli.add_argument("--episode-adapters", type=Path, help="Pinned production Portal checkout for an episodic-memory profile")
    cli.add_argument("--case", action="append")
    cli.add_argument("--caller-transport", choices=("validation_socket", "pipewire"), default="validation_socket",
                     help="Play through the private microphone monitor and record frames at the client input")
    cli.add_argument("--timeout", type=float, default=125)
    cli.add_argument("--stage-lora-id", type=int, help="Use this adapter only after acoustic perception on the private PipeWire route")
    cli.add_argument("--resume", action="store_true", help="Continue the identical capture, preserving completed case receipts")
    args = cli.parse_args()
    if args.stage_lora_id is not None and (args.stage_lora_id < 0 or args.caller_transport != "pipewire"):
        cli.error("stage-specific adapter selection requires a nonnegative adapter ID and the private PipeWire route")
    args.loopback_isolate = True
    args.out = args.out.resolve()
    args.profile = args.profile.resolve(strict=True)
    args.suite = args.suite.resolve(strict=True)
    if bool(json.loads(args.profile.read_text()).get("episodic_memory", False)) != bool(args.episode_adapters):
        raise ValueError("an episodic-memory profile requires its pinned Portal checkout")
    if args.episode_adapters:
        args.episode_adapters = args.episode_adapters.resolve(strict=True)
    panel = args.cases.read_bytes()
    cases = json.loads(panel)
    keys = {case["id"] for case in cases}
    if len(keys) != len(cases) or any(re.fullmatch(r"[a-z0-9_-]+", key) is None for key in keys):
        raise ValueError("case IDs must be unique workspace labels")
    if args.case and not set(args.case) <= keys:
        raise ValueError("the selected case is not in the caller manifest")
    inventory = load_audio_inventory(cases, args.inputs)
    panel_sha = sha256(panel).hexdigest()
    identity = {"runtime_id": args.runtime_id, "panel_sha256": panel_sha, "inputs_sha256": file_sha(args.inputs),
                "catalog_sha256": file_sha(args.catalog), "profile_sha256": file_sha(args.profile), "vad_sha256": file_sha(args.vad),
                "ornith_url": args.ornith_url, "suite": str(args.suite), "timeout": args.timeout,
                "episode_adapters": str(args.episode_adapters) if args.episode_adapters else None}
    if args.caller_transport == "pipewire":
        identity["caller_transport"] = args.caller_transport
    if args.stage_lora_id is not None:
        identity["stage_adapter"] = {"id": args.stage_lora_id, "perception_scale": 0.0, "decision_scale": 1.0}
    args.catalog = json.loads(args.catalog.read_text())
    with recording_directory(args.out, identity, resume=args.resume), isolated_replay_sinks() as (input_sink, output_sink):
        for case in cases:
            if not args.case or case["id"] in args.case:
                if next_attempt(args.out, case["id"], args.runtime_id, panel_sha):
                    capture_case(args, case, inventory[case["id"]], panel_sha, input_sink, output_sink)


if __name__ == "__main__":
    main()
