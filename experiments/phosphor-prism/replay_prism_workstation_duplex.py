"""Replay matched duplex stimuli through Prism's deployed microphone client."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import re
import socket
import time
from urllib.parse import urlsplit

from replay_egg_duplex_barge import AUDIBLE_PEAK, SpeakerMonitor
from replay_ornith_workstation_duplex import load_fixture
from replay_prism_tool_horizon import first_event, production_client, read_trace, send_turn
from run_prism_intent_replay import isolated_replay_sinks
from tool_horizon_portal import horizon_portal_listener
from tool_horizon_recording import file_sha, next_attempt, publish_receipt, recording_directory, write_json


def after(events, kind, generation):
    return next((row for row in events if row["type"] == kind and row.get("generation", 0) > generation), None)


def summarize(case, events, blocks, old, followup, scheduled_ns, injection_ns, fault):
    commits = {row["generation"]: row["monotonic_ns"] for row in events if row["type"] == "input.committed"}
    cancel_kinds = {"response.cancel", "client.playback_aborted"}
    cancel = next((row for row in events if row["type"] in cancel_kinds and row.get("generation") == old), None)
    drained = first_event(events, "client.playback_drained", old) if old is not None else None
    acknowledged = first_event(events, "playback.acknowledged", old) if old is not None else None
    new_playback = first_event(events, "client.playback_opened", followup) if followup is not None else None
    new_drained = first_event(events, "client.playback_drained", followup) if followup is not None else None
    new_ack = first_event(events, "playback.acknowledged", followup) if followup is not None else None
    audible_near_injection = injection_ns is not None and any(
        injection_ns - 150_000_000 <= block["read_ns"] < injection_ns and block["peak"] >= AUDIBLE_PEAK
        for block in blocks
    )
    new_audible = new_playback is not None and new_drained is not None and any(
        new_playback["monotonic_ns"] <= block["read_ns"] <= new_drained["monotonic_ns"]
        and block["peak"] >= AUDIBLE_PEAK for block in blocks
    )
    dispatches = [row for row in events if row["type"] == "response.tool.call"]
    return {
        "case": case["id"], "kind": case["kind"], "error": fault,
        "requested_delay_ms": case["delay_ms"], "scheduled_injection_ns": scheduled_ns,
        "injection_ns": injection_ns, "committed_generations": list(commits),
        "prior_generation": old, "reply_generation": followup,
        "prior_speaker_audible_near_injection": audible_near_injection,
        "barge_in_detected": cancel is not None, "barge_in_event": cancel,
        "barge_in_ms_from_injection": (cancel["monotonic_ns"] - injection_ns) / 1_000_000
        if cancel is not None and injection_ns is not None else None,
        "floor_retained": bool(injection_ns is not None and old is not None and cancel is None
                               and set(commits) == {old} and drained and acknowledged),
        "followup_speaker_playback_completed": bool(new_audible and new_ack),
        "pre_commit_dispatches": [row for row in dispatches if row.get("generation") not in commits
                                  or row["monotonic_ns"] < commits[row["generation"]]],
        "native_calls": [row["name"] for row in dispatches],
        "input_sha256": {key: case[key]["sha256"] for key in ("initial", "followup")},
        "scope": "virtual PipeWire input submission, native client events and uncalibrated speaker monitor",
    }


def capture_case(args, case, directory, input_sink, output_sink, panel_sha, use_workspace):
    initial, followup = (load_fixture(args.panel.parent, case[key]) for key in ("initial", "followup"))
    raw = directory / "speaker.wav"
    old = fresh = scheduled = injected = fault = None
    provider = []
    monitor = SpeakerMonitor(output_sink, raw, sample_rate=24_000)
    try:
        with (production_client(args, directory, f"{input_sink}.monitor", output_sink) as trace,
              ExitStack() as stack, monitor):
            if use_workspace is not None:
                workspace = directory / "workspace"
                workspace.mkdir(mode=0o700)
                stack.enter_context(use_workspace(workspace, provider.append))
            trace.wait(lambda _: monitor.blocks, "speaker monitor did not deliver data", 5)
            with send_turn(initial, input_sink):
                opened = trace.wait(lambda rows: first_event(rows, "client.playback_opened"),
                                    "anchor playback did not open", args.timeout)
                old = opened["generation"]
                audible = trace.wait(lambda _: monitor.audible(opened["monotonic_ns"], time.monotonic_ns()),
                                     "anchor did not reach the virtual speaker", 5)
            scheduled = audible[0]["read_ns"] + case["delay_ms"] * 1_000_000
            time.sleep(max(0, (scheduled - time.monotonic_ns()) / 1e9))
            if first_event(read_trace(trace.path), "client.playback_drained", old):
                raise RuntimeError("anchor playback drained before the registered injection")
            injected = time.monotonic_ns()
            with send_turn(followup, input_sink):
                if case["kind"] == "interrupt":
                    commit = trace.wait(lambda rows: after(rows, "input.committed", old),
                                        "follow-up did not commit", len(followup) / 32_000 + 7)
                    fresh = commit["generation"]
                    trace.wait(lambda rows: first_event(rows, "playback.acknowledged", fresh),
                               "follow-up playback was not acknowledged", args.timeout)
                else:
                    trace.wait(lambda rows: first_event(rows, "playback.acknowledged", old)
                               or first_event(rows, "response.cancel", old),
                               "anchor playback did not complete or cancel", args.timeout)
            time.sleep(.35)
    except (OSError, RuntimeError) as error:
        fault = str(error)
    event_path = directory / "events.jsonl"
    events = read_trace(event_path) if event_path.is_file() else []
    result = summarize(case, events, monitor.blocks, old, fresh, scheduled, injected, fault)
    write_json(directory / "speaker-blocks.json", monitor.blocks)
    write_json(directory / "summary.json", result)
    if use_workspace is not None:
        write_json(directory / "provider.json", provider)
    publish_receipt(directory, {"schema": "prism-matched-duplex.v1", "case": case["id"], "runtime_id": args.runtime_id,
                                "panel_sha256": panel_sha, "error": fault,
                                "raw_artifacts": {path.name: file_sha(path) for path in directory.iterdir()
                                                  if path.is_file()}})
    print(json.dumps({key: result[key] for key in ("case", "kind", "barge_in_detected", "error")}), flush=True)


def wait_for_workers(args):
    deadline = time.monotonic() + args.startup_timeout
    while time.monotonic() < deadline:
        if args.decoder_ready.is_file() and args.speech_ready.is_file():
            with socket.create_connection(("127.0.0.1", args.decoder_port), timeout=2):
                return
        time.sleep(.25)
    raise TimeoutError("the scoped Prism decoder and original Talker did not report readiness")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "out", "deployed-suite", "client-python", "token-file", "vad"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--runtime-id", required=True)
    parser.add_argument("--timeout", type=float, default=175)
    for name in ("catalog", "gateway-ready", "decoder-ready", "speech-ready"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--portal-port", type=int)
    parser.add_argument("--provider-catalog-only", action="store_true",
                        help="Expose only authorized fixture tools in this development replay")
    parser.add_argument("--startup-timeout", type=float, default=300)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--case", action="append", default=[])
    args = parser.parse_args()
    endpoint = urlsplit(args.url)
    if endpoint.scheme != "ws" or endpoint.hostname != "127.0.0.1" or not endpoint.port:
        parser.error("the private benchmark decoder needs an explicit loopback port")
    provider_args = (args.catalog, args.gateway_ready, args.decoder_ready, args.speech_ready, args.portal_port)
    if any(provider_args) and not all(provider_args):
        parser.error("supply the catalog, Portal port and three readiness paths together")
    if args.provider_catalog_only and not args.catalog:
        parser.error("matching discovery to provider scope requires a catalog")
    args.decoder_port = endpoint.port
    args.out = args.out.resolve()
    args.deployed_suite = args.deployed_suite.resolve(strict=True)
    cases = json.loads(args.panel.read_text())
    inventory = {case["id"] for case in cases}
    if (not cases or len(inventory) != len(cases) or not set(args.case) <= inventory
            or any(re.fullmatch(r"[a-z0-9_-]+", key) is None for key in inventory)):
        parser.error("the caller panel needs distinct workspace labels and every requested case")
    panel_sha = file_sha(args.panel)
    identity = {"runtime_id": args.runtime_id, "panel_sha256": panel_sha, "url": args.url,
                "deployed_suite": str(args.deployed_suite), "client_python": str(args.client_python),
                "vad_sha256": file_sha(args.vad), "timeout": args.timeout,
                "catalog_sha256": file_sha(args.catalog) if args.catalog else None, "portal_port": args.portal_port}
    if args.provider_catalog_only:
        identity["provider_catalog_only"] = True
    with recording_directory(args.out, identity, resume=args.resume), ExitStack() as stack:
        use_workspace = None
        if args.catalog:
            portal_url, use_workspace = stack.enter_context(horizon_portal_listener(
                json.loads(args.catalog.read_text()), args.token_file.read_text().strip(), port=args.portal_port,
                provider_catalog_only=args.provider_catalog_only,
            ))
            write_json(args.gateway_ready, {"scoped_portal": portal_url, "catalog_sha256": identity["catalog_sha256"]})
            wait_for_workers(args)
        incoming, outgoing = stack.enter_context(isolated_replay_sinks())
        for case in cases:
            case_id = case["id"]
            if (not args.case or case_id in args.case) and next_attempt(args.out, case_id, args.runtime_id, panel_sha):
                capture_case(args, case, args.out / case_id, incoming, outgoing, panel_sha, use_workspace)


if __name__ == "__main__":
    main()
