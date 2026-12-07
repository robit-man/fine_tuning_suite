"""Capture v3 recordings through Ornith's deployed voice client and its Portal transport."""

import argparse
from fcntl import LOCK_EX, LOCK_NB, flock
import json
import os
from pathlib import Path
import secrets
import subprocess
import time
from urllib.parse import urlsplit

from ornith_duplex_v3_portal import benchmark_portal, isolated_client_command, link_native_results
from replay_egg_duplex_barge import SpeakerMonitor, one_event
from replay_egg_production_voice import inject
from replay_ornith_workstation_duplex import ClientEvents
from replay_prism_duplex_v3 import INSTRUCTIONS, PROFILE_DELAY_S, digest, load_inputs
from run_prism_intent_replay import isolated_replay_sinks, stop


TRANSPORT = "ornith-production-voice-pipewire-portal-v1"
DISCOVERY_INSTRUCTION = " For a user request requiring a simulated tool, discover the local benchmark tools with tool_search and family mcp."


def local_port(url, *, speech=False):
    endpoint = urlsplit(url)
    paths = {"/tts"} if speech else {"", "/"}
    if (endpoint.scheme != ("ws" if speech else "http") or endpoint.hostname != "127.0.0.1" or not endpoint.port
            or endpoint.path not in paths or endpoint.username or endpoint.query or endpoint.fragment):
        raise ValueError("the decoder, Portal and Talker must use their local endpoint protocols")
    return endpoint.port


def collect_voice(args, directory, pcm, profile_path, decoder_ports, sinks, portal, token_path, *,
                  output_name, trailing_seconds, followup_seconds, fixture_call_ids=False):
    input_sink, output_sink = sinks
    command = [
        str(args.client_python), "-u", "-m", "sophon_harness.cli", "--tools-url", portal,
        "--token-file", str(token_path), "voice", "--suite", str(args.suite), "--profile", str(profile_path),
        "--ornith-url", args.decoder, "--source", f"{input_sink}.monitor", "--sink", output_sink,
        "--vad", str(args.vad), "--echo-cancelled-input",
    ]
    error = input_start_ns = None
    with (isolated_client_command(command, directory, (*decoder_ports, local_port(portal))) as isolated,
          SpeakerMonitor(output_sink, directory / output_name, sample_rate=24_000) as monitor,
          (directory / "client.log").open("x") as log):
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": os.pathsep.join(
            str(path) for path in (args.harness, args.suite, *args.client_dep)), "PYTHONDONTWRITEBYTECODE": "1",
            "PHOSPHOR_V3_FIXTURE_CALL_IDS": "1" if fixture_call_ids else "0"}
        client = subprocess.Popen(isolated, cwd=args.harness, env=env, text=True,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        tracker = ClientEvents(client, log)
        try:
            tracker.wait(lambda: one_event(tracker.rows, "listening"),
                         "the deployed voice client did not listen", timeout=15)
            ready = tracker.wait(lambda: one_event(tracker.rows, "voice_validation_ready"),
                                 "the production PCM validation socket did not open", timeout=4)
            endpoint = Path(ready["socket"])
            if not endpoint.is_socket() or endpoint.parent.stat().st_mode & 0o077 or ready["frame_bytes"] != 640:
                raise ValueError("unexpected production PCM input socket")
            input_start_ns = inject(endpoint, pcm, trailing_seconds=trailing_seconds)
            expires = time.monotonic() + followup_seconds
            while time.monotonic() < expires and client.poll() is None:
                time.sleep(min(.15, max(0.0, expires - time.monotonic())))
            if client.poll() is not None:
                error = f"Ornith client exited before completing the capture window ({client.returncode})"
        except (OSError, RuntimeError, ValueError) as exc:
            error = str(exc)
        finally:
            stop(client)
            tracker.reader.join(timeout=5)
            client.stdout.close()
    return tracker.rows, monitor.blocks, input_start_ns, error


def collect(args, directory, pcm, profile_path, decoder_ports, discovery, latency, sinks):
    portal_rows = []
    token = secrets.token_hex()
    token_path = directory / "portal-auth"
    token_path.touch(mode=0o600, exist_ok=False)
    token_path.write_text(token + "\n")
    start_ns = time.monotonic_ns()
    try:
        with benchmark_portal(args.source, discovery, latency, token, portal_rows.append,
                              require_call_ids=args.fixture_call_ids) as portal:
            events, blocks, _, error = collect_voice(
                args, directory, pcm, profile_path, decoder_ports, sinks, portal, token_path,
                output_name="output.wav", trailing_seconds=1.5, followup_seconds=args.timeout,
                fixture_call_ids=args.fixture_call_ids,
            )
        audible = any(block["peak"] >= 200 for block in blocks)
        return events, portal_rows, start_ns, audible, error
    finally:
        token_path.unlink(missing_ok=True)


def replay(args, rows, definitions):
    base = json.loads(args.profile.read_text())
    profile = {**base, "system_prompt": INSTRUCTIONS + DISCOVERY_INSTRUCTION,
               "log_voice_diagnostics": True, "live_validation_audio": True}
    ports = local_port(profile["speech_worker_url"], speech=True), local_port(args.decoder)
    if not profile.get("duplex") or subprocess.check_output([
            "git", "-C", str(args.harness), "rev-parse", "HEAD"], text=True).strip() != args.client_revision:
        raise ValueError("benchmark needs the pinned production Ornith duplex client")
    discovery, = (tool for tool in json.loads(args.catalog.read_text())["tools"] if tool["function"]["name"] == "tool_search")
    names = {tool["name"] for tool in definitions}
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    profile_path = args.output / "benchmark-profile.json"
    frozen_profile = json.dumps(profile, indent=2) + "\n"
    with (args.output / "capture.lock").open("a") as lock, isolated_replay_sinks() as sinks:
        flock(lock, LOCK_EX | LOCK_NB)
        if not profile_path.exists():
            profile_path.write_text(frozen_profile)
        if profile_path.read_text() != frozen_profile:
            raise ValueError("refusing to change the frozen Ornith benchmark profile")
        for row in rows:
            identity = {"runtime_id": args.runtime_id, "manifest_sha256": args.manifest_sha256,
                        "recording_id": row["recording_id"], "input_sha256": row["input_sha256"],
                        "trailing_seconds": args.timeout, "realtime": args.decoder, "bridge": TRANSPORT,
                        "instructions": profile["system_prompt"], "client_revision": args.client_revision,
                        "profile_sha256": digest(profile_path), "vad_sha256": digest(args.vad),
                        "fixture_call_ids": args.fixture_call_ids,
                        "runner_sha256": digest(Path(__file__)),
                        "portal_sha256": digest(Path(__file__).with_name("ornith_duplex_v3_portal.py"))}
            folder = args.output / row["recording_id"]
            receipt = folder / "replay.json"
            if receipt.is_file():
                previous = json.loads(receipt.read_text())
                if (previous["identity"] != identity or previous["output_sha256"] != digest(folder / "output.wav")
                        or any(digest(folder / name) != value for name, value in previous["raw_sha256"].items())):
                    raise ValueError("resume requires the original benchmark configuration and raw evidence")
                continue
            folder.mkdir(mode=0o700)
            pcm = subprocess.check_output(["ffmpeg", "-nostdin", "-loglevel", "error", "-i",
                                           str(args.release / row["input"]), "-ac", "1", "-ar", "16000",
                                           "-f", "s16le", "pipe:1"])
            events, portal, start, audible, error = collect(args, folder, pcm, profile_path, ports,
                                                           discovery, row["latency_profile"], sinks)
            (folder / "events.json").write_text(json.dumps(events, indent=2) + "\n")
            (folder / "portal.json").write_text(json.dumps(portal, indent=2) + "\n")
            trace = {
                "identity": identity, "sample_rate": 24_000, "output_sha256": digest(folder / "output.wav"),
                "raw_sha256": {name: digest(folder / name) for name in ("client.log", "events.json", "portal.json")},
                "capture_error": error, "audible_playback": audible, "playback_clock": "independent_pipewire_monitor",
                "tool_event_clock": "portal_request_and_result_ready",
                "simulated_tool_delay_s": PROFILE_DELAY_S[row["latency_profile"]],
                "tool_bridge_connected": bool(one_event(events, "listening")),
                "events": [{**event, "type": {"turn_failed": "response.done", "barge_in": "response.cancel"}.get(
                    event["event"], event["event"]), **({"status": "error"} if event["event"] == "turn_failed" else {}),
                            "time_s": (1_000 * event["monotonic_us"] - start) / 1e9} for event in events],
                "captions": [], **link_native_results(events, portal, names, start,
                                                       require_call_ids=args.fixture_call_ids),
            }
            temporary = receipt.with_suffix(".tmp")
            temporary.write_text(json.dumps(trace, indent=2, allow_nan=False) + "\n")
            temporary.replace(receipt)
            print(json.dumps({"recording_id": row["recording_id"], "captured": audible, "error": error,
                              "native_fixture_receipts": len(trace["calls"])}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "release", "manifest", "output", "harness", "suite", "client-python", "profile", "catalog", "vad"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).absolute())
    for name in ("manifest-sha256", "client-revision", "runtime-id", "decoder"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--client-dep", action="append", type=Path, default=[])
    parser.add_argument("--recording", action="append")
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--fixture-call-ids", action="store_true",
                        help="Require native call ID digests from the patched local validation client.")
    args = parser.parse_args()
    if not 5 <= args.timeout <= 120:
        parser.error("the fixed trailing capture window must be between 5 and 120 seconds")
    definitions, _, rows = load_inputs(args.source, args.manifest, args.manifest_sha256, args.release)
    if args.recording:
        selected = set(args.recording)
        rows = [row for row in rows if row["recording_id"] in selected]
        if len(rows) != len(selected):
            parser.error("a recording ID does not exist in the pinned v3 inventory")
    replay(args, rows, definitions)


if __name__ == "__main__":
    main()
