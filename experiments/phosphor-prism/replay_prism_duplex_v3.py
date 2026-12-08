"""Capture Full-Duplex-Bench v3 through the deployed Prism microphone client."""

import argparse
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
import json
import subprocess
import sys
from urllib.parse import urlsplit

from run_prism_intent_replay import capture_deployed_input, isolated_replay_sinks
from replay_prism_deployed_tools import command


BENCHMARK = Path(__file__).resolve().parents[1] / "sophon-omni-native"
sys.path.insert(0, str(BENCHMARK))
from duplex_v3_mock_bindings import PROFILE_DELAY_S, ToolMockBindings
from prepare_duplex_v3 import ARCHIVE_SHA256, SOURCE_HASHES, digest, load_upstream
from replay_duplex_v3 import INSTRUCTIONS, native_trace, write_latency_profile


TRANSPORT = "prism-microphone-client-pipewire-mcp-v1"


def load_inputs(source, manifest_path, expected_digest, release):
    if digest(manifest_path) != expected_digest:
        raise ValueError("the Full-Duplex-Bench v3 manifest digest changed")
    manifest = json.loads(manifest_path.read_text())
    _, definitions, mocks = load_upstream(source)
    rows = manifest["recordings"]
    if (manifest["archive_sha256"] != ARCHIVE_SHA256 or manifest["source_sha256"] != SOURCE_HASHES
            or manifest["tool_definitions"] != definitions or len(rows) != 100
            or len({row["recording_id"] for row in rows}) != 100):
        raise ValueError("the v3 inventory differs from the pinned benchmark")
    for row in rows:
        path = release / row["input"]
        if digest(path) != row["input_sha256"] or digest(path.with_name("metadata.json")) != row["metadata_sha256"]:
            raise ValueError(f"the v3 input changed for {row['recording_id']}")
    return definitions, mocks, rows


def playback_receipt(raw_events, bindings):
    # The production event file keeps final-text metadata and prints the visible text in its separate log.
    events = [{**event, "time_s": event["elapsed_ms"] / 1000} for event in raw_events]
    calls, _ = native_trace([event for event in events if event["type"] != "response.text.final"], bindings)
    return {
        "calls": calls, "captions": [], "events": events,
        "tool_bridge_connected": any(event["type"] == "client.trace_session" for event in events),
        "playback_acknowledgments": sum(event["type"] == "playback.acknowledged" for event in events),
        "playback_clock": "independent_pipewire_monitor",
    }


def replay(args, rows, definitions, mocks):
    profile = json.loads(args.profile.read_text())
    mcp = profile.get("mcp", {})
    mock_arguments = [str(BENCHMARK / "native_duplex_v3_mcp.py"), "--source", str(args.source),
                      "--latency-config", str(args.latency_config)]
    if (profile.get("phosphor_harness") is not None or mcp.get("args") != mock_arguments
            or set(mcp.get("allowlist", [])) != {tool["name"] for tool in definitions}
            or "result_bindings" in mcp or profile.get("system_prompt") != INSTRUCTIONS
            or profile.get("qwen4", {}).get("reasoning_effort") not in {"low", "medium", "high"}):
        raise ValueError("the served profile must use native thinking and only the pinned local v3 fixtures")
    if command("git", "-C", str(args.deployed_suite), "rev-parse", "HEAD") != args.client_revision:
        raise ValueError("the deployed microphone client checkout differs from its pinned revision")
    endpoint = urlsplit(args.url)
    if (endpoint.scheme != "ws" or endpoint.hostname not in {"127.0.0.1", "::1", "localhost"}
            or endpoint.username is not None or endpoint.path != "/acoustic" or endpoint.query or endpoint.fragment):
        raise ValueError("the deployed benchmark requires a local acoustic endpoint")
    client_path = args.deployed_suite / "training_suite/sophon_live_client.py"
    deployed_bytes = subprocess.check_output(["git", "-C", str(args.deployed_suite), "show",
                                              "HEAD:training_suite/sophon_live_client.py"])
    if client_path.read_bytes() != deployed_bytes:
        raise ValueError("the deployed microphone client differs from the pinned source")
    bindings = ToolMockBindings(definitions, mocks)
    config = {
        "name": TRANSPORT, "client_revision": args.client_revision, "client_sha256": digest(client_path),
        "vad_sha256": digest(args.vad), "profile_sha256": digest(args.profile),
        "runner_sha256": digest(Path(__file__)),
        "capture_sha256": digest(Path(__file__).with_name("run_prism_intent_replay.py")),
        "fixture_modules_sha256": {name: digest(BENCHMARK / name) for name in (
            "native_duplex_v3_mcp.py", "duplex_v3_mock_bindings.py", "prepare_duplex_v3.py", "replay_duplex_v3.py",
        )},
        "ffmpeg": command("ffmpeg", "-version").splitlines()[0],
    }
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)
    with args.latency_config.with_suffix(".lock").open("a") as lock, isolated_replay_sinks() as sinks:
        flock(lock, LOCK_EX | LOCK_NB)
        for row in rows:
            name = row["recording_id"]
            identity = {
                "runtime_id": args.runtime_id, "manifest_sha256": args.manifest_sha256, "recording_id": name,
                "input_sha256": row["input_sha256"], "trailing_seconds": args.timeout,
                "realtime": args.url, "bridge": TRANSPORT, "instructions": INSTRUCTIONS,
            }
            folder = args.output / name
            receipt_path = folder / "replay.json"
            event_path = folder / "events.jsonl"
            if receipt_path.is_file():
                previous = json.loads(receipt_path.read_text())
                event_digest = digest(event_path) if event_path.is_file() else None
                if (previous["identity"] != identity or previous["client_dispatch_profile"] != config
                        or previous["output_sha256"] != digest(folder / "output.wav")
                        or previous["client_events_sha256"] != event_digest
                        or previous["client_log_sha256"] != digest(folder / "client.log")):
                    raise ValueError(f"stored client replay changed for {name}")
                continue
            write_latency_profile(args.latency_config, row["latency_profile"])
            pcm = subprocess.check_output(["ffmpeg", "-nostdin", "-loglevel", "error", "-i",
                                           str(args.release / row["input"]), "-ac", "1", "-ar", "16000",
                                           "-f", "s16le", "pipe:1"])
            raw_events, error, nonzero_pcm = capture_deployed_input(args, folder, pcm, *sinks, fixed_tail=True)
            output = folder / "output.wav"
            (folder / "speaker.wav").rename(output)
            trace = {
                "identity": identity, "client_dispatch_profile": config, "sample_rate": 24_000,
                "output_sha256": digest(output), "capture_error": error, "nonzero_playback_pcm": nonzero_pcm,
                "client_events_sha256": digest(event_path) if event_path.is_file() else None,
                "client_log_sha256": digest(folder / "client.log"),
                "simulated_tool_delay_s": PROFILE_DELAY_S[row["latency_profile"]],
                **playback_receipt(raw_events, bindings),
            }
            proposed = receipt_path.with_suffix(".tmp")
            proposed.write_text(json.dumps(trace, indent=2, allow_nan=False) + "\n")
            proposed.replace(receipt_path)
            print(json.dumps({"recording_id": name, "calls": len(trace["calls"]), "nonzero_playback_pcm": nonzero_pcm,
                              "playback_acknowledgments": trace["playback_acknowledgments"], "capture_error": error}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("source", "release", "manifest"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("verify-inputs")
    live = modes.add_parser("replay")
    for path in ("output", "profile", "latency-config", "deployed-suite", "client-python", "token", "vad"):
        live.add_argument(f"--{path}", type=Path, required=True)
    for name in ("url", "runtime-id", "client-revision"):
        live.add_argument(f"--{name}", required=True)
    live.add_argument("--timeout", type=float, default=60)
    live.add_argument("--recording", action="append")
    args = parser.parse_args()
    definitions, mocks, rows = load_inputs(args.source, args.manifest, args.manifest_sha256, args.release)
    if args.mode == "verify-inputs":
        print(json.dumps({"recordings_verified": len(rows), "local_tool_schemas_verified": len(definitions)}))
        return
    if not 5 <= args.timeout <= 120:
        parser.error("the fixed trailing capture window must be between 5 and 120 seconds")
    if args.recording:
        selected = set(args.recording)
        rows = [row for row in rows if row["recording_id"] in selected]
        if len(rows) != len(selected):
            parser.error("a recording ID does not exist in the pinned inventory")
    replay(args, rows, definitions, mocks)


if __name__ == "__main__":
    main()
