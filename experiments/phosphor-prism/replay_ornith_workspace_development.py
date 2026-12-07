"""Replay a workspace development task through the production Ornith client."""

import argparse
from contextlib import contextmanager
from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from replay_egg_duplex_barge import SpeakerMonitor, one_event
from replay_egg_production_voice import inject, turn_boundary
from replay_ornith_workstation_duplex import ClientEvents
from run_prism_intent_replay import stop


def snapshot(workspace):
    contents = {}
    for path in sorted(workspace.rglob("*")):
        name = path.relative_to(workspace).as_posix()
        if path.is_file() and not path.is_symlink():
            with path.open("rb") as stream:
                contents[name] = file_digest(stream, "sha256").hexdigest()
        else:
            contents[name] = None
    return contents


def expected_snapshot(files):
    return {name: sha256(content.encode()).hexdigest() for name, content in files.items()}


def has_operations(effects, expected):
    remaining = iter(effects)
    return all(any(all(effect[key] == value for key, value in requested.items())
                   for effect in remaining) for requested in expected)


@contextmanager
def client_invocation(command, args, output):
    if not getattr(args, "loopback_isolate", False):
        yield command
        return
    from ornith_duplex_v3_portal import isolated_client_command

    profile = json.loads(args.profile.read_text())
    endpoints = (args.tools_url, args.ornith_url, profile["speech_worker_url"])
    parsed = [urlsplit(value) for value in endpoints]
    if any(endpoint.hostname != "127.0.0.1" or not endpoint.port for endpoint in parsed):
        raise ValueError("the isolated workspace probe requires explicit IPv4 loopback endpoints")
    with TemporaryDirectory(prefix="portal-state-", dir=output) as state:
        token = Path(state) / "portal.token"
        token.touch(mode=0o600, exist_ok=False)
        token.write_bytes(args.token_file.read_bytes())
        command[command.index("--token-file") + 1] = str(token)
        with isolated_client_command(command, output, [endpoint.port for endpoint in parsed]) as isolated:
            yield isolated


def collect(args, case, fixture, output):
    command = [
        sys.executable, "-u", "-m", "sophon_harness.cli", "--tools-url", args.tools_url,
        "--token-file", str(args.token_file), "voice", "--suite", str(args.suite), "--profile", str(args.profile),
        "--ornith-url", args.ornith_url, "--source", args.capture_source, "--sink", args.speaker_sink,
        "--vad", str(args.vad), "--echo-cancelled-input",
    ]
    speaker_capture = output / "speaker.wav"
    fault = None
    with (client_invocation(command, args, output) as invocation, (output / "client.log").open("x") as log,
          SpeakerMonitor(args.speaker_sink, speaker_capture) as monitor):
        client = subprocess.Popen(invocation, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        tracker = ClientEvents(client, log)
        try:
            tracker.wait(lambda: one_event(tracker.rows, "listening"), "production client did not listen", timeout=15)
            ready = one_event(tracker.rows, "voice_validation_ready")
            if ready is None:
                raise RuntimeError("production client missed the validation socket")
            endpoint = Path(ready["socket"])
            if not endpoint.is_socket() or endpoint.parent.stat().st_mode & 0o077 or ready["frame_bytes"] != 640:
                raise ValueError("unexpected private PCM socket or frame size")
            inject(endpoint, fixture)
            tracker.wait(lambda: turn_boundary(tracker.rows)[1], "single committed reply did not terminate",
                         timeout=args.timeout)
        except (OSError, RuntimeError) as error:
            fault = str(error)
        finally:
            stop(client)
            tracker.reader.join(timeout=5)
            client.stdout.close()
    rows = tracker.rows
    commits, terminal = turn_boundary(rows)
    effects = [entry["workspace_effect"] for line in args.gateway_log.read_text().splitlines()
               if "workspace_effect" in (entry := json.loads(line))]
    after = snapshot(args.workspace)
    native_calls = [row for row in rows if row["event"] == "tool_call" and "workspace_file" in row["names"]]
    auto_selected = sum(
        any(call["name"] == "workspace_file" for call in row.get("calls", [])) for row in rows
        if row["event"] == "voice_native_decision" and row.get("committed") is True and row.get("tool_choice") == "auto"
    )
    (output / "events.json").write_text(json.dumps(rows, indent=2) + "\n")
    (output / "speaker-blocks.json").write_text(json.dumps(monitor.blocks, indent=2) + "\n")
    return {
        "case": case["id"], "input_sha256": sha256(fixture).hexdigest(),
        "initial_workspace": expected_snapshot(case["initial_files"]), "final_workspace": after,
        "exact_end_state": after == expected_snapshot(case["expected_files"]),
        "required_operations_observed": has_operations(effects, case["expected_operations"]),
        "workspace_gateway_effects": effects, "native_workspace_dispatches": len(native_calls),
        "automatic_native_workspace_rounds": auto_selected, "committed_generations": commits,
        "completed_playback": bool(terminal and terminal["event"] == "turn_complete"
                                   and one_event(rows, "first_non_silent_pcm", commits[0])
                                   and any(block["peak"] >= 200 for block in monitor.blocks)),
        "speaker_sha256": sha256(speaker_capture.read_bytes()).hexdigest(),
        "prepared_replies": [row["text"] for row in rows if row["event"] == "voice_reply_prepared"],
        "terminal_event": terminal["event"] if terminal else None,
        "error": fault, "scope": "Production client validation socket, isolated host workspace and virtual speaker",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "fixture", "workspace", "out", "profile", "token-file", "suite", "vad", "gateway-log"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("case", "pcm-sha256", "capture-source", "speaker-sink", "tools-url", "ornith-url"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--timeout", type=int, default=125)
    parser.add_argument("--loopback-isolate", action="store_true")
    args = parser.parse_args()
    cases = {case["id"]: case for case in json.loads(args.panel.read_text())}
    case = cases[args.case]
    if snapshot(args.workspace) != expected_snapshot(case["initial_files"]):
        raise ValueError("workspace differs from the frozen starting state")
    fixture = args.fixture.read_bytes()
    if not fixture or len(fixture) % 2 or sha256(fixture).hexdigest() != args.pcm_sha256:
        raise ValueError("workspace fixture PCM changed")
    args.out.mkdir(mode=0o700)
    result = collect(args, case, fixture, args.out)
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
