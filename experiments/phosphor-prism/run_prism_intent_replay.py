"""Run frozen Prism intent inputs through an isolated production client process."""

import argparse
from contextlib import contextmanager
import hashlib
import hmac
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import time
from urllib.parse import urlsplit
import wave

from replay_prism_deployed_tools import command, events, replay_input
from tool_intent_panel import TOOLS, load_panel, score_intent


PORTAL_CATALOG = "/api/tools"
THINKING_STATUS = "/api/harness/speak-thinking"
PORTAL_CORE = re.compile(r"/api/tools/([a-z_]+)/call")
SAFE_TOOLS = TOOLS | {"tool_search"}
PCM_OPTIONS = ("--raw", "--format=s16le", "--channels=1", "--latency-msec=40")
SESSION_CAPACITY = "1013 (try again later) acoustic session capacity"


def scoped_post(tool, body, workspace=None):
    if workspace is None:
        return tool in SAFE_TOOLS, None
    if tool == "tool_search":
        return True, None
    if tool != "workspace_file":
        return False, None
    try:
        arguments = json.loads(body)["arguments"]
        raw_path = arguments["path"]
        if not isinstance(raw_path, str) or not raw_path.strip() or len(raw_path.strip()) > 4096:
            return False, None
        target = (workspace / Path(raw_path.strip()).expanduser()).resolve()
    except (KeyError, TypeError, ValueError, OSError, RuntimeError):
        return False, None
    if not target.is_relative_to(workspace):
        return False, None
    return True, {"action": arguments.get("action"), "relative_path": str(target.relative_to(workspace))}


def portal(args):
    """Forward the production catalog and the selected panel's scoped operations."""
    import httpx

    origin = urlsplit(args.upstream)
    if (origin.scheme != "http" or origin.hostname not in {"127.0.0.1", "::1", "localhost"}
            or origin.username or origin.password or origin.path not in {"", "/"} or origin.query or origin.fragment):
        raise ValueError("the replay portal requires a loopback HTTP origin")
    local_auth = "Bearer " + args.token.read_text().strip()
    upstream_auth = "Bearer " + args.upstream_token.read_text().strip()
    workspace = getattr(args, "workspace", None)
    workspace = workspace.resolve(strict=True) if workspace is not None else None
    if workspace is not None and not workspace.is_dir():
        raise ValueError("the scoped workspace must be an existing directory")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *details):
            pass

        def relay(self):
            authorization = self.headers.get("Authorization", "").encode()
            if not hmac.compare_digest(authorization, local_auth.encode()):
                self.send_error(401)
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self.send_error(400)
                return
            if size < 0 or size > 65536:
                self.send_error(413)
                return
            body = self.rfile.read(size)
            upstream_tool = PORTAL_CORE.fullmatch(self.path)
            post_allowed, effect = (scoped_post(upstream_tool[1], body, workspace)
                                    if self.command == "POST" and upstream_tool else (False, None))
            read_paths = {PORTAL_CATALOG, THINKING_STATUS} if args.thinking_status else {PORTAL_CATALOG}
            permitted = ((self.command == "GET" and self.path in read_paths)
                         or post_allowed)
            if permitted:
                headers = {"Authorization": upstream_auth, "Content-Type": "application/json"}
                if cookie := self.headers.get("Cookie"):
                    headers["Cookie"] = cookie
                try:
                    result = upstream.request(self.command, self.path, content=body, headers=headers)
                    status, payload = result.status_code, result.content
                    if self.path == PORTAL_CATALOG and status == 200:
                        print(json.dumps({"catalog_sha256": hashlib.sha256(payload).hexdigest()}), flush=True)
                except httpx.HTTPError:
                    status, payload = 502, b'{"error":"production_portal_unavailable"}'
            else:
                status, payload = 403, b'{"error":"operation_outside_intent_replay"}'
            row = {"method": self.command, "path": self.path, "status": status}
            if effect:
                try:
                    response = json.loads(payload) if status == 200 else {}
                except ValueError:
                    response = {}
                result = response.get("result", {}) if isinstance(response, dict) else {}
                row["workspace_effect"] = {
                    **effect,
                    "reported_error": status != 200 or not isinstance(result, dict)
                    or not result or bool(result.get("error") or result.get("ok") is False),
                    "response_sha256": hashlib.sha256(payload).hexdigest(),
                }
            print(json.dumps(row), flush=True)
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        do_GET = relay
        do_POST = relay
        do_DELETE = relay

    with httpx.Client(base_url=args.upstream, timeout=22, trust_env=False) as upstream:
        with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
            print(json.dumps({"listening": args.port}), flush=True)
            server.serve_forever()


def wait_for_capture(source, client, event_path):
    index = next(line.split()[0] for line in command("pactl", "list", "short", "sources").splitlines()
                 if line.split()[1] == source)
    expires = time.monotonic() + 10
    while client.poll() is None and time.monotonic() < expires:
        streams = json.loads(command("pactl", "-f", "json", "list", "source-outputs"))
        route_open = any(str(stream["source"]) == index and
                         stream["properties"].get("application.name") == "Phosphor microphone" for stream in streams)
        if route_open and event_path.is_file() and any(row["type"] == "client.trace_session" for row in events(event_path)):
            return
        time.sleep(.1)
    raise RuntimeError("the deployed client did not admit the isolated microphone session")


def stop(process):
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def rejected_admission(case_dir):
    event_path, log = case_dir / "events.jsonl", case_dir / "client.log"
    if not log.is_file() or SESSION_CAPACITY not in log.read_text(errors="replace"):
        return False
    return not event_path.is_file() or not any(row["type"] == "client.trace_session" for row in events(event_path))


@contextmanager
def admitted_prism_client(client_command, *, directory, source, cwd, env):
    """Keep the single-session admission retry consistent across production replays."""
    log = directory / "client.log"
    event_path = directory / "events.jsonl"
    for attempt in range(1, 6):
        with log.open("xb") as stream:
            client = subprocess.Popen(client_command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT)
            try:
                wait_for_capture(source, client, event_path)
            except (OSError, RuntimeError):
                stop(client)
                if attempt == 5 or not rejected_admission(directory):
                    raise
            else:
                try:
                    yield client
                finally:
                    stop(client)
                return
        for item in (log, event_path):
            if item.is_file():
                item.rename(item.with_name(f"admission-{attempt}-{item.name}"))
        time.sleep(6)


def deployed_client_command(args, event_path, input_sink, output_sink):
    return [
        str(args.client_python), "-u", "-m", "training_suite", "sophon-live-mic", "--url", args.url,
        "--token-file", str(args.token), "--commit-silence-ms", "1024", "--playback-prebuffer-ms", "900",
        "--trace-tools", "--source", f"{input_sink}.monitor", "--sink", output_sink,
        "--vad-model", str(args.vad), "--events", str(event_path),
    ]


def capture_deployed_input(args, case_dir, pcm, input_sink, output_sink, *, fixed_tail=False):
    case_dir.mkdir(mode=0o700)
    event_path = case_dir / "events.jsonl"
    client_env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
    error = None
    client_command = deployed_client_command(args, event_path, input_sink, output_sink)
    with (case_dir / "speaker.pcm").open("wb") as recorded:
        capture = subprocess.Popen(["parec", *PCM_OPTIONS, "--rate=24000", "--client-name=Prism replay recorder",
                                    f"--device={output_sink}.monitor"], stdout=recorded)
        try:
            with admitted_prism_client(client_command, directory=case_dir, source=f"{input_sink}.monitor",
                                       cwd=args.deployed_suite, env=client_env) as client:
                subprocess.run(["pacat", "--playback", *PCM_OPTIONS, "--rate=16000", f"--device={input_sink}"],
                               input=pcm + bytes(16_000), check=True, timeout=max(35, len(pcm) / 32_000 + 10))
                expires = time.monotonic() + args.timeout
                while time.monotonic() < expires and client.poll() is None:
                    if not fixed_tail and any(row["type"] == "playback.acknowledged" for row in events(event_path)):
                        break
                    time.sleep(.15)
                if fixed_tail and client.poll() is not None:
                    error = f"capture client exited before the window ended ({client.returncode})"
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            error = str(exc)
        finally:
            stop(capture)

    speaker_pcm = (case_dir / "speaker.pcm").read_bytes()
    speaker_pcm = speaker_pcm[:len(speaker_pcm) // 2 * 2]
    with wave.open(str(case_dir / "speaker.wav"), "wb") as recording:
        recording.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        recording.writeframes(speaker_pcm)
    (case_dir / "speaker.pcm").unlink()
    rows = events(event_path) if event_path.exists() else []
    return rows, error, any(speaker_pcm)


def run_case(args, case, pcm, input_sink, output_sink):
    rows, error, nonzero_speaker_pcm = capture_deployed_input(args, args.output / case.name, pcm, input_sink, output_sink)
    commit = next((row for row in rows if row["type"] == "input.committed"), None)
    first = next((row for row in rows if row["type"] == "client.first_pcm_received"), None)
    return {"case": case.name, "spoken_input_sha256": hashlib.sha256(pcm).hexdigest(),
            "error": error, "committed": commit is not None,
            "playback_drained": any(row["type"] == "client.playback_drained" for row in rows),
            "playback_acknowledged": any(row["type"] == "playback.acknowledged" for row in rows),
            "nonzero_speaker_pcm": nonzero_speaker_pcm,
            "first_client_pcm_after_commit_ms": ((first["monotonic_ns"] - commit["monotonic_ns"]) / 1e6
                                                  if commit and first else None),
            **score_intent(case, rows)}


def resume_replay(output, digests):
    ledger = output / "replay.jsonl"
    rows = events(ledger)
    names = [row["case"] for row in rows]
    if len(set(names)) != len(names) or any(digests.get(row["case"]) != row["spoken_input_sha256"] for row in rows):
        raise ValueError("existing replay receipts do not match the frozen input inventory")
    keep = {name for name in names if not rejected_admission(output / name)}
    archive = output / f"previous-attempt-{time.time_ns()}"
    archive.mkdir(mode=0o700)
    shutil.copyfile(ledger, archive / ledger.name)
    staged = archive / "replay.resuming"
    with staged.open("x") as rewritten:
        for row in rows:
            if row["case"] in keep:
                print(json.dumps(row), file=rewritten)
    staged.replace(ledger)
    for name in digests.keys() - keep:
        if (output / name).is_dir():
            (output / name).rename(archive / name)
    return keep


@contextmanager
def isolated_replay_sinks():
    input_sink = f"prism_replay_{os.getpid()}_input"
    output_sink = f"prism_replay_{os.getpid()}_output"
    modules = []
    try:
        for name, rate in ((input_sink, 16000), (output_sink, 24000)):
            modules.append(command("pactl", "load-module", "module-null-sink", f"sink_name={name}",
                                   f"rate={rate}", "channels=1", "format=s16le"))
        yield input_sink, output_sink
    finally:
        for module in reversed(modules):
            command("pactl", "unload-module", module)


def replay(args):
    panel = load_panel(args.panel)
    manifest = json.loads((args.inputs / "manifest.json").read_text())
    digests = {row["case"]: row["sha256"] for row in events(args.inputs / "inputs.jsonl")}
    if (manifest["panel_sha256"] != hashlib.sha256(args.panel.read_bytes()).hexdigest()
            or set(digests) != set(panel) or manifest["cases"] != len(panel)):
        raise ValueError("the panel does not match the frozen audio inventory")
    order = list(panel)
    random.Random(3127).shuffle(order)
    inputs = {name: replay_input(args.inputs, name) for name in order}
    for name, pcm in inputs.items():
        if hashlib.sha256(pcm).hexdigest() != digests[name]:
            raise ValueError(f"the frozen recording changed for {name}")
    if args.resume:
        completed = resume_replay(args.output, digests)
    else:
        args.output.mkdir(mode=0o700)
        completed = set()
    with isolated_replay_sinks() as (input_sink, output_sink):
        mode = "a" if args.resume else "x"
        with (args.output / "replay.jsonl").open(mode, buffering=1) as results:
            for name in (name for name in order if name not in completed):
                case = panel[name]
                before = observe_read_host(case) if args.observe_read_host else None
                result = run_case(args, case, inputs[name], input_sink, output_sink)
                if before is not None:
                    witness = args.output / name / "read-witness.json"
                    evidence = {"before": before, "after": observe_read_host(case)}
                    with witness.open("x") as stream:
                        json.dump(evidence, stream, indent=2)
                        stream.write("\n")
                    result["read_witness_sha256"] = hashlib.sha256(witness.read_bytes()).hexdigest()
                print(json.dumps(result), file=results)
                print(json.dumps(result), flush=True)


def observe_read_host(case):
    from egg_intent_effects import host_observation

    return {"monotonic_ns": time.monotonic_ns(), "wall_ns": time.time_ns(),
            "facts": host_observation({"expected_tool": case.expected_tool, "pair": case.pair})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    relay = commands.add_parser("portal")
    relay.set_defaults(run=portal)
    relay.add_argument("--port", type=int, required=True)
    relay.add_argument("--upstream", required=True)
    relay.add_argument("--upstream-token", type=Path, required=True)
    relay.add_argument("--token", type=Path, required=True)
    relay.add_argument("--workspace", type=Path, help="Forward only tool discovery and files inside this workspace")
    relay.add_argument("--thinking-status", action="store_true", help="Read the isolated portal's reasoning setting")
    driver = commands.add_parser("replay")
    driver.set_defaults(run=replay)
    for name in ("panel", "inputs", "output", "token", "deployed-suite", "client-python", "vad"):
        driver.add_argument(f"--{name}", type=Path, required=True)
    driver.add_argument("--url", required=True)
    driver.add_argument("--timeout", type=float, default=120)
    driver.add_argument("--resume", action="store_true", help="Keep completed cases and retry cases without an admitted session")
    driver.add_argument("--observe-read-host", action="store_true",
                        help="Capture independent local read-only tool witnesses before and after each utterance")
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
