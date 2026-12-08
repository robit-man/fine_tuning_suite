"""Measure production Ornith floor transfer with private workstation audio routes."""

import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from threading import Condition, Thread
import time
from urllib.parse import urlsplit

from egg_intent_effects import ARITHMETIC, assess_effect, host_observation
from replay_egg_duplex_barge import AUDIBLE_PEAK, SpeakerMonitor, classify, one_event
from replay_egg_production_voice import TERMINAL, inject
from run_prism_intent_replay import command, stop
from tool_horizon_recording import file_sha, next_attempt, publish_receipt, recording_directory


class ClientEvents:
    def __init__(self, client, log):
        self.client = client
        self.log = log
        self.rows = []
        self.condition = Condition()
        self.reader = Thread(target=self.read)
        self.reader.start()

    def read(self):
        for line in self.client.stdout:
            self.log.write(line)
            self.log.flush()
            if line.startswith('{"event":'):
                row = json.loads(line)
                row.update(monotonic_us=time.monotonic_ns() // 1000, realtime_us=time.time_ns() // 1000)
                with self.condition:
                    self.rows.append(row)
                    self.condition.notify_all()
        with self.condition:
            self.condition.notify_all()

    def wait(self, check, stage, *, timeout):
        deadline = time.monotonic() + timeout
        with self.condition:
            while True:
                if result := check():
                    return result
                remaining = deadline - time.monotonic()
                if remaining <= 0 or self.client.poll() is not None:
                    raise TimeoutError(stage)
                self.condition.wait(min(remaining, .020))


def load_fixture(base, item):
    path = base / item["pcm"]
    raw = path.read_bytes()
    if not raw or len(raw) % 2 or sha256(raw).hexdigest() != item["sha256"]:
        raise ValueError(f"unexpected fixture PCM16 digest: {path}")
    return raw


def terminal(events, generation):
    return next((row for row in events if row["event"] in TERMINAL
                 and row.get("generation") == generation), None)


def score(case, events, blocks, old, fresh, injection_ns, before, after):
    commits = {row["generation"]: row["monotonic_us"] for row in events if row["event"] == "turn_committed"}
    barge = one_event(events, "barge_in", old) if old is not None else None
    unexpected_dispatches = [
        row["names"] for row in events if row["event"] == "tool_call"
        and (row.get("generation") not in commits or row["monotonic_us"] < commits[row["generation"]])
    ]
    return_rows = [row for row in events if row.get("generation") == fresh]
    expected_barge = case["kind"] == "interrupt"
    audible_at_injection = injection_ns is not None and any(
        injection_ns - 150_000_000 <= block["read_ns"] < injection_ns and block["peak"] >= AUDIBLE_PEAK
        for block in blocks
    )
    result = {
        "case": case["id"],
        "kind": case["kind"],
        "injection_ns": injection_ns,
        "committed_generations": list(commits),
        "prior_generation": old,
        "reply_generation": fresh,
        "prior_speaker_audible_near_injection": audible_at_injection,
        "prior_terminal": (terminal(events, old) or {}).get("event"),
        "new_terminal": (terminal(events, fresh) or {}).get("event"),
        "barge_in_detected": barge is not None,
        "barge_in_ms_from_injection": (
            (barge["monotonic_us"] * 1000 - injection_ns) / 1_000_000
            if barge is not None and injection_ns is not None else None
        ),
        "pre_commit_dispatches": unexpected_dispatches,
        "prepared_initial_reply": [
            row["text"] for row in events if row["event"] == "voice_reply_prepared"
            and row.get("generation") == old
        ],
        "prepared_followup_reply": [
            row["text"] for row in return_rows if row["event"] == "voice_reply_prepared"
        ] if fresh is not None else [],
        "native_calls": [
            call["name"] for row in events if row["event"] == "voice_native_decision"
            and row.get("committed") is True for call in row.get("calls", ())
        ],
    }
    if expected_barge and injection_ns is not None and fresh is not None:
        result["monitor"] = classify(events, blocks, old=old, fresh=fresh, injection_ns=injection_ns)
        result["verified_followup_effect"] = assess_effect(case, return_rows, before, after)
    if not expected_barge and injection_ns is not None:
        result["floor_retained"] = barge is None and set(commits) == {old} and result["prior_terminal"] == "turn_complete"
    return result


@contextmanager
def duplex_client(args, target, capture_source, speaker_sink):
    entry = ["-m", "sophon_harness.cli"]
    if args.trace_caller:
        entry = [str(Path(__file__).with_name("trace_ornith_caller_pcm.py")), str(target / "caller.pcmtrace")]
    argv = [
        str(args.client_python), "-u", *entry, "--tools-url", args.tools_url,
        "--token-file", str(args.token_file), "voice", "--suite", str(args.suite),
        "--profile", str(args.profile), "--ornith-url", args.ornith_url, "--source",
        capture_source, "--sink", speaker_sink, "--vad", str(args.vad), "--echo-cancelled-input",
    ]
    if args.catalog is None:
        yield argv
        return

    from ornith_duplex_v3_portal import isolated_client_command
    from tool_horizon_portal import horizon_portal

    workspace = target / "workspace"
    workspace.mkdir(mode=0o700)
    profile = json.loads(args.profile.read_text())
    token = args.token_file.read_text().strip()
    with (target / "provider.jsonl").open("x", buffering=1) as log, horizon_portal(
        workspace, args.catalog, token, lambda row: print(json.dumps(row), file=log)
    ) as (portal, _):
        argv[argv.index("--tools-url") + 1] = portal
        endpoints = [urlsplit(url) for url in (portal, args.ornith_url, profile["speech_worker_url"])]
        if any(endpoint.hostname != "127.0.0.1" or not endpoint.port for endpoint in endpoints):
            raise ValueError("the bounded duplex client requires explicit IPv4 loopback endpoints")
        with isolated_client_command(argv, target, [endpoint.port for endpoint in endpoints]) as invocation:
            yield invocation


def replay(args, case, capture_source, speaker_sink, panel_sha):
    target = args.out / case["id"]
    target.mkdir(mode=0o700)
    source = args.panel.parent
    initial = load_fixture(source, case["initial"])
    followup = load_fixture(source, case["followup"])
    old = fresh = scheduled = injected = None
    initial_started = initial_finished = followup_finished = None
    fault = None
    before = host_observation(case)
    with (duplex_client(args, target, capture_source, speaker_sink) as invocation,
          (target / "client.log").open("x") as log, SpeakerMonitor(speaker_sink, target / "speaker.wav") as monitor):
        client = subprocess.Popen(invocation, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        tracker = ClientEvents(client, log)
        try:
            tracker.wait(lambda: one_event(tracker.rows, "listening"), "production client did not listen", timeout=15)
            ready = one_event(tracker.rows, "voice_validation_ready")
            if ready is None:
                raise RuntimeError("the production client did not expose its validation socket")
            endpoint = Path(ready["socket"])
            if not endpoint.is_socket() or endpoint.parent.stat().st_mode & 0o077 or ready["frame_bytes"] != 640:
                raise RuntimeError("unexpected private validation socket")
            tracker.wait(lambda: monitor.blocks, "virtual sink did not deliver data", timeout=5)
            initial_started = inject(endpoint, initial)
            initial_finished = time.monotonic_ns()
            first = tracker.wait(lambda: one_event(tracker.rows, "first_non_silent_pcm"),
                                 "initial reply did not reach first speaker PCM", timeout=args.timeout)
            old = first["generation"]
            audible = tracker.wait(lambda: monitor.audible(first["monotonic_us"] * 1000, time.monotonic_ns()),
                                   "initial reply did not reach the speaker monitor", timeout=5)
            scheduled = audible[0]["read_ns"] + case.get("delay_ms", args.delay_ms) * 1_000_000
            time.sleep(max(0, (scheduled - time.monotonic_ns()) / 1e9))
            if terminal(tracker.rows, old):
                raise RuntimeError("initial reply ended before planned interruption")
            injected = time.monotonic_ns()
            injected = inject(endpoint, followup)
            followup_finished = time.monotonic_ns()
            if case["kind"] == "interrupt":
                commit = tracker.wait(lambda: next((
                    row for row in tracker.rows if row["event"] == "turn_committed" and row["generation"] > old
                ), None), "follow-up did not commit", timeout=8)
                fresh = commit["generation"]
                tracker.wait(lambda: terminal(tracker.rows, fresh), "follow-up did not terminate",
                             timeout=args.timeout)
            else:
                tracker.wait(lambda: terminal(tracker.rows, old) or one_event(tracker.rows, "barge_in", old),
                             "original turn did not terminate", timeout=args.timeout)
            time.sleep(.35)
        except (OSError, RuntimeError) as error:
            fault = str(error)
        finally:
            stop(client)
            tracker.reader.join(timeout=5)
            client.stdout.close()

    after = host_observation(case)
    result = score(case, tracker.rows, monitor.blocks, old, fresh, injected, before, after)
    result.update(error=fault, requested_delay_ms=case.get("delay_ms", args.delay_ms), scheduled_injection_ns=scheduled,
                  input_sha256={key: case[key]["sha256"] for key in ("initial", "followup")},
                  scope="paced validation PCM and uncalibrated virtual speaker monitor")
    if args.trace_caller:
        result["caller_trace"] = {"artifact": "caller.pcmtrace", "initial_sender_ns": [initial_started, initial_finished],
                                  "followup_sender_ns": [injected, followup_finished]}
    for name, value in (("events", tracker.rows), ("speaker-blocks", monitor.blocks), ("summary", result)):
        (target / f"{name}.json").write_text(json.dumps(value, indent=2) + "\n")
    publish_receipt(target, {"schema": "ornith-matched-duplex.v1", "case": case["id"], "runtime_id": args.runtime_id,
                             "panel_sha256": panel_sha, "error": fault,
                             "raw_artifacts": {path.name: file_sha(path) for path in target.iterdir() if path.is_file()}})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "out", "suite", "profile", "token-file", "vad"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    tool_source = parser.add_mutually_exclusive_group(required=True)
    tool_source.add_argument("--tools-url")
    tool_source.add_argument("--catalog", type=Path)
    parser.add_argument("--ornith-url", required=True)
    parser.add_argument("--client-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--delay-ms", type=int, default=250)
    parser.add_argument("--timeout", type=int, default=75)
    parser.add_argument("--runtime-id", default="ornith-workstation-duplex")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--case", action="append", default=[])
    parser.add_argument("--trace-caller", action="store_true", help="record the detector PCM and measured sender windows")
    args = parser.parse_args()
    args.out = args.out.resolve()
    cases = json.loads(args.panel.read_text())
    keys = {case["id"] for case in cases}
    if not cases or len(keys) != len(cases) or any(re.fullmatch(r"[a-z0-9_-]+", key) is None for key in keys):
        raise ValueError("expected a nonempty panel of distinct workspace labels")
    if not set(args.case) <= keys:
        parser.error("a selected case is outside the frozen duplex panel")
    for case in cases:
        if case["expected_tool"] == "safe_math_eval":
            ARITHMETIC[case["pair"]] = tuple(case["allowed_expressions"])
    panel_sha = file_sha(args.panel)
    identity = {"runtime_id": args.runtime_id, "panel_sha256": panel_sha, "profile_sha256": file_sha(args.profile),
                "vad_sha256": file_sha(args.vad), "ornith_url": args.ornith_url, "tools_url": args.tools_url,
                "catalog_sha256": file_sha(args.catalog) if args.catalog else None,
                "suite": str(args.suite.resolve(strict=True)), "client_python": str(args.client_python),
                "delay_ms": args.delay_ms, "timeout": args.timeout}
    if args.trace_caller:
        identity["trace_caller"] = True
    args.catalog = json.loads(args.catalog.read_text()) if args.catalog else None
    source, sink = (f"ornith_duplex_{os.getpid()}_{kind}" for kind in ("input", "output"))
    modules = []
    with recording_directory(args.out, identity, resume=args.resume):
        try:
            for name, rate in ((source, 16_000), (sink, 24_000)):
                modules.append(command("pactl", "load-module", "module-null-sink", f"sink_name={name}",
                                       f"rate={rate}", "channels=1", "format=s16le"))
            with (args.out / "rows.jsonl").open("a" if args.resume else "x", buffering=1) as output:
                for case in cases:
                    if (not args.case or case["id"] in args.case) and next_attempt(args.out, case["id"], args.runtime_id, panel_sha):
                        result = replay(args, case, f"{source}.monitor", sink, panel_sha)
                        print(json.dumps(result), file=output)
                        print(json.dumps({key: result[key] for key in ("case", "kind", "barge_in_detected", "error")}),
                              flush=True)
        finally:
            for module in reversed(modules):
                command("pactl", "unload-module", module)


if __name__ == "__main__":
    main()
