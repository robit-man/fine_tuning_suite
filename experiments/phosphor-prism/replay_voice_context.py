"""Replay follow-ups through the production Ornith or Prism microphone client."""

import argparse
from contextlib import ExitStack
from datetime import datetime
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time
import wave

from replay_egg_duplex_barge import SpeakerMonitor, one_event
from replay_egg_production_voice import inject
from replay_ornith_workstation_duplex import ClientEvents
from run_prism_intent_replay import PCM_OPTIONS, admitted_prism_client, events, isolated_replay_sinks, stop


ORNITH_EVENTS = {
    "turn_committed": "input.committed", "first_non_silent_pcm": "client.playback_opened",
    "turn_complete": "playback.acknowledged", "turn_failed": "response.failed",
    "barge_in": "response.cancel", "tool_result": "tool.result",
}


def fixture_inventory(panel, manifest, screen):
    rendered = json.loads(manifest.read_text())
    verification = json.loads(screen.read_text())
    if (rendered["source_sha256"] != sha256(panel.read_bytes()).hexdigest()
            or verification["renders_sha256"] != sha256(manifest.read_bytes()).hexdigest()):
        raise ValueError("the requests or rendered fixture inventory drifted")
    audio = {}
    for name, row in rendered["recordings"].items():
        path = manifest.parent / row["waveform"]
        digest = sha256(path.read_bytes()).hexdigest()
        lexical = verification["outcomes"][name]
        if digest != row["waveform_sha256"] or digest != lexical["waveform_sha256"]:
            raise ValueError(f"rendered waveform changed for {name}")
        if lexical["number_normalized_word_error_rate"] != 0:
            continue
        with wave.open(str(path), "rb") as stream:
            if stream.getparams()[:3] != (1, 2, 16_000):
                raise ValueError(f"fixture is not mono 16 kHz PCM16: {name}")
            audio[name] = stream.readframes(stream.getnframes())
    return audio


def normalized_ornith(rows):
    normalized = []
    for entry in rows:
        name = entry["event"]
        event = {**entry, "monotonic_ns": entry["monotonic_us"] * 1_000}
        if name == "voice_native_decision" and entry.get("committed") is True:
            for call in entry.get("calls", ()):
                normalized.append({**event, "type": "response.tool.call", "name": call["name"],
                                   "id": call["id_sha256"]})
        elif name in ORNITH_EVENTS:
            normalized.append({**event, "type": ORNITH_EVENTS[name], "id": entry.get("id_sha256"),
                               "data": entry.get("validation_effect")})
    return normalized


def wait_for(client, predicate, label, timeout):
    end = time.monotonic() + timeout
    while client.poll() is None and time.monotonic() < end:
        if result := predicate():
            return result
        time.sleep(.025)
    raise TimeoutError(f"{label} did not occur before deadline or client exit")


def clock_receipts(rows, generation):
    calls = [entry for entry in rows if entry["type"] == "response.tool.call"
             and entry["generation"] == generation]
    results = []
    epoch_offset_ns = time.time_ns() - time.monotonic_ns()
    for call in calls:
        if call["name"] != "get_current_time" or call.get("tool_choice", "auto") != "auto":
            continue
        for entry in rows:
            if (entry["type"] == "tool.result" and entry["generation"] == generation
                    and entry.get("id") == call["id"] and entry.get("name") == call["name"]
                    and entry["monotonic_ns"] >= call["monotonic_ns"] and entry["status"] == "ok"):
                stamp = datetime.fromisoformat(entry["data"]["time"])
                observed = (epoch_offset_ns + entry["monotonic_ns"]) / 1e9
                if stamp.tzinfo is not None and abs(stamp.timestamp() - observed) <= 5:
                    results.append((stamp, call["id"]))
    return calls, results


def summarize(rows, ids, monitor, injected, error, expected):
    seed, old, fresh = (ids.get(name) for name in ("seed", "interrupted", "followup"))

    def event(kind, generation):
        return next((row for row in rows if generation is not None and row["type"] == kind
                     and row.get("generation") == generation), None)

    acknowledged = event("playback.acknowledged", fresh)
    opened = event("client.playback_opened", fresh)
    cut = event("response.cancel", old)
    seed_calls, seed_results = clock_receipts(rows, seed)
    new_calls, new_results = clock_receipts(rows, fresh)
    verified_seed = len(seed_calls) == len(seed_results) == 1 and bool(event("playback.acknowledged", seed))
    clock_age = ((new_results[0][0] - seed_results[0][0]).total_seconds()
                 if len(new_results) == 1 and len(seed_results) == 1 else None)
    proposals = [row for row in rows if row["type"] == "response.tool.call"]
    commits = [row["generation"] for row in rows if row["type"] == "input.committed"]
    result = {"generation_ids": ids, "commits": commits, "error": error, "seed_clock_verified": verified_seed,
              "seed_clock": seed_results[0][0].isoformat() if seed_results else None,
              "followup_clock": new_results[0][0].isoformat() if new_results else None,
              "followup_calls": [row["name"] for row in new_calls], "expected": expected,
              "playback_completed": bool(acknowledged and opened),
              "clock_advanced_s": clock_age, "prior_cancelled": bool(cut),
              "late_prior_tool_proposals": [row["name"] for row in proposals if cut and row["generation"] == old
                                             and row["monotonic_ns"] > cut["monotonic_ns"]]}
    if expected == "fresh_clock":
        result["expected_tool_effect"] = bool(verified_seed and len(new_calls) == len(new_results) == 1
                                              and new_results[0][1] != seed_results[0][1] and clock_age > 0)
    elif expected == "prior_clock":
        result["expected_tool_effect"] = verified_seed and fresh is not None and not new_calls
    if cut and opened and injected is not None:
        audible = monitor.audible(injected, opened["monotonic_ns"])
        result["last_old_monitor_block_after_injection_ms"] = (
            (audible[-1]["read_ns"] - injected) / 1e6 if audible else None)
    if acknowledged and opened:
        save_followup(monitor, opened["monotonic_ns"], acknowledged["monotonic_ns"])
    return result


def save_followup(monitor, start, end):
    # Capture reads and player events are on the same host, with uncalibrated device buffering.
    position = 0
    bounds = []
    for block in monitor.blocks:
        length = block["pcm_bytes"] // 2
        if start - 40_000_000 <= block["read_ns"] <= end + 80_000_000:
            bounds.append((position, position + length))
        position += length
    if not bounds:
        return
    with wave.open(str(monitor.wav), "rb") as source:
        source.setpos(bounds[0][0])
        pcm = source.readframes(bounds[-1][1] - bounds[0][0])
        params = source.getparams()
    with wave.open(str(monitor.wav.with_name("followup.wav")), "wb") as output:
        output.setparams(params)
        output.writeframes(pcm)


def run_case(args, case, audio, directory, input_sink, output_sink):
    directory.mkdir(mode=0o700)
    path = directory / "events.jsonl"
    command = [str(args.client_python), "-u", "-m"]
    if args.mode == "prism":
        command += ["training_suite", "sophon-live-mic", "--url", args.endpoint,
                    "--commit-silence-ms", "1024", "--playback-prebuffer-ms", "900", "--trace-tools",
                    "--vad-model", str(args.vad), "--events", str(path), "--token-file", str(args.token)]
    else:
        command += ["sophon_harness.cli", "--tools-url", args.tools_url, "--token-file", str(args.token),
                    "voice", "--suite", str(args.suite), "--profile", str(args.profile), "--ornith-url", args.endpoint,
                    "--vad", str(args.vad), "--echo-cancelled-input"]
    source = f"{input_sink}.monitor"
    command += ["--source", source, "--sink", output_sink]
    ids, injected, fault = {}, None, None
    tracker = None
    with SpeakerMonitor(output_sink, directory / "speaker.wav") as monitor, ExitStack() as client_stack:
        client = None
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}

        def trace():
            if tracker is not None:
                return normalized_ornith(tracker.rows)
            return events(path) if path.exists() else []

        def milestone(kind, after_generation):
            return wait_for(client, lambda: next((row for row in trace() if row["type"] == kind
                                                  and row.get("generation", 0) > after_generation), None),
                            kind, args.timeout)

        try:
            if args.mode == "ornith":
                log = client_stack.enter_context((directory / "client.log").open("x"))
                client = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                          text=True, cwd=args.suite, env=env)
                tracker = ClientEvents(client, log)
                tracker.wait(lambda: one_event(tracker.rows, "listening"), "client did not listen", timeout=15)
                ready = one_event(tracker.rows, "voice_validation_ready")
                if ready is None:
                    raise RuntimeError("the production client did not expose its validation socket")
                endpoint = Path(ready["socket"])
                if not endpoint.is_socket() or endpoint.parent.stat().st_mode & 0o077 or ready["frame_bytes"] != 640:
                    raise ValueError("unexpected private PCM validation socket")

                def send(clip):
                    inject(endpoint, audio[clip])
            else:
                client = client_stack.enter_context(admitted_prism_client(command, directory=directory,
                                                                          source=source, cwd=args.suite, env=env))

                def send(clip):
                    subprocess.run(["pacat", "--playback", *PCM_OPTIONS, "--rate=16000", f"--device={input_sink}"],
                                   input=audio[clip] + bytes(16_000), check=True, timeout=30)

            send(case["seed"])
            ids["seed"] = milestone("playback.acknowledged", 0)["generation"]
            prev = ids["seed"]
            if interrupted := case.get("interrupted"):
                send(interrupted)
                opened = milestone("client.playback_opened", prev)
                ids["interrupted"] = prev = opened["generation"]
                wait_for(client, lambda: monitor.audible(opened["monotonic_ns"], time.monotonic_ns()),
                         "audible opening", 5)
                time.sleep(.25)
                if any(row["type"] == "playback.acknowledged" and row["generation"] == prev for row in trace()):
                    raise RuntimeError("original reply drained before interruption injection")
                injected = time.monotonic_ns()
            send(case["followup"])
            ids["followup"] = milestone("input.committed", prev)["generation"]
            milestone("playback.acknowledged", prev)
            time.sleep(.2)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            fault = str(error)
        finally:
            if tracker is not None:
                stop(client)
                tracker.reader.join(timeout=5)
                client.stdout.close()
    rows = trace()
    if tracker is not None:
        (directory / "ornith-events.json").write_text(json.dumps(tracker.rows, indent=2) + "\n")
    (directory / "speaker-blocks.json").write_text(json.dumps(monitor.blocks) + "\n")
    return {"case": case["id"], **summarize(rows, ids, monitor, injected, fault, case["expected"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prism", "ornith"), required=True)
    for name in ("panel", "manifest", "screen", "output", "client-python", "suite", "token", "vad"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--tools-url")
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--select", choices=("freshness", "interruption"), required=True)
    parser.add_argument("--timeout", type=int, default=85)
    args = parser.parse_args()
    if args.mode == "ornith" and (args.tools_url is None or args.profile is None):
        parser.error("Ornith needs its scoped portal and deployed voice profile")
    cases = [case for case in json.loads(args.panel.read_text())["cases"]
             if ("interrupted" in case) == (args.select == "interruption")]
    audio = fixture_inventory(args.panel, args.manifest, args.screen)
    args.output.mkdir(mode=0o700)
    with isolated_replay_sinks() as devices, (args.output / "replay.jsonl").open("x", buffering=1) as output:
        for case in cases:
            missing = [case[key] for key in ("seed", "interrupted", "followup") if key in case and case[key] not in audio]
            result = ({"case": case["id"], "excluded_failed_input_screen": missing} if missing else
                      run_case(args, case, audio, args.output / case["id"], *devices))
            row = json.dumps(result, allow_nan=False)
            print(row, file=output)
            print(row, flush=True)


if __name__ == "__main__":
    main()
