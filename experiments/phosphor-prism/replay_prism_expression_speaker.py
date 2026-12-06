"""Play live Prism replies to spoken scenarios on a selected workstation speaker."""

import argparse
import asyncio
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sys
from time import monotonic
import wave

from probe_prism_virtual_duplex import latest, read_events, stop
from training_suite.sophon_speech import SophonSpeech, render_sophon_pcm16


SCENARIOS = (
    ("startle", "A floorboard creaked in the empty hallway. Give me one short startled reply."),
    ("suspense", "You can hear a noise getting closer. In one short line, sound quietly afraid."),
    ("steady-under-pressure", "I am nervous about going on stage. Help me steady my breathing in one line."),
    ("boundary", "Someone read your private letter. Tell them to stop in one short, angry sentence."),
    ("anger-then-repair", "I blamed you for the missing keys, but I found them in my pocket. How would you respond?"),
    ("sadness", "I walked by the closed bakery my dad used to take me to. Say something gentle."),
    ("mixed-feelings", "My best friend got her dream job. I'm happy for her and sad that she is moving away."),
    ("delight", "Guess what? Our lost dog is back home. Celebrate with me in one line."),
    ("neutral-correction", "The meeting is Tuesday. Wait, I meant Thursday. What day is the meeting?"),
)


def load_scenarios(path):
    if path is None:
        return SCENARIOS, None
    source = path.read_bytes()
    rows = json.loads(source)
    if not isinstance(rows, list) or not rows:
        raise ValueError("the scenario manifest must contain a nonempty list")
    scenarios = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"id", "prompt"}:
            raise ValueError("each scenario requires an id and a prompt")
        name, prompt = row["id"], row["prompt"]
        if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,63}", name) or name in scenarios:
            raise ValueError(f"invalid or repeated scenario id: {name!r}")
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 300:
            raise ValueError(f"scenario {name} requires a spoken prompt of at most 300 characters")
        scenarios[name] = prompt
    return tuple(scenarios.items()), sha256(source).hexdigest()


async def wait_event(client, path, kind, seconds):
    deadline = monotonic() + seconds
    while monotonic() < deadline:
        if client.returncode is not None:
            raise RuntimeError(f"live client exited with {client.returncode}")
        row = latest(read_events(path), kind)
        if row is not None:
            return row
        await asyncio.sleep(.05)
    raise TimeoutError(f"did not observe {kind}")


def waveform(worker, prompt, destination, previous):
    if previous is None:
        pcm = render_sophon_pcm16(worker, prompt, "en", sample_rate=16_000)
        with wave.open(str(destination), "wb") as output:
            output.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
            output.writeframes(pcm)
    else:
        destination.write_bytes(previous.read_bytes())
        with wave.open(str(destination), "rb") as source:
            if (source.getframerate(), source.getnchannels(), source.getsampwidth()) != (16_000, 1, 2):
                raise ValueError("replay expects 16 kHz mono PCM16")
            pcm = source.readframes(source.getnframes())
    return pcm


async def play(args, prompt, case, pcm):
    events_path = case / "events.jsonl"
    result = {"id": case.name, "prompt": prompt, "input_sha256": sha256((case / "input.wav").read_bytes()).hexdigest()}
    with (case / "text.log").open("wb") as replies, (case / "error.log").open("wb") as errors:
        client = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "training_suite", "sophon-live-mic", "--url", args.url,
            "--source", f"{args.source}.monitor", "--sink", args.sink, "--vad-model", str(args.vad),
            "--events", str(events_path), *(["--trace-tools"] if args.trace_tools else []),
            stdout=replies, stderr=errors,
        )
        try:
            await wait_event(client, events_path, "client.audio_route", 12)
            await asyncio.sleep(.4)
            print(f"Playing live reply for {case.name}. Input: {prompt}", flush=True)
            inject = await asyncio.create_subprocess_exec(
                "pacat", "--playback", "--raw", "--rate=16000", "--format=s16le", "--channels=1",
                "--latency-msec=40", f"--device={args.source}", stdin=asyncio.subprocess.PIPE,
            )
            try:
                await asyncio.wait_for(inject.communicate(pcm + bytes(16_000)), timeout=20)
                if inject.returncode:
                    raise RuntimeError(f"virtual capture injection exited with {inject.returncode}")
            finally:
                await stop(inject)
            await wait_event(client, events_path, "playback.acknowledged", args.playback_timeout)
        except (TimeoutError, RuntimeError) as error:
            result["error"] = str(error)
        finally:
            await stop(client)
    trace = read_events(events_path)
    acknowledged = latest(trace, "playback.acknowledged")
    generation = acknowledged["generation"] if acknowledged else None
    response = latest(trace, "response.done", generation)
    speech_error = latest(trace, "response.speech_error", generation)
    commit = latest(trace, "input.committed", generation)
    first = latest(trace, "client.first_pcm_received", generation)
    result.update(reply=(case / "text.log").read_text().strip(),
                  status=response["status"] if response else None,
                  speech_error=speech_error is not None,
                  speech_detections=sum(row["type"] == "client.speech_detected" for row in trace),
                  committed_generations=[row["generation"] for row in trace if row["type"] == "input.committed"],
                  played=bool(acknowledged and first and latest(trace, "client.playback_drained", generation)))
    if commit and first:
        result["committed_to_first_pcm_ms"] = (first["monotonic_ns"] - commit["monotonic_ns"]) / 1e6
    return result


async def run(args):
    scenarios, scenario_digest = load_scenarios(args.scenarios)
    if unknown := set(args.case or ()) - {name for name, _ in scenarios}:
        raise ValueError(f"unknown scenarios: {', '.join(sorted(unknown))}")
    profile = json.loads(args.profile.read_text())
    worker = SophonSpeech(args.request_worker or profile["speech_worker_url"],
                          voice=None if args.request_worker else profile.get("voice"))
    args.out.mkdir(mode=0o700)
    report = {"scope": "synthetic spoken input through private virtual capture, live native Prism server, physical speaker route",
              "speech_expression": profile["speech_expression"], "sink": args.sink,
              "scenario_manifest_sha256": scenario_digest, "playback_timeout_s": args.playback_timeout, "cases": []}
    if args.request_worker:
        report["request_voice_sha256"] = args.request_voice_sha256
    try:
        for name, prompt in scenarios:
            if args.case and name not in args.case:
                continue
            case = args.out / name
            case.mkdir(mode=0o700)
            previous = args.replay / name / "input.wav" if args.replay else None
            pcm = waveform(worker, prompt, case / "input.wav", previous)
            row = await play(args, prompt, case, pcm)
            report["cases"].append(row)
            print(json.dumps(row), flush=True)
            await asyncio.sleep(.45)
    finally:
        (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--source", required=True, help="Private sink whose monitor is the virtual microphone")
    parser.add_argument("--sink", required=True, help="Physical speaker PipeWire node name")
    parser.add_argument("--profile", required=True, type=Path)
    parser.add_argument("--vad", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--replay", type=Path, help="Reuse the exact input WAVs from a prior pass")
    parser.add_argument("--request-worker", help="Use a separate original Talker to render the caller")
    parser.add_argument("--request-voice-sha256", help="Conditioning digest verified by the caller worker launcher")
    parser.add_argument("--playback-timeout", type=float, default=30,
                        help="Seconds to wait for playback acknowledgement after injecting the prompt")
    parser.add_argument("--trace-tools", action="store_true", help="Record tool arguments and results in private event logs")
    parser.add_argument("--scenarios", type=Path, help="JSON list of scenario ids and spoken prompts")
    parser.add_argument("--case", action="append", help="Run only the named scenario. Repeat to select several.")
    args = parser.parse_args()
    if args.request_worker and args.replay:
        parser.error("--request-worker only applies when rendering new inputs")
    if bool(args.request_worker) != bool(args.request_voice_sha256):
        parser.error("--request-worker and --request-voice-sha256 must be paired")
    if args.request_voice_sha256 and not re.fullmatch(r"[a-f0-9]{64}", args.request_voice_sha256):
        parser.error("--request-voice-sha256 must be a SHA256 digest")
    if not math.isfinite(args.playback_timeout) or args.playback_timeout <= 0:
        parser.error("--playback-timeout must be a positive finite duration")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
