"""Measure deployed Prism playback cancellation through private PipeWire devices."""

import argparse
from array import array
import asyncio
from contextlib import suppress
import json
from pathlib import Path
import sys
from time import monotonic, monotonic_ns
import wave


def latest(events, kind, generation=None):
    return next((row for row in reversed(events) if row["type"] == kind
                 and (generation is None or row.get("generation") == generation)), None)


def read_events(path):
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            with suppress(json.JSONDecodeError):
                rows.append(json.loads(line))
    return rows


async def stop(pipe):
    if pipe.returncode is None:
        with suppress(ProcessLookupError):
            pipe.terminate()
        try:
            await asyncio.wait_for(pipe.wait(), timeout=5)
        except TimeoutError:
            pipe.kill()
            await pipe.wait()


async def run(args):
    fixture_audio = []
    for name in ("boston", "baltimore"):
        with wave.open(str(args.fixtures / f"{name}.wav")) as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
                raise ValueError("fixture must be mono PCM16")
            fixture_audio.append((wav.getframerate(), wav.readframes(wav.getnframes())))

    monitor = await asyncio.create_subprocess_exec(
        "parec", "--raw", "--rate=24000", "--format=s16le", "--channels=1",
        "--latency-msec=20", f"--device={args.sink}.monitor",
        stdout=asyncio.subprocess.PIPE,
    )
    events = args.output / "events.jsonl"
    levels = []

    async def observe():
        with (args.output / "virtual-sink-levels.jsonl").open("x") as output:
            while True:
                frame = await monitor.stdout.readexactly(960)
                peak = max(map(abs, array("h", frame)))
                row = {"read_monotonic_ns": monotonic_ns(), "peak_pcm16": peak}
                levels.append(row)
                output.write(json.dumps(row) + "\n")

    recording = asyncio.create_task(observe())
    with (args.output / "client.log").open("wb") as client_log:
        client = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "training_suite", "sophon-live-mic",
            "--url", args.url, "--source", f"{args.source}.monitor", "--sink", args.sink,
            "--vad-model", str(args.vad), "--events", str(events),
            stdout=client_log, stderr=asyncio.subprocess.STDOUT,
        )

        async def wait_for(check, description, timeout=24):
            deadline = monotonic() + timeout
            while monotonic() < deadline:
                if client.returncode is not None:
                    raise RuntimeError(f"microphone client exited with {client.returncode}")
                if recording.done():
                    recording.result()
                value = check()
                if value:
                    return value
                await asyncio.sleep(.02)
            raise TimeoutError(f"virtual device did not observe {description}")

        async def wait_event(kind, generation=None, timeout=24):
            return await wait_for(lambda: latest(read_events(events), kind, generation), (kind, generation), timeout)

        async def inject(fixture):
            rate, pcm = fixture
            pipe = await asyncio.create_subprocess_exec(
                "pacat", "--playback", "--raw", f"--rate={rate}", "--channels=1", "--format=s16le",
                "--latency-msec=30", f"--device={args.source}", stdin=asyncio.subprocess.PIPE,
            )
            await pipe.communicate(pcm + bytes(rate * 2 // 3))
            if pipe.returncode:
                raise RuntimeError("virtual microphone injection failed")

        def actual_audible(since):
            return [row for row in levels if row["read_monotonic_ns"] >= since and row["peak_pcm16"] >= 200]

        pending = None
        try:
            await wait_event("client.audio_route")
            await asyncio.sleep(.5)
            await inject(fixture_audio[0])
            opened = await wait_event("client.playback_opened", 1)
            first_sound = (await wait_for(lambda: actual_audible(opened["monotonic_ns"]),
                                         "above-threshold first speaker frames"))[0]
            pending = asyncio.create_task(inject(fixture_audio[1]))
            cancelled = await wait_event("response.cancel", 1)
            aborted = await wait_event("client.playback_aborted", 1)
            await pending
            await wait_event("client.playback_drained", 2)
            await wait_event("playback.acknowledged", 2)
            await asyncio.sleep(.2)
        finally:
            if pending is not None:
                await asyncio.gather(pending, return_exceptions=True)
            await stop(client)
            recording.cancel()
            await asyncio.gather(recording, return_exceptions=True)
            await stop(monitor)
    if client.returncode:
        raise RuntimeError(f"microphone client exited with {client.returncode}")
    observed = read_events(events)
    detection = [event for event in observed if event["type"] == "client.speech_detected"]
    if len(detection) != 2:
        raise RuntimeError(f"expected two distinct speech detections, saw {len(detection)}")
    intervening = detection[1]["monotonic_ns"]
    new_open = latest(observed, "client.playback_opened", 2)["monotonic_ns"]
    old_blocks = [row for row in actual_audible(opened["monotonic_ns"]) if row["read_monotonic_ns"] < new_open]
    new_blocks = actual_audible(new_open)
    if not old_blocks or not new_blocks:
        raise RuntimeError("speaker monitor missed one or both generations")
    response_status = {row["generation"]: row["status"] for row in observed if row["type"] == "response.done"}
    if response_status != {1: "cancelled", 2: "ok"}:
        raise RuntimeError(f"unexpected generation outcomes: {response_status}")
    playback_before_cancel_ms = (intervening - first_sound["read_monotonic_ns"]) / 1e6
    summary = {
        "scope": "recorded 16 kHz requests via virtual PipeWire capture, deployed Native WebSocket and CLI, "
                 "fully resident Qwen4, native Omni audio, original Sophon speech, virtual speaker",
        "monitor_definition": "read completion of a 20 ms virtual sink PCM block with peak magnitude >=200",
        "first_turn_playout_before_barge_in_ms": playback_before_cancel_ms,
        "first_old_monitor_block_after_open_ms": (first_sound["read_monotonic_ns"] - opened["monotonic_ns"]) / 1e6,
        "barge_in_to_last_old_monitor_block_ms": (old_blocks[-1]["read_monotonic_ns"] - intervening) / 1e6,
        "barge_in_to_cancel_notice_ms": (cancelled["monotonic_ns"] - intervening) / 1e6,
        "barge_in_to_playback_abort_ms": (aborted["monotonic_ns"] - intervening) / 1e6,
        "committed_to_first_pcm_ms": {
            str(gen): (latest(observed, "client.first_pcm_received", gen)["monotonic_ns"]
                       - latest(observed, "input.committed", gen)["monotonic_ns"]) / 1e6
            for gen in (1, 2)
        },
        "response_status": response_status,
        "accepted_tool_results_by_generation": {
            str(gen): sum(row["type"] == "tool.result" and row.get("generation") == gen and row.get("status") == "ok"
                          for row in observed) for gen in (1, 2)
        },
        "completed_second_playout_frames_above_threshold": len(new_blocks),
    }
    if playback_before_cancel_ms <= 0:
        raise RuntimeError("barge-in beat the first playback sample")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--source", required=True, help="Private virtual sink whose monitor is the simulated mic")
    parser.add_argument("--sink", required=True, help="Separate private virtual sink for all generated playback")
    parser.add_argument("--vad", required=True, type=Path)
    parser.add_argument("--fixtures", required=True, type=Path, help="Frozen native spoken-tool waveform directory")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.source == args.sink:
        parser.error("capture and playback require distinct devices")
    args.output.mkdir(mode=0o700)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
