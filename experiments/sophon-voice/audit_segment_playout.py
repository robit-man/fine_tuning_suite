"""Measure live Talker cancellation through the deployed microphone and Pulse client."""

from argparse import ArgumentParser
import asyncio
from concurrent.futures import Future
from contextlib import contextmanager
import json
import os
from pathlib import Path
from secrets import token_hex
from subprocess import PIPE, Popen, SubprocessError, run
from threading import Thread
from time import monotonic, monotonic_ns, sleep
from types import SimpleNamespace

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from render_native_segment_pause import save_pcm
from run_prism_intent_replay import (
    PCM_OPTIONS, admitted_prism_client, deployed_client_command, events, isolated_replay_sinks, stop,
)
from training_suite.sophon_acoustic_session import AcousticTurnSession
from training_suite.sophon_acoustic_websocket import PATH, AcousticWebSocketSession, serve_acoustic_websocket
from training_suite.sophon_runtime import NativeSpeechFrame
from training_suite.sophon_segment_pacing import SegmentPacing
from training_suite.sophon_speech import SAMPLE_RATE, SophonSpeech


MONITOR_MS = 10
MONITOR_BYTES = SAMPLE_RATE * MONITOR_MS // 1000 * 2
SILENCE_RMS = 32768 / 1000
REPLACEMENT = "I heard you. The floor is yours."
DELAYS = {"uninterrupted": None, "early": .20, "late": 1.10}


@contextmanager
def monitor_audio(sink):
    process = Popen(["parec", "--raw", "--format=s16le", "--channels=1", f"--rate={SAMPLE_RATE}",
                     f"--latency-msec={MONITOR_MS}", f"--process-time-msec={MONITOR_MS}",
                     "--client-name=Phosphor pacing monitor", f"--device={sink}.monitor"], stdout=PIPE)
    chunks, frames = [], []

    def capture():
        offset = 0
        while data := process.stdout.read(MONITOR_BYTES):
            received = monotonic_ns()
            data = data[:len(data) // 2 * 2]
            if not data:
                break
            chunks.append(data)
            values = np.frombuffer(data, dtype="<i2").astype(np.float64)
            frames.append({"sample": offset, "samples": len(values), "received_ns": received,
                           "rms": float(np.sqrt(np.mean(values**2)))})
            offset += len(values)

    reader = Thread(target=capture, name="playout-monitor")
    reader.start()
    try:
        yield chunks, frames
    finally:
        stop(process)
        reader.join()
        process.stdout.close()


def wait_for(client, find, seconds, description):
    deadline = monotonic() + seconds
    while client.poll() is None and monotonic() < deadline:
        if found := find():
            return found
        sleep(.015)
    raise RuntimeError(f"Did not observe {description} before the deadline")


def feed(pcm, sink):
    run(["pacat", "--playback", *PCM_OPTIONS, "--rate=16000", f"--device={sink}"],
        input=pcm + bytes(6400), check=True, timeout=20)


def drive(args, directory, first, second, delay, input_sink, output_sink):
    event_path = directory / "events.jsonl"
    command = deployed_client_command(args, event_path, input_sink, output_sink)
    if getattr(args, "trace_final_text", False):
        command.append("--trace-final-text")
    error = None
    injected = None
    with monitor_audio(output_sink) as (chunks, monitor):
        try:
            with admitted_prism_client(command, directory=directory, source=f"{input_sink}.monitor",
                                       cwd=args.deployed_suite,
                                       env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(args.deployed_suite)}) as client:
                feed(first, input_sink)

                def first_output():
                    if any(row["rms"] >= SILENCE_RMS for row in monitor):
                        return True
                    failed = next((row["generation"] for row in events(event_path) if row["type"] == "response.done"
                                   and row.get("status") == "error"), None)
                    if failed is not None:
                        raise RuntimeError(f"Native response failed before playback for generation {failed}")
                    return False

                wait_for(client, first_output, getattr(args, "first_output_timeout", 15), "first output at the monitor")
                if delay is not None:
                    sleep(delay)
                    injected = monotonic_ns()
                    feed(second, input_sink)

                def acknowledged():
                    rows = events(event_path)
                    first_generation = next((row["generation"] for row in rows if row["type"] == "client.playback_opened"), None)
                    if first_generation is None:
                        return False
                    if delay is None:
                        generations = {first_generation}
                    else:
                        generations = {row["generation"] for row in rows if row["type"] == "input.committed"
                                       and row["generation"] > first_generation and row["monotonic_ns"] > injected}
                    failed = {row["generation"] for row in rows if row["type"] == "response.done"
                              and row.get("status") == "error"}
                    if failed & generations:
                        raise RuntimeError(f"Native response failed for generation {min(failed & generations)}")
                    drained = {row["generation"] for row in rows if row["type"] == "client.playback_drained"}
                    return any(row["type"] == "playback.acknowledged" and row["generation"] in drained & generations
                               for row in rows)

                wait_for(client, acknowledged, getattr(args, "playback_timeout", 18),
                         "playback acknowledgement for the expected turn")
                sleep(.15)
        except (OSError, RuntimeError, SubprocessError) as exc:
            error = str(exc)
    pcm = b"".join(chunks)
    save_pcm(directory / "monitor.wav", pcm)
    write_json(directory / "monitor-clock.json", monitor)
    rows = events(event_path) if event_path.exists() else []
    return rows, list(monitor), injected, error


async def measure(args, directory, voice, row, first, second, delay, input_sink, output_sink):
    generated = []
    count = 0

    def responses(_messages, *, media, cancelled, await_commit):
        nonlocal count
        if not await_commit():
            return
        count += 1
        number = count
        if number == 1:
            continuation = Future()
            stream = voice.continuing_frames(row["prefix"].strip(), continuation, "en", cancelled=cancelled)
        else:
            continuation = None
            stream = voice.frames(REPLACEMENT, "en", cancelled=cancelled)
        packets = []
        started = monotonic_ns()
        try:
            for pcm in stream:
                if pcm:
                    if continuation is not None and not continuation.done():
                        continuation.set_result(row["prefix"] + row["suffix"])
                    packets.append(pcm)
                    yield NativeSpeechFrame(pcm)
        finally:
            stream.close()
            file = directory / f"talker-{number}.wav"
            save_pcm(file, b"".join(packets))
            generated.append({"number": number, "started_ns": started, "closed_ns": monotonic_ns(),
                              "cancelled": cancelled.is_set(), "samples": sum(map(len, packets)) // 2,
                              "sha256": digest(file), "file": file.name})

    @contextmanager
    def factory():
        with AcousticTurnSession(responses, lambda pcm, _: len(pcm), trace_turn_timing=True) as session:
            yield AcousticWebSocketSession(session, [{"role": "system", "content": "Controlled playout measurement."},
                                                     {"role": "user", "content": ""}])

    token = token_hex(32)
    token_path = directory / "session.token"
    fd = os.open(token_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as file:
        file.write(token)
    try:
        async with serve_acoustic_websocket(factory, port=0, max_sessions=1, token=token) as server:
            config = SimpleNamespace(url=f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}{PATH}",
                                     token=token_path, deployed_suite=args.deployed_suite,
                                     client_python=args.client_python, vad=args.vad)
            observed = await asyncio.to_thread(drive, config, directory, first, second, delay, input_sink, output_sink)
    finally:
        token_path.unlink()
    return (*observed, generated)


def metric(rows, monitor, injected_ns, generated):
    def event(kind, generation=None, after=0):
        return next((row["monotonic_ns"] for row in rows if row["type"] == kind
                     and row["monotonic_ns"] >= after and (generation is None or row.get("generation") == generation)), None)

    players = [row for row in rows if row["type"] == "client.playback_opened"]
    first_generation = players[0]["generation"] if players else None
    replacement = next((row for row in players[1:] if row["monotonic_ns"] > injected_ns), None) if injected_ns else None
    replacement_generation = replacement["generation"] if replacement else None
    opened = players[0]["monotonic_ns"] if players else None
    first = next((row["received_ns"] for row in monitor if row["rms"] >= SILENCE_RMS), None)
    next_opened = replacement["monotonic_ns"] if replacement else None
    speech = event("client.speech_detected", after=injected_ns) if injected_ns is not None else None
    aborted = event("client.playback_aborted", first_generation) if first_generation is not None else None
    old = [row["received_ns"] for row in monitor if row["rms"] >= SILENCE_RMS
           and (next_opened is None or row["received_ns"] < next_opened)]
    old_last = max(old) if old else None
    return {"first_monitor_ns": first, "playback_opened_ns": opened, "first_generation": first_generation,
            "replacement_generation": replacement_generation,
            "first_pcm_to_monitor_ms": ((first - origin) / 1e6
                                        if first and first_generation is not None
                                        and (origin := event("client.first_pcm_received", first_generation)) else None),
            "barge_vad_ns": speech, "first_player_aborted_ns": aborted, "old_last_monitor_ns": old_last,
            "vad_to_abort_ms": (aborted - speech) / 1e6 if speech and aborted else None,
            "old_monitor_after_vad_ms": max(0, (old_last - speech) / 1e6) if speech and old_last else None,
            "first_playback_ack": first_generation is not None and event("playback.acknowledged", first_generation) is not None,
            "replacement_playback_ack": replacement_generation is not None
                                        and event("playback.acknowledged", replacement_generation) is not None,
            "generation_cancelled": any(item["number"] == 1 and item["cancelled"] for item in generated)}


def capture(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    row = plan["traces"][0]
    received = []
    for file, pin in ((args.first, args.first_sha256), (args.second, args.second_sha256)):
        if digest(file) != pin:
            raise ValueError(f"Input recording differs from its SHA-256: {file}")
        received.append(file.read_bytes())
    args.out.mkdir(mode=0o700)
    report = []
    with isolated_replay_sinks() as (input_sink, output_sink), (args.out / "result.jsonl").open("x") as log:
        for condition, delay in DELAYS.items():
            for arm in ("stock", "unit"):
                pacing = SegmentPacing(row["style"], 1.) if arm == "unit" else None
                voice = SophonSpeech(args.talker_url, timeout_s=20, segment_pacing=pacing)
                directory = args.out / f"{condition}-{arm}"
                directory.mkdir(mode=0o700)
                rows, monitor, injected, error, generated = asyncio.run(
                    measure(args, directory, voice, row, *received, delay, input_sink, output_sink))
                item = {"arm": arm, "condition": condition, "error": error, "injected_ns": injected,
                        "scope": "deployed client and live Talker with recorded input and an isolated Pulse monitor",
                        "monitor_chunk_ms": MONITOR_MS, "monitor_active_rms": SILENCE_RMS, "generated": generated,
                        **metric(rows, monitor, injected, generated)}
                report.append(item)
                print(json.dumps(item), file=log, flush=True)
                print(f"progress {len(report)}/{len(DELAYS)*2} {condition} {arm}", flush=True)
    write_json(args.out / "summary.json", {"panel_sha256": args.plan_sha256, "first_sha256": args.first_sha256,
                                          "second_sha256": args.second_sha256, "cases": report})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("plan", "first", "second", "deployed-suite", "client-python", "vad", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("plan", "first", "second"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--talker-url", required=True)
    capture(parser.parse_args())
