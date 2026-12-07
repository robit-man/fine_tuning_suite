"""Replay captured Talker packets through the deployed microphone and speaker client."""

import argparse
import asyncio
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from secrets import token_hex
from time import monotonic
import wave

import numpy as np
from scipy.signal import correlate

from run_prism_intent_replay import capture_deployed_input, isolated_replay_sinks
from training_suite.sophon_acoustic_session import AcousticTurnSession
from training_suite.sophon_acoustic_websocket import PATH, AcousticWebSocketSession, serve_acoustic_websocket
from training_suite.sophon_runtime import NativeSpeechFrame
from training_suite.sophon_speech import SAMPLE_RATE


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_wave(path):
    with wave.open(str(path), "rb") as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, SAMPLE_RATE):
            raise ValueError(f"{path} is not mono PCM16 at the native sample rate")
        return stream.readframes(stream.getnframes())


def compare_playout(source, monitor):
    # Search at sample alignment. Some monitor routes add leading or trailing silence.
    expected = np.frombuffer(source, dtype="<i2")
    observed = np.frombuffer(monitor, dtype="<i2")
    if len(observed) < len(expected) or not np.any(observed) or not np.any(expected):
        return {"exact": False, "monitor_offset_samples": None, "sample_error_rms": None}
    exact = monitor.find(source)
    while exact >= 0 and exact % 2:
        exact = monitor.find(source, exact + 1)
    expected = expected.astype(np.float64)
    observed = observed.astype(np.float64)
    offset = exact // 2 if exact >= 0 else int(correlate(observed, expected, mode="valid", method="fft").argmax())
    aligned = observed[offset:offset + len(expected)]
    error = aligned - expected
    # A clip-level average can hide a dropped word or an inserted gap. Inspect
    # 100 ms windows on one shared sample clock, without relaxing local alignment.
    window_size = SAMPLE_RATE // 10
    minimum_rms = 32768 / 1000  # -60 dBFS
    worst = None
    active_windows = 0
    for start in range(0, len(expected), window_size):
        reference = expected[start:start + window_size]
        power = np.dot(reference, reference)
        if power < len(reference) * minimum_rms ** 2:
            continue
        active_windows += 1
        residual = error[start:start + window_size]
        relative_rms = float(np.sqrt(np.dot(residual, residual) / power))
        if worst is None or relative_rms > worst["relative_error_rms"]:
            worst = {"start_s": start / SAMPLE_RATE, "relative_error_rms": relative_rms,
                     "reference_rms": float(np.sqrt(power / len(reference)))}
    return {"exact": not np.any(error), "monitor_offset_samples": offset,
            "sample_error_rms": float(np.sqrt(np.mean(error ** 2))),
            "relative_error_rms": float(np.linalg.norm(error) / np.linalg.norm(expected)),
            "active_windows": active_windows, "worst_active_window": worst}


def load_packets(root, arm, section, case):
    directory = root / arm / section
    with (directory / f"{arm}.jsonl").open() as stream:
        frames = [row for line in stream if (row := json.loads(line))["case"] == case]
    if len(frames) != 1 or frames[0].get("cancel_sent") is not None:
        raise ValueError(f"{arm}/{case} requires one uninterrupted captured turn")
    path = directory / f"{case}-{arm}.wav"
    source = read_wave(path)
    offset, previous = 0, 0.0
    packets = []
    for item in frames[0]["rx"]:
        end = offset + 2 * item["samples"]
        seconds = item["seconds"]
        if not previous <= seconds or not offset < end <= len(source):
            raise ValueError(f"{arm}/{case} has invalid packet timing or sample counts")
        packets.append((seconds, NativeSpeechFrame(source[offset:end])))
        offset, previous = end, seconds
    if not packets or offset != len(source) or previous > frames[0]["end_seconds"]:
        raise ValueError(f"{arm}/{case} packet receipt does not cover the WAV")
    return path, source, packets


async def measure(args, directory, spoken_input, input_sink, output_sink, packets):
    def responses(_messages, *, media, cancelled, await_commit):
        if await_commit():
            start = monotonic()
            for timestamp, frame in packets:
                if cancelled.wait(max(0, start + timestamp - monotonic())):
                    return
                yield frame

    @contextmanager
    def factory():
        with AcousticTurnSession(responses, lambda pcm, _: len(pcm), trace_turn_timing=True) as session:
            yield AcousticWebSocketSession(session, [{"role": "system", "content": "Playback audit."},
                                                     {"role": "user", "content": ""}])

    async with serve_acoustic_websocket(factory, port=0, max_sessions=1, token=args.token.read_text().strip()) as server:
        args.url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}{PATH}"
        return await asyncio.to_thread(capture_deployed_input, args, directory, spoken_input, input_sink, output_sink)


def run(args):
    spoken_input = args.input.read_bytes()
    if sha256(spoken_input) != args.input_sha256:
        raise ValueError("the microphone fixture differs from the pinned recording")
    args.output.mkdir(mode=0o700)
    args.token = args.output / "acoustic.token"
    args.token.touch(mode=0o600, exist_ok=False)
    args.token.write_text(token_hex(32))
    complete = True
    try:
        with isolated_replay_sinks() as (input_sink, output_sink), (args.output / "results.jsonl").open("x") as log:
            for arm in ("stock", "stop-consensus"):
                for selection in args.case:
                    section, case = selection.split("/", 1)
                    path, source, packets = load_packets(args.source, arm, section, case)
                    directory = args.output / f"{arm}-{case}"
                    events, error, _ = asyncio.run(measure(args, directory, spoken_input, input_sink, output_sink,
                                                          packets))
                    monitor = read_wave(directory / "speaker.wav")
                    kinds = {row["type"] for row in events}
                    row = {
                        "case": case, "arm": arm, "source": str(path), "source_pcm_sha256": sha256(source),
                        "monitor_pcm_sha256": sha256(monitor), "input_sha256": args.input_sha256,
                        "source_samples": len(source) // 2, "monitor_samples": len(monitor) // 2,
                        "source_packets": len(packets), "error": error,
                        "capture_and_playback_acknowledged": {
                            "client.speech_detected", "input.committed", "client.first_pcm_received",
                            "client.playback_drained", "playback.acknowledged",
                        } <= kinds,
                        **compare_playout(source, monitor),
                    }
                    print(json.dumps(row), file=log, flush=True)
                    print(json.dumps(row), flush=True)
                    complete &= error is None and row["capture_and_playback_acknowledged"]
    finally:
        args.token.unlink()
    if not complete:
        raise SystemExit("one or more microphone or playback receipts are incomplete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "input", "output", "deployed-suite", "client-python", "vad"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--input-sha256", required=True)
    parser.add_argument("--case", action="append", metavar="SECTION/CASE", required=True)
    parser.add_argument("--timeout", type=float, default=20)
    run(parser.parse_args())
