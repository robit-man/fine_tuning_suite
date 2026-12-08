"""Measure a controlled route-check stall in the deployed Ornith capture loop."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import subprocess
from threading import Event, Thread
import time
import wave

import numpy as np
from scipy.signal import fftconvolve

from run_prism_intent_replay import isolated_replay_sinks, stop
from sophon_harness.duplex_voice import _capture_stream
from sophon_harness.pulse_audio import _inventory, restore_capture, select_devices
from tool_horizon_recording import write_json


class CaptureFinished(Exception):
    pass


class CaptureTrace:
    def __init__(self):
        self.frames = []
        self.arrivals = []
        self.finished = Event()

    def feed(self, sequence, pcm):
        if self.finished.is_set():
            raise CaptureFinished
        if sequence != len(self.frames) or len(pcm) != 640:
            raise ValueError("the deployed microphone did not deliver its registered frame sequence")
        self.arrivals.append(time.monotonic_ns())
        self.frames.append(pcm)

    def play(self):
        pass


def waveform_match(original, recorded):
    source, received = (np.frombuffer(pcm, dtype="<i2").astype(np.float64) for pcm in (original, recorded))
    if len(received) < len(source):
        raise ValueError("captured PCM is shorter than the caller fixture")
    cross = fftconvolve(received, source[::-1], mode="valid")
    offset = int(np.argmax(cross))
    aligned = received[offset:offset + len(source)]
    norm = np.linalg.norm(source) * np.linalg.norm(aligned)
    return {"source_offset_samples": offset, "waveform_correlation": float(np.dot(source, aligned) / norm) if norm else 0.0,
            "aligned_pcm_sha256": sha256(aligned.astype("<i2").tobytes()).hexdigest()}


def play(pcm, sink, player, directory):
    if player == "pacat":
        command = ["pacat", "--playback", "--raw", "--format=s16le", "--rate=16000", "--channels=1",
                   "--latency-msec=40", "--device", sink, "--client-name=Phosphor stall control"]
        subprocess.run(command, input=pcm, check=True, timeout=65)
        return
    graph = json.loads(subprocess.check_output(["pw-dump", "--no-colors", sink], timeout=8))
    targets = [row["id"] for row in graph if row["type"] == "PipeWire:Interface:Node"
               and row.get("info", {}).get("props", {}).get("node.name") == sink
               and row["info"]["props"].get("media.class") == "Audio/Sink"]
    if len(targets) != 1:
        raise RuntimeError("PipeWire did not expose the isolated playback sink")
    path = directory / "caller.wav"
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
        stream.writeframes(pcm)
    subprocess.run(["pw-play", "--latency", "40ms", "--target", sink, str(path)], check=True, timeout=65)


def replay(caller_pcm, pause_ms, player, directory):
    directory.mkdir(mode=0o700)
    trace = CaptureTrace()
    monitor_ready, client_ready = Event(), Event()
    reference_pcm, checks, errors = [], [], []
    injection_ns = None
    paused = False
    with isolated_replay_sinks() as (input_sink, output_sink):
        source = f"{input_sink}.monitor"
        routes = select_devices(source, output_sink)

        def verify_route(pid):
            nonlocal paused
            start = time.monotonic_ns()
            sources = _inventory("sources")
            if select_devices(source, output_sink, sources) != routes:
                raise RuntimeError("the isolated capture route changed")
            restore_capture(pid, source, sources)
            controlled = bool(not paused and injection_ns is not None and start - injection_ns >= 1_500_000_000)
            if controlled:
                paused = True
                time.sleep(pause_ms / 1000)
            checks.append({"start_ns": start, "end_ns": time.monotonic_ns(), "controlled_stall": controlled})

        def capture():
            try:
                _capture_stream(source, 1, 0, trace, verify_route, client_ready.set, None)
            except CaptureFinished:
                pass
            except Exception as error:
                errors.append(error)
                client_ready.set()

        def drain(pipe):
            while chunk := pipe.read1(4096):
                reference_pcm.append(chunk)
                monitor_ready.set()

        command = ["parec", "--raw", "--device", source, "--format=s16le", "--rate=16000", "--channels=1",
                   "--latency-msec=35", "--client-name=Phosphor independent input monitor"]
        with subprocess.Popen(command, stdout=subprocess.PIPE) as monitor:
            reader = Thread(target=drain, args=(monitor.stdout,), daemon=True)
            worker = Thread(target=capture, daemon=True)
            reader.start()
            worker.start()
            try:
                if not monitor_ready.wait(8) or not client_ready.wait(8) or errors:
                    raise RuntimeError(f"failed to open both private microphone streams: {errors}")
                preceding_silence = bytes(8_000)
                following_silence = bytes(48_000)
                injection_ns = time.monotonic_ns()
                play(preceding_silence + caller_pcm + following_silence, input_sink, player, directory)
                time.sleep(.35)
            finally:
                trace.finished.set()
                worker.join(8)
                stop(monitor)
                reader.join(4)
            if worker.is_alive() or reader.is_alive() or errors or not paused:
                raise RuntimeError(f"isolated audio capture did not finish: {errors}")

    received, reference = b"".join(trace.frames), b"".join(reference_pcm)
    (directory / "detector-input.pcm").write_bytes(received)
    (directory / "independent-monitor.pcm").write_bytes(reference)
    write_json(directory / "timing.json", {"injection_ns": injection_ns, "detector_frame_ns": trace.arrivals, "route_checks": checks})
    claimed, = (check for check in checks if check["controlled_stall"])
    gaps = [(after - before) / 1e6 for before, after in zip(trace.arrivals, trace.arrivals[1:])]
    affected = [(after - before) / 1e6 for before, after in zip(trace.arrivals, trace.arrivals[1:])
                if before <= claimed["start_ns"] <= claimed["end_ns"] <= after]
    return {"player": player, "injected_stall_ms": pause_ms,
            "route_check_ms": (claimed["end_ns"] - claimed["start_ns"]) / 1e6,
            "max_detector_gap_ms": max(gaps), "gap_containing_check_ms": affected[0] if affected else None,
            "detector": waveform_match(caller_pcm, received), "monitor": waveform_match(caller_pcm, reference)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", action="append", required=True)
    parser.add_argument("--compare-players", action="store_true", help="Compare PulseAudio and native PipeWire playback without injected stalls")
    args = parser.parse_args()
    inventory = {row["id"]: row["utterances"] for row in json.loads(args.inputs.read_text())["turns"]}
    args.out.mkdir(mode=0o700)
    conditions = [("pacat", 0), ("pw-play", 0)] if args.compare_players else [("pacat", stall) for stall in (0, 150, 450)]
    plan = [(case, player, stall) for case in args.case for player, stall in conditions]
    Random(883371).shuffle(plan)
    rows = []
    for case, player, stall in plan:
        fixture, = inventory[case]
        pcm = (args.inputs.parent / f"{fixture['prompt_sha256']}.pcm").read_bytes()
        if sha256(pcm).hexdigest() != fixture["pcm_sha256"]:
            raise ValueError(f"caller fixture changed for {case}")
        suffix = player if args.compare_players else f"{stall}ms"
        row = {"case": case, "source_pcm_sha256": fixture["pcm_sha256"],
               **replay(pcm, stall, player, args.out / f"{case}.{suffix}")}
        rows.append(row)
        print(json.dumps(row), flush=True)
    write_json(args.out / "summary.json", {"scope": "transport-only reproduction in the pinned Ornith microphone loop",
                                           "trials": rows})


if __name__ == "__main__":
    main()
