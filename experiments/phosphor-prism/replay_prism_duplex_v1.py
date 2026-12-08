"""Capture frozen CANDOR audio through the deployed Prism microphone client."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import time
from urllib.parse import urlsplit

import numpy as np

from ornith_duplex_v3_portal import isolated_client_command
from replay_egg_duplex_barge import SpeakerMonitor
from replay_ornith_duplex_v1 import (
    OUTPUT_RATE, SUBSETS, TRAILING_SECONDS, align_monitor, digest, load_cohort, load_recording,
    monitor_origin_ns, read_monitor, run_cohort,
)
from run_prism_intent_replay import PCM_OPTIONS, admitted_prism_client, deployed_client_command, events
from tool_horizon_portal import horizon_portal_listener
from tool_horizon_recording import publish_receipt, write_json


INPUT_RATE = 16_000


def locate_input(pcm, monitor):
    """Match three independent speech regions across the source and PipeWire monitor."""
    expected = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
    received = np.frombuffer(monitor, dtype="<i2").astype(np.float64)
    frame = INPUT_RATE // 5
    frames = len(expected) // frame
    if frames < 3 or len(received) < frame:
        raise ValueError("too few samples for the caller clock alignment")
    candidates = expected[:frames * frame].reshape(-1, frame)
    energies = (candidates ** 2).sum(axis=1)
    accumulated = np.r_[0.0, np.cumsum(received)]
    summed = accumulated[frame:] - accumulated[:-frame]
    squared = np.r_[0.0, np.cumsum(received ** 2)]
    variance = np.maximum(0, squared[frame:] - squared[:-frame] - summed ** 2 / frame)
    fft_size = 1 << (len(received) + frame - 2).bit_length()
    received_spectrum = np.fft.rfft(received, fft_size)
    anchors = []
    for indexes in np.array_split(np.arange(frames), 3):
        index = int(indexes[np.argmax(energies[indexes])])
        anchor = candidates[index] - candidates[index].mean()
        energy = np.dot(anchor, anchor)
        if not energy:
            continue
        scale = np.sqrt(variance * energy)
        convolution = np.fft.irfft(received_spectrum * np.fft.rfft(anchor[::-1], fft_size), fft_size)
        values = convolution[frame - 1:len(received)]
        scores = np.divide(values, scale, out=np.zeros_like(values), where=scale > 0)
        position = int(np.argmax(scores))
        if scores[position] >= .95:
            anchors.append({"source_sample": index * frame, "monitor_sample": position,
                            "similarity": float(scores[position])})
    offsets = [item["monitor_sample"] - item["source_sample"] for item in anchors]
    if len(offsets) < 2 or min(offsets) < 0 or max(offsets) - min(offsets) > INPUT_RATE // 50:
        raise ValueError("caller waveform markers do not agree on the input monitor clock")
    return {"start_sample": round(median(offsets)), "spread_samples": max(offsets) - min(offsets), "anchors": anchors}


def capture(args, row, directory, sinks):
    source = args.dataset / row["subset"] / str(row["case"])
    audio, pcm, labels = load_recording(source, row)
    directory.mkdir(mode=0o700)
    input_sink, output_sink = sinks
    event_path = directory / "events.jsonl"
    input_wave, output_wave = directory / "input-monitor.wav", directory / "speaker-monitor.wav"
    error = input_ns = matched = None
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"}
    command = deployed_client_command(args, event_path, input_sink, output_sink)
    with (isolated_client_command(command, directory, [args.decoder_port]) as invocation,
          SpeakerMonitor(input_sink, input_wave, sample_rate=INPUT_RATE) as inlet,
          SpeakerMonitor(output_sink, output_wave, sample_rate=OUTPUT_RATE) as speaker):
        try:
            with admitted_prism_client(invocation, directory=directory, source=f"{input_sink}.monitor",
                                       cwd=args.deployed_suite, env=env) as client:
                subprocess.run(["pacat", "--playback", *PCM_OPTIONS, f"--rate={INPUT_RATE}", f"--device={input_sink}"],
                               input=pcm, timeout=max(35, len(pcm) / (INPUT_RATE * 2) + 10), check=True)
                # The trim below enforces the scoring window on the input monitor's sample clock.
                expires = time.monotonic() + TRAILING_SECONDS + .2
                while time.monotonic() < expires and client.poll() is None:
                    time.sleep(min(.1, max(0, expires - time.monotonic())))
                if client.poll() is not None:
                    error = f"the Prism client exited inside the capture window ({client.returncode})"
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            error = str(exc)
    try:
        matched = locate_input(pcm, read_monitor(input_wave, inlet.blocks, INPUT_RATE))
        input_ns = monitor_origin_ns(inlet.blocks) + round(matched["start_sample"] * 1e9 / INPUT_RATE)
    except ValueError as exc:
        error = str(exc) if error is None else error + " | " + str(exc)
    duration_s = len(pcm) / (INPUT_RATE * 2) + TRAILING_SECONDS
    output = directory / "output.wav"
    offset, audible = align_monitor(output_wave, output, speaker.blocks, input_ns, duration_s)
    rows = events(event_path) if event_path.is_file() else []
    commits = []
    if input_ns is not None:
        commits = [(event["monotonic_ns"] - input_ns) / 1e9 for event in rows if event["type"] == "input.committed"]
        commits = [stamp for stamp in commits if 0 <= stamp < duration_s]
    (directory / "input.wav").write_bytes(audio.read_bytes())
    write_json(directory / "monitor-blocks.json", {"input": inlet.blocks, "speaker": speaker.blocks})
    write_json(directory / "annotations.json", labels)
    preserved = [path for path in directory.iterdir() if path.is_file()]
    result = {**row, "runtime_id": args.runtime_id, "panel_sha256": args.manifest_sha256,
              "trailing_seconds": TRAILING_SECONDS, "sample_rate": OUTPUT_RATE,
              "monitor_clock": "caller and speaker PipeWire monitors on the workstation monotonic clock",
              "input_start_monotonic_ns": input_ns, "input_monitor_alignment": matched,
              "monitor_receipt_offset_ns": offset, "tool_catalog": "deployed schemas with effect dispatch disabled for CANDOR",
              "client_admitted": any(event["type"] == "client.trace_session" for event in rows),
              "commits_s": commits, "audible_playback": audible, "capture_error": error,
              "output_sha256": digest(output), "raw_artifacts": {path.name: digest(path) for path in sorted(preserved)}}
    publish_receipt(directory, result)
    print(json.dumps({"subset": row["subset"], "case": row["case"], "commits_s": commits,
                      "audible_playback": audible, "capture_error": error}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "manifest", "output", "deployed-suite", "client-python", "profile", "catalog", "vad",
                 "token", "gateway-ready", "model-ready", "speech-ready"):
        parser.add_argument(f"--{name}", required=True, type=lambda value: Path(value).absolute())
    for name in ("manifest-sha256", "client-revision", "runtime-id", "url"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--portal-port", type=int, required=True)
    parser.add_argument("--subset", choices=SUBSETS)
    parser.add_argument("--case", type=int, action="append")
    args = parser.parse_args()
    if args.case and (args.subset is None or not all(1 <= case <= SUBSETS[args.subset][2] for case in args.case)):
        parser.error("a case subset requires a registered CANDOR group and recording numbers")
    endpoint = urlsplit(args.url)
    if (endpoint.scheme != "ws" or endpoint.hostname != "127.0.0.1" or not endpoint.port
            or endpoint.path != "/acoustic" or endpoint.username or endpoint.query or endpoint.fragment):
        raise ValueError("the deployed client requires a local acoustic WebSocket")
    args.decoder_port = endpoint.port
    profile = json.loads(args.profile.read_text())
    if profile["qwen4"]["reasoning_effort"] not in {"low", "medium", "high"}:
        raise ValueError("CANDOR replay requires native thinking")
    git = ["git", "-C", str(args.deployed_suite)]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != args.client_revision:
        raise ValueError("the deployed Prism client revision changed")
    subprocess.run([*git, "diff", "--quiet", "HEAD", "--", "training_suite/sophon_live_client.py"], check=True)
    cohort = load_cohort(args.manifest, args.manifest_sha256)
    catalog = json.loads(args.catalog.read_text())
    identity = {"runtime_id": args.runtime_id, "client_revision": args.client_revision,
                "panel_sha256": args.manifest_sha256, "dataset_revision": cohort["dataset_revision"],
                "profile_sha256": digest(args.profile), "catalog_sha256": digest(args.catalog),
                "vad_sha256": digest(args.vad), "acoustic_url": args.url, "trailing_seconds": TRAILING_SECONDS,
                "code_sha256": {name: digest(Path(__file__).with_name(name)) for name in (
                    Path(__file__).name, "replay_ornith_duplex_v1.py", "replay_egg_duplex_barge.py",
                    "run_prism_intent_replay.py", "tool_horizon_portal.py",
                )}}
    token = args.token.read_text().strip()
    with horizon_portal_listener(catalog, token, port=args.portal_port) as (portal, _):
        stamp = {"scoped_portal": portal, "catalog_sha256": identity["catalog_sha256"]}
        if args.gateway_ready.is_file():
            if json.loads(args.gateway_ready.read_text()) != stamp:
                raise ValueError("the frozen CANDOR Portal readiness changed")
        else:
            write_json(args.gateway_ready, stamp)
        for _ in range(300):
            if args.model_ready.is_file() and args.speech_ready.is_file():
                break
            time.sleep(1)
        model_ready = json.loads(args.model_ready.read_text())
        if (model_ready["status"] != "ready" or model_ready["native_reasoning_effort"] != profile["qwen4"]["reasoning_effort"]
                or json.loads(args.speech_ready.read_text()).get("ok") is not True):
            raise ValueError("the scoped Prism decoder and original Talker are not ready")
        run_cohort(args, cohort, identity, lambda row, directory, sinks: capture(args, row, directory, sinks))


if __name__ == "__main__":
    main()
