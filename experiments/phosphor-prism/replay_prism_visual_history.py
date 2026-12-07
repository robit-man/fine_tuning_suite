"""Prepare paired scene-memory questions and replay them through the native microphone client."""

import argparse
from array import array
import asyncio
from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic
from urllib.parse import urlsplit
import wave

from PIL import Image, ImageDraw

from probe_prism_virtual_duplex import latest, read_events, stop
from training_suite.sophon_acoustic_websocket import acoustic_path_variant
from training_suite.sophon_speech import SAMPLE_RATE, SophonSpeech, render_sophon_pcm16


QUESTIONS = (
    "What color is the square at the end of this clip? Say only the color, or say unavailable if there is no clip.",
    "What color is the circle in this new image? Say only the color.",
    "Give me the video's first square color, or say missing.",
    "Give me the video's first square color or missing, then the still image's circle color.",
)
RATE = 16_000
MONITOR_PEAK_FLOOR = 200


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def prepare(directory, worker):
    directory.mkdir(mode=0o700)
    prompts = []
    for index, text in enumerate(QUESTIONS, 1):
        path = directory / f"call-{index}.wav"
        pcm = render_sophon_pcm16(worker, text, "en", sample_rate=RATE)
        if not pcm:
            raise RuntimeError("a spoken fixture produced no audio")
        with wave.open(str(path), "wb") as output:
            output.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            output.writeframes(pcm)
        prompts.append({"text": text, "path": path.name, "sha256": digest(path)})

    def image(name, color, circle=False):
        path = directory / f"{name}.png"
        canvas = Image.new("RGB", (128, 128), "#e1e1e1")
        draw = ImageDraw.Draw(canvas)
        shape = draw.ellipse if circle else draw.rectangle
        shape((22, 22, 105, 105), fill=color)
        canvas.save(path)
        return {"path": path.name, "sha256": digest(path)}

    red, green = image("red-square", "#dc2028"), image("green-square", "#08a047")
    blue = image("blue-circle", "#175bdc", circle=True)
    episodes = []
    for name, colors in (("forward", (red, green)), ("reverse", (green, red)), ("missing", ())):
        clip = {"video": {"fps": 2, "frames": [frame for frame in colors for _ in range(2)]}} if colors else None
        manifest = directory / f"{name}-media.json"
        write_json(manifest, [clip, {"image": blue}, None, None])
        first = {"forward": "red", "reverse": "green", "missing": "missing"}[name]
        last = {"forward": "green", "reverse": "red", "missing": "unavailable"}[name]
        episodes.append({"id": name, "media_manifest": manifest.name, "media_sha256": digest(manifest),
                         "expected": [[last], ["blue"], [first], [first, "blue"]]})
    write_json(directory / "panel.json", {"schema": "robit.prism.scene-recall.v1", "prompts": prompts,
               "episodes": episodes, "qualification": "Paired synthetic caller audio through the native microphone client."})


def verified_audio(directory, record):
    path = directory / record["path"]
    if digest(path) != record["sha256"]:
        raise ValueError(f"caller fixture changed: {path}")
    with wave.open(str(path), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, RATE):
            raise ValueError(f"caller fixture must be native input PCM: {path}")
        pcm = audio.readframes(audio.getnframes())
    if not pcm:
        raise ValueError(f"empty caller fixture: {path}")
    return pcm


def seal_speaker_wav(raw, path):
    pcm = raw.read_bytes()
    samples = array("h", pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        output.writeframes(pcm)
    raw.unlink()
    return {"path": path.name, "sha256": digest(path), "samples": len(samples),
            "peak_pcm16": max(map(abs, samples), default=0)}


async def invoke(args, output, manifest, prompts):
    event_file = output / "events.jsonl"
    command = [sys.executable, "-m", "training_suite", "sophon-live-mic", "--url", args.url,
               "--source", f"{args.source}.monitor", "--sink", args.sink, "--vad-model", str(args.vad),
               "--events", str(event_file), "--trace-final-text", "--turn-media", str(manifest),
               "--playback-prebuffer-ms", "900", "--commit-silence-ms", str(args.commit_silence_ms)]
    if args.token_file:
        command.extend(["--token-file", str(args.token_file)])

    async def inject(pcm):
        process = await asyncio.create_subprocess_exec("pacat", "--playback", "--raw", f"--rate={RATE}", "--channels=1",
                                                       "--format=s16le", "--latency-msec=30", f"--device={args.source}",
                                                       stdin=asyncio.subprocess.PIPE)
        try:
            await process.communicate(pcm + bytes(RATE * 2))
            if process.returncode:
                raise RuntimeError("virtual caller audio injection failed")
        finally:
            await stop(process)

    async def wait_event(client, kind, generation=None, after=None):
        deadline = monotonic() + args.timeout
        while monotonic() < deadline:
            event = latest(read_events(event_file), kind, generation)
            if event is not None and (after is None or event["generation"] > after):
                return event
            if client.returncode is not None:
                raise RuntimeError(f"native microphone client exited with {client.returncode}")
            await asyncio.sleep(.05)
        raise TimeoutError(f"native microphone did not report {kind} for generation {generation}")

    committed, recordings = [], []
    with (output / "client.stdout").open("xb") as text, (output / "client.stderr").open("xb") as errors:
        client = await asyncio.create_subprocess_exec(*command, stdout=text, stderr=errors)
        try:
            await wait_event(client, "client.session_ready")
            await asyncio.sleep(.45)
            generation = 0
            for index, pcm in enumerate(prompts, 1):
                raw = output / f"speaker-{index}.pcm"
                with raw.open("xb") as speaker:
                    monitor = await asyncio.create_subprocess_exec(
                        "parec", "--raw", f"--rate={SAMPLE_RATE}", "--format=s16le", "--channels=1", "--latency-msec=20",
                        f"--device={args.sink}.monitor", stdout=speaker, stderr=errors)
                    try:
                        await asyncio.sleep(.15)
                        await inject(pcm)
                        event = await wait_event(client, "input.committed", after=generation)
                        generation = event["generation"]
                        committed.append(generation)
                        await wait_event(client, "playback.acknowledged", generation)
                        await asyncio.sleep(.15)
                        if monitor.returncode is not None:
                            raise RuntimeError(f"speaker monitor exited with {monitor.returncode}")
                    finally:
                        await stop(monitor)
                        recordings.append(seal_speaker_wav(raw, output / f"speaker-{index}.wav"))
        except (TimeoutError, RuntimeError) as error:
            write_json(output / "failure.json", {"error": str(error), "committed": committed})
        finally:
            await stop(client)
    return read_events(event_file), committed, recordings


def verified_result(events, committed, recordings, expected, attached):
    def normalize(text):
        return text.lower().translate(str.maketrans(",.!?;", "     ")).split()

    cases = []
    media_events = {event["generation"]: event["kind"] for event in events if event["type"] == "client.media_committed"}
    replies = {event["generation"]: event["text"] for event in events if event["type"] == "response.text.final" and "text" in event}
    observed_commits = [event["generation"] for event in events if event["type"] == "input.committed"]
    for index, words in enumerate(expected):
        generation = committed[index] if index < len(committed) else None
        delivered = any(event["type"] == "client.playback_drained" and event["generation"] == generation for event in events)
        status = latest(events, "response.done", generation) if generation is not None else None
        text = replies.get(generation, "")
        tool_calls = sum(event["type"] == "response.tool.call" and event["generation"] == generation for event in events)
        media_ok = generation is not None and media_events.get(generation) == attached[index]
        capture = recordings[index] if index < len(recordings) else None
        audio_present = capture is not None and capture["peak_pcm16"] >= MONITOR_PEAK_FLOOR
        cases.append({"turn": index + 1, "generation": generation, "expected": words, "reply": text, "speaker_drained": delivered,
                      "speaker_capture": capture, "media_as_registered": media_ok, "tool_calls": tool_calls,
                      "automated_passed": bool(status and status["status"] == "ok" and delivered and media_ok and audio_present
                                               and not tool_calls and observed_commits == committed and normalize(text) == words)})
    return cases


async def run(args):
    devices = json.loads(subprocess.check_output(["pactl", "-f", "json", "list", "sinks"]))
    virtual = {device["name"] for device in devices
               if device.get("properties", {}).get("factory.name") == "support.null-audio-sink"}
    if not {args.source, args.sink} <= virtual:
        raise ValueError("scene recall replay requires two PipeWire null sinks")
    panel = args.fixtures / "panel.json"
    if digest(panel) != args.panel_sha256:
        raise ValueError("the visual-history evaluation panel changed")
    record = json.loads(panel.read_text())
    prompts = [verified_audio(args.fixtures, item) for item in record["prompts"]]
    args.out.mkdir(mode=0o700)
    summary = []
    for episode in record["episodes"]:
        output = args.out / episode["id"]
        output.mkdir(mode=0o700)
        manifest = args.fixtures / episode["media_manifest"]
        if digest(manifest) != episode["media_sha256"]:
            raise ValueError("the visual-history turn schedule changed")
        expected_media = [next(iter(item)) if item else None for item in json.loads(manifest.read_text())]
        events, committed, recordings = await invoke(args, output, manifest, prompts)
        cases = verified_result(events, committed, recordings, episode["expected"], expected_media)
        write_json(output / "cases.json", cases)
        summary.append({"episode": episode["id"], "automated_passed": sum(item["automated_passed"] for item in cases),
                        "cases": len(cases)})
    write_json(args.out / "summary.json", {"scope": "Native microphone client with recorded caller input and virtual speaker. "
               "Exact answer text, playback events and above-floor virtual output. Per-turn WAVs require independent word review.",
               "monitor_peak_floor_pcm16": MONITOR_PEAK_FLOOR, "episodes": summary})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    staging = modes.add_parser("prepare")
    staging.add_argument("--worker", required=True)
    replay = modes.add_parser("run")
    for cli in (staging, replay):
        cli.add_argument("--fixtures", type=Path, required=True)
    for name in ("url", "source", "sink", "panel-sha256"):
        replay.add_argument(f"--{name}", required=True)
    for name in ("vad", "token-file", "out"):
        replay.add_argument(f"--{name}", type=Path, required=name != "token-file")
    replay.add_argument("--timeout", type=float, default=180)
    replay.add_argument("--commit-silence-ms", type=int, default=512)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.fixtures, SophonSpeech(args.worker))
    else:
        address = urlsplit(args.url)
        if args.source == args.sink or address.scheme != "ws" or address.hostname not in {"localhost", "127.0.0.1", "::1"}:
            parser.error("use a loopback native WebSocket and distinct private audio routes")
        acoustic_path_variant(address.path)
        asyncio.run(run(args))
