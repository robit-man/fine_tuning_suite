"""Replay paired spoken questions and reversed native video through the live acoustic server."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

from PIL import Image, ImageDraw
from websockets.exceptions import ConnectionClosedError

from probe_native_acoustic_websocket import read_pcm_fixture, replay
from training_suite.sophon_acoustic_websocket import PATH
from training_suite.sophon_speech import SAMPLE_RATE, SophonSpeech, render_sophon_pcm16


QUESTIONS = {
    "first": "What is the first color? Answer with one word.",
    "last": "What is the last color? Answer with one word.",
    "describe": "Describe the changes you see in the video in two complete sentences.",
}
COLORS = (("red", (225, 28, 34)), ("blue", (23, 77, 232)))


def write_wav(path, pcm, sample_rate):
    import wave

    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
        output.writeframes(pcm)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def prepare(directory, worker):
    directory.mkdir(mode=0o700)
    files = {}
    for name, text in QUESTIONS.items():
        path = directory / f"{name}.wav"
        write_wav(path, render_sophon_pcm16(worker, text, "en", sample_rate=16_000), 16_000)
        files[path.name] = digest(path.read_bytes())
    index = 0
    for _, color in COLORS:
        for inset in (27, 31):
            frame = Image.new("RGB", (128, 128), (115, 126, 112))
            ImageDraw.Draw(frame).polygon([(63, inset - 13), (125 - inset, 103), (inset, 103)], fill=color)
            path = directory / f"frame-{index}.png"
            frame.save(path)
            files[path.name] = digest(path.read_bytes())
            index += 1
    (directory / "fixtures.json").write_text(json.dumps({"questions": QUESTIONS, "sha256": files}, indent=2) + "\n")


async def replay_when_ready(url, audio, **options):
    for attempt in range(41):
        try:
            return await replay(url, audio, **options)
        except ConnectionClosedError as exc:
            if attempt == 40 or exc.rcvd is None or exc.rcvd.code != 1013:
                raise
            await asyncio.sleep(0.25)


async def measure(directory, url, out):
    fixtures = json.loads((directory / "fixtures.json").read_text())
    for name, expected in fixtures["sha256"].items():
        if digest((directory / name).read_bytes()) != expected:
            raise ValueError(f"changed video fixture: {name}")

    def clip(indices):
        return {"fps": 2, "frames": [
            {"mime_type": "image/png", "base64": base64.b64encode((directory / f"frame-{i}.png").read_bytes()).decode()}
            for i in indices
        ]}

    sequences = {"forward": (0, 1, 2, 3), "reverse": (2, 3, 0, 1)}
    out.mkdir(mode=0o700)
    cases = []
    for question in ("first", "last", "describe"):
        for direction, indices in sequences.items():
            if question == "describe" and direction == "reverse":
                continue
            audio = read_pcm_fixture(directory / f"{question}.wav")
            expected = None
            if question in {"first", "last"}:
                frame = indices[0] if question == "first" else indices[-1]
                expected = COLORS[frame // 2][0]
            record, pcm = await replay_when_ready(url, audio, barge_in=question == "describe", video=clip(indices),
                                                 expected_phrase=expected)
            final = next((event["text"] for event in reversed(record["events"]) if event["type"] == "response.text.final"), "")
            if expected:
                record["passed"] = record["passed"] and final.strip().casefold().rstrip(".!?") == expected
            else:
                record["passed"] = (record["interruption"]["terminal_status"] == "cancelled"
                                    and record["turn_status"] == "ok" and bool(pcm))
            name = f"{question}-{direction}"
            item = {"id": name, "expected_color": expected, "final_text": final, "frame_order": indices, **record}
            cases.append(item)
            if pcm:
                write_wav(out / f"{name}.wav", pcm, SAMPLE_RATE)
            (out / f"{name}.json").write_text(json.dumps(item, indent=2) + "\n")
            print(json.dumps({"id": name, "expected_color": expected, "text": final, "passed": item["passed"]}), flush=True)
    summary = {"scope": "native audio-video WebSocket replay with paired spoken queries, reversed clips and protocol cancellation",
               "cases": len(cases), "passed": sum(item["passed"] for item in cases),
               "color_passes": sum(item["passed"] for item in cases if item["expected_color"]),
               "interruption": next(item["interruption"] for item in cases if "interruption" in item),
               "inputs": fixtures["sha256"]}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    freeze = modes.add_parser("prepare")
    freeze.add_argument("--fixtures", type=Path, required=True)
    freeze.add_argument("--worker", required=True)
    run = modes.add_parser("run")
    run.add_argument("--fixtures", type=Path, required=True)
    run.add_argument("--url", required=True)
    run.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "prepare":
        prepare(args.fixtures, SophonSpeech(args.worker))
    else:
        target = urlsplit(args.url)
        if (target.scheme != "ws" or target.hostname not in {"127.0.0.1", "::1", "localhost"} or target.path != PATH
                or target.username is not None or target.password is not None or target.query or target.fragment):
            parser.error("the video replay requires the local acoustic WebSocket")
        asyncio.run(measure(args.fixtures, args.url, args.out))


if __name__ == "__main__":
    main()
