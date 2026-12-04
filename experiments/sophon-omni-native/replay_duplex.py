"""Replay local audio in real time and save aligned input/output tracks."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import subprocess
import time
import wave
from pathlib import Path
from urllib.parse import urlsplit

import websockets

AUDIO_EVENTS = {"response.output_audio.delta", "response.audio.delta"}


async def replay(url: str, source: Path, trailing_seconds: float):
    pcm = subprocess.check_output([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(source),
        "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1",
    ])
    input_chunk = 320 * 4
    pcm += b"\0" * (-len(pcm) % input_chunk)
    output = bytearray()
    events = []
    sample_rate = 24_000
    async with websockets.connect(url, proxy=None, max_size=4 * 1024 * 1024) as client:
        await client.send(json.dumps({
            "type": "session.update",
            "session": {
                "modalities": ["text", "audio"], "input_audio_format": "pcm_f32le",
                "output_audio_format": "pcm16", "turn_detection": {"type": "server_vad"},
                "voice": "chelsie", "extra_body": {"auto_response": True, "language": "en"},
            },
        }))
        for expected in ("session.created", "session.updated"):
            event = json.loads(await asyncio.wait_for(client.recv(), timeout=10))
            if event.get("type") != expected:
                raise RuntimeError(f"unexpected realtime setup event {event.get('type')}")
            sample_rate = event.get("session", {}).get("output_sample_rate_hz", sample_rate)

        clock = time.monotonic()

        async def read_output():
            async for raw in client:
                event = json.loads(raw)
                elapsed = time.monotonic() - clock
                kind = event["type"]
                if kind in AUDIO_EVENTS:
                    samples = base64.b64decode(event["delta"], validate=True)
                    if len(samples) % 2:
                        raise RuntimeError("odd PCM byte count")
                    cursor = 2 * round(elapsed * sample_rate)
                    if cursor > len(output):
                        output.extend(b"\0" * (cursor - len(output)))
                    output.extend(samples)
                    events.append({"type": "audio_chunk", "time_s": elapsed, "samples": len(samples) // 2})
                else:
                    events.append({"type": kind, "time_s": elapsed})
                    if kind == "response.cancelled":
                        del output[2 * round(elapsed * sample_rate):]
                    if kind == "error":
                        raise RuntimeError("realtime worker reported an error")

        reader = asyncio.create_task(read_output())
        try:
            silence = b"\0" * input_chunk
            for index in range(len(pcm) // input_chunk + round(trailing_seconds * 50)):
                if reader.done():
                    reader.result()
                    raise RuntimeError("realtime worker closed during input")
                chunk = pcm[index * input_chunk : (index + 1) * input_chunk] or silence
                await client.send(json.dumps({
                    "type": "input_audio_buffer.append", "audio": base64.b64encode(chunk).decode(),
                    "format": "pcm_f32le", "sample_rate_hz": 16000,
                }))
                await asyncio.sleep(max(0, clock + (index + 1) * 0.02 - time.monotonic()))
        finally:
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)
    return bytes(output), sample_rate, events


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--realtime", required=True)
    parser.add_argument("--subset", type=Path, required=True)
    parser.add_argument("--case", type=int, action="append", required=True)
    parser.add_argument("--trailing-seconds", type=float, default=5)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    endpoint = urlsplit(args.realtime)
    if endpoint.scheme != "ws" or endpoint.hostname not in {"127.0.0.1", "::1", "localhost"}:
        parser.error("replay requires a local realtime worker")
    if not 0 < args.trailing_seconds <= 30 or any(case < 1 for case in args.case):
        parser.error("invalid capture tail or clip identifier")
    for case in args.case:
        source = args.subset / str(case) / "input.wav"
        folder = args.out / str(case)
        folder.mkdir(mode=0o700, parents=True, exist_ok=False)
        pcm, rate, events = asyncio.run(replay(args.realtime, source, args.trailing_seconds))
        (folder / "input.wav").write_bytes(source.read_bytes())
        with wave.open(str(folder / "output.wav"), "wb") as dest:
            dest.setparams((1, 2, rate, 0, "NONE", ""))
            dest.writeframes(pcm)
        (folder / "replay.json").write_text(json.dumps({
            "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "clock": "client receipt and simulated PCM queue",
            "sample_rate": rate, "events": events,
        }, indent=2) + "\n")
        print(f"case {case}: {sum(event.get('samples', 0) for event in events)} output samples", flush=True)


if __name__ == "__main__":
    main()
