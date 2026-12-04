"""Replay upstream's Melbourne recording and return a deterministic local tool result."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import subprocess
import time
import uuid
import wave
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import websockets

TOOLS = [{
    "type": "function", "name": "get_weather",
    "description": "Look up tomorrow's weather forecast for a city.",
    "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}},
        "required": ["city"], "additionalProperties": False,
    },
}]
RESULT = {"city": "Melbourne", "forecast": "light rain", "low_c": 14, "high_c": 19}
MELBOURNE = {
    "instructions": "You are a friendly phone assistant. For any weather question, call get_weather, then tell the caller the result in one short sentence.",
    "tools": TOOLS, "expected_name": "get_weather", "expected_arguments": {"city": "Melbourne"},
    "result": RESULT,
}
AUDIO_EVENTS = {"response.output_audio.delta", "response.audio.delta"}
TEXT_EVENTS = {
    "response.output_audio_transcript.delta", "response.audio_transcript.delta",
    "response.output_text.delta", "response.text.delta",
}


async def probe(url: str, bridge: str, wav: bytes, timeout: float, scenario: dict, *, pcm_out: Path | None = None) -> dict:
    def arguments_match(args):
        expected = scenario["expected_arguments"]
        return (
            isinstance(args, dict) and args.keys() == expected.keys()
            and all(
                str(args[key]).strip().casefold() == str(value).strip().casefold()
                for key, value in expected.items()
            )
        )

    pcm = subprocess.check_output([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0",
        "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1",
    ], input=wav)
    started = time.monotonic()
    calls = []
    events = []
    captions = []
    audio = []
    captured = bytearray() if pcm_out is not None else None
    sample_rate = 24_000
    finished_audio_turn = asyncio.Event()
    current_response_audio = False
    result_sent_ms = None
    end_of_input_ms = None

    def elapsed() -> float:
        return round((time.monotonic() - started) * 1000, 3)

    async with (
        httpx.AsyncClient(timeout=6, trust_env=False) as client,
        websockets.connect(url, proxy=None, max_size=4 * 1024 * 1024) as socket,
    ):
        bridge_key = uuid.uuid4().hex
        endpoint = f"{bridge.rstrip('/')}/bridge/{bridge_key}"
        await socket.send(json.dumps({
            "type": "session.update",
            "session": {
                "instructions": scenario["instructions"],
                "modalities": ["text", "audio"], "input_audio_format": "pcm_f32le",
                "output_audio_format": "pcm16", "turn_detection": {"type": "server_vad"},
                "voice": "chelsie",
                "extra_body": {
                    "auto_response": True, "language": "en", "tools": scenario["tools"],
                    "tool_mode": "client", "bridge_key": bridge_key,
                },
            },
        }))
        for greeting in ("session.created", "session.updated"):
            event = json.loads(await asyncio.wait_for(socket.recv(), timeout=10))
            if event["type"] != greeting:
                raise RuntimeError(f"expected {greeting}, received {event['type']}")
            sample_rate = event.get("session", {}).get("output_sample_rate_hz", sample_rate)

        async def read_replies():
            nonlocal current_response_audio
            async for raw in socket:
                event = json.loads(raw)
                kind = event["type"]
                if kind in AUDIO_EVENTS:
                    chunk = base64.b64decode(event["delta"], validate=True)
                    if chunk:
                        if len(chunk) % 2:
                            raise RuntimeError("Sophon returned an invalid PCM16 frame")
                        if captured is not None:
                            captured.extend(chunk)
                        audio.append((elapsed(), len(chunk)))
                        current_response_audio = True
                elif kind in TEXT_EVENTS:
                    captions.append((elapsed(), kind, event["delta"]))
                else:
                    events.append((elapsed(), kind))
                    if kind in {"error", "operation.error"}:
                        raise RuntimeError(f"Sophon realtime returned {kind}: {event}")
                    if kind == "response.done" and current_response_audio:
                        finished_audio_turn.set()
                        current_response_audio = False

        async def read_calls():
            nonlocal result_sent_ms
            while True:
                reply = await client.get(endpoint + "/events", params={"wait": 1})
                reply.raise_for_status()
                for event in reply.json().get("events", []):
                    calls.append({"observed_ms": elapsed(), **event})
                    args = event.get("arguments")
                    if (
                        result_sent_ms is not None
                        or event.get("type") != "tool_call"
                        or event.get("name") != scenario["expected_name"]
                        or not arguments_match(args)
                    ):
                        continue
                    await finished_audio_turn.wait()
                    reply = await client.post(endpoint + "/result", json={
                        "call_id": event["call_id"], "output": json.dumps(scenario["result"]), "speak": True,
                    })
                    reply.raise_for_status()
                    result_sent_ms = elapsed()

        async def send_audio():
            nonlocal end_of_input_ms
            chunk_bytes = 320 * 4
            frames = b"\0" * (chunk_bytes * 25) + pcm
            frames += b"\0" * (-len(frames) % chunk_bytes)
            clock = time.monotonic()
            for index in range(len(frames) // chunk_bytes + round(timeout * 50)):
                chunk = frames[index * chunk_bytes : (index + 1) * chunk_bytes]
                if not chunk:
                    if end_of_input_ms is None:
                        end_of_input_ms = elapsed()
                    chunk = b"\0" * chunk_bytes
                await socket.send(json.dumps({
                    "type": "input_audio_buffer.append", "audio": base64.b64encode(chunk).decode(),
                    "format": "pcm_f32le", "sample_rate_hz": 16000,
                }))
                await asyncio.sleep(max(0, clock + (index + 1) * 0.02 - time.monotonic()))

        receivers = [asyncio.create_task(read_replies()), asyncio.create_task(read_calls())]
        try:
            sender = asyncio.create_task(send_audio())
            await asyncio.wait([sender, *receivers], return_when=asyncio.FIRST_COMPLETED)
            for task in (sender, *receivers):
                if task.done():
                    task.result()
        finally:
            for task in (sender, *receivers):
                task.cancel()
            await asyncio.gather(sender, *receivers, return_exceptions=True)
    result_audio = [ms for ms, _ in audio if result_sent_ms is not None and ms > result_sent_ms]
    report = {
        "fixture_sha256": hashlib.sha256(wav).hexdigest(),
        "tool_definitions": scenario["tools"], "tool_result_fixture": scenario["result"],
        "input_complete_ms": end_of_input_ms,
        "first_pcm_ms": audio[0][0] if audio else None,
        "calls": calls,
        "result_accepted_ms": result_sent_ms,
        "first_pcm_after_result_ms": result_audio[0] if result_audio else None,
        "caption_events": captions,
        "events": events,
    }
    if captured:
        with pcm_out.open("xb") as destination, wave.open(destination, "wb") as stream:
            stream.setparams((1, 2, sample_rate, 0, "NONE", "not compressed"))
            stream.writeframes(captured)
        report["received_audio"] = {
            "sample_rate_hz": sample_rate, "samples": len(captured) // 2,
            "pcm_sha256": hashlib.sha256(captured).hexdigest(),
            "wav_sha256": hashlib.sha256(pcm_out.read_bytes()).hexdigest(),
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--realtime", required=True)
    parser.add_argument("--bridge", required=True)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pcm-out", type=Path, help="Write a WAV of the received speech PCM")
    parser.add_argument("--seconds-after-input", type=float, default=20)
    parser.add_argument("--scenario", type=Path)
    args = parser.parse_args()
    for url, scheme in ((args.realtime, "ws"), (args.bridge, "http")):
        parts = urlsplit(url)
        if parts.scheme != scheme or parts.hostname not in {"127.0.0.1", "::1", "localhost"}:
            parser.error("the realtime and tool bridge endpoints must be local")
    if not 0 < args.seconds_after_input <= 60:
        parser.error("invalid capture window")
    scenario = json.loads(args.scenario.read_text()) if args.scenario else MELBOURNE
    receipt = asyncio.run(probe(
        args.realtime, args.bridge, args.wav.read_bytes(), args.seconds_after_input, scenario, pcm_out=args.pcm_out,
    ))
    args.out.write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: v for k, v in receipt.items() if k not in {"events", "caption_events"}}, indent=2))


if __name__ == "__main__":
    main()
