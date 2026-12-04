"""Replay the frozen Seattle waveform into the native acoustic WebSocket."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time
import wave
from pathlib import Path
from urllib.parse import urlsplit

from websockets.asyncio.client import connect

from probe_acoustic_tool_turn import load_fixture
from training_suite.sophon_acoustic_session import INPUT_FRAME_BYTES
from training_suite.sophon_acoustic_websocket import INPUT_HEADER, OUTPUT_HEADER, PATH, PROTOCOL
from training_suite.sophon_speech import SAMPLE_RATE


async def replay(url: str, fixture) -> tuple[dict, bytes]:
    result = {"fixture_pcm_sha256": fixture.receipt["committed_pcm_sha256"], "events": []}
    output = bytearray()
    async with connect(url, proxy=None, max_size=65_536, close_timeout=2) as socket:
        async with asyncio.timeout(150):
            ready = json.loads(await socket.recv())
            if ready["type"] != "session.ready" or ready["protocol"] != PROTOCOL:
                raise RuntimeError("the native acoustic worker returned an unexpected protocol")
            result["contract"] = ready
            await socket.send('{"type":"input.speech_started"}')
            started = time.monotonic()
            for seq, offset in enumerate(range(0, len(fixture.pcm), INPUT_FRAME_BYTES)):
                await socket.send(INPUT_HEADER.pack(seq) + fixture.pcm[offset:offset + INPUT_FRAME_BYTES])
                await asyncio.sleep(max(0, started + (seq + 1) * 0.02 - time.monotonic()))
            await socket.send(json.dumps({"type": "input.speech_stopped", "through_seq": fixture.through_seq}))
            staged = json.loads(await socket.recv())
            if staged["type"] != "input.staged":
                raise RuntimeError("the frozen audio boundary was rejected")
            generation = staged["generation"]
            try:
                await asyncio.wait_for(socket.recv(), timeout=0.2)
            except TimeoutError:
                result["precommit_output_empty"] = True
            else:
                raise RuntimeError("the session returned output before the committed turn")
            committed = time.monotonic()
            await socket.send(json.dumps({"type": "input.commit", "generation": generation}))
            sequence = 0
            while True:
                message = await socket.recv()
                elapsed = (time.monotonic() - committed) * 1_000
                if isinstance(message, bytes):
                    if OUTPUT_HEADER.unpack_from(message) != (generation, sequence):
                        raise RuntimeError("unexpected generation or sequence in native PCM output")
                    frame = message[OUTPUT_HEADER.size:]
                    if not frame or len(frame) % 2:
                        raise RuntimeError("invalid native PCM frame")
                    if any(frame):
                        result.setdefault("first_nonsilent_client_pcm_ms", elapsed)
                    output.extend(frame)
                    sequence += 1
                else:
                    event = json.loads(message)
                    if event.get("generation") != generation:
                        raise RuntimeError("unexpected generation in native acoustic event")
                    result["events"].append({"elapsed_since_commit_ms": elapsed, **event})
                    if event["type"] == "response.done":
                        result["turn_status"] = event["status"]
                        break
            await socket.send(json.dumps({"type": "playback.finished", "generation": generation}))
            receipt = json.loads(await socket.recv())
            if receipt != {"type": "playback.acknowledged", "generation": generation}:
                raise RuntimeError("native acoustic worker did not acknowledge completion")
    calls = [event for event in result["events"] if event["type"] == "response.tool.call"]
    results = [event for event in result["events"] if event["type"] == "tool.result"]
    text = [event["text"] for event in result["events"] if event["type"] == "response.text.final"]
    final = text[-1].casefold() if text else ""
    result["passed"] = (
        result["turn_status"] == "ok" and len(calls) == len(results) == 1
        and calls[0]["name"] == "get_weather" and calls[0]["id"] == results[0]["id"]
        and set(calls[0]["arguments"]) == {"city"} and str(calls[0]["arguments"]["city"]).casefold() == "seattle"
        and results[0]["status"] == "ok" and "light rain" in final and ("17" in final or "seventeen" in final)
        and "first_nonsilent_client_pcm_ms" in result
        and all(event["type"] != "response.speech_error" for event in result["events"])
    )
    return result, bytes(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    url = urlsplit(args.url)
    if (url.scheme != "ws" or url.hostname not in {"127.0.0.1", "::1", "localhost"} or url.path != PATH
            or url.username is not None or url.password is not None or url.query or url.fragment):
        parser.error("the native acoustic WebSocket must be the loopback acoustic route")
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    result, pcm = asyncio.run(replay(args.url, load_fixture(args.fixture)))
    if pcm:
        output = args.out / "output.wav"
        with wave.open(str(output), "wb") as stream:
            stream.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
            stream.writeframes(pcm)
        result["output_sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
    (args.out / "capture.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": result["passed"], "events": len(result["events"])}))


if __name__ == "__main__":
    main()
