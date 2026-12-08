"""Replay the existing duplex fixtures through the suite's acoustic WebSocket."""

from __future__ import annotations

import asyncio
import json
import subprocess
import time
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosedError

from training_suite.sophon_acoustic_session import INPUT_FRAME_BYTES
from training_suite.sophon_acoustic_websocket import INPUT_HEADER, OUTPUT_HEADER, PROTOCOL
from training_suite.sophon_speech import SAMPLE_RATE
from training_suite.sophon_vad import SileroSpeechProbability, SophonVoiceBoundaries


@asynccontextmanager
async def open_native_session(url: str):
    for attempt in range(21):
        async with AsyncExitStack() as stack:
            try:
                socket = await stack.enter_async_context(connect(url, proxy=None, max_size=65_536, close_timeout=2))
                ready = json.loads(await asyncio.wait_for(socket.recv(), timeout=10))
            except ConnectionClosedError as error:
                close = error.rcvd
                if attempt == 20 or close is None or close.code != 1013 or close.reason != "acoustic session capacity":
                    raise
            else:
                if ready["type"] != "session.ready" or ready["protocol"] != PROTOCOL:
                    raise RuntimeError("unexpected native duplex session protocol")
                yield socket, ready
                return
        await asyncio.sleep(0.25)


async def replay_native(url: str, source: Path, tail_seconds: float, vad_model: Path, *,
                        commit_silence_ms: int = 512, record_generation_errors: bool = False,
                        record_transport_errors: bool = False):
    """Feed ordered 20 ms frames while recording the client's simulated playout."""
    pcm = subprocess.check_output([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(source),
        "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1",
    ])
    frame_bytes = INPUT_FRAME_BYTES
    pcm += bytes((-len(pcm) % frame_bytes) + round(tail_seconds * 50) * frame_bytes)
    boundaries = SophonVoiceBoundaries(SileroSpeechProbability(vad_model), commit_silence_ms=commit_silence_ms)
    output = bytearray()
    events = []
    staged = asyncio.Queue(maxsize=1)
    committed = None
    last_generation = 0
    next_sequence = 0
    fence = 0
    playback = None
    playback_eligible = False
    transport_error = False

    async with open_native_session(url) as (socket, ready):
        if ready["input"]["frame_samples"] * 2 != frame_bytes or ready["output"]["sample_rate_hz"] != SAMPLE_RATE:
            raise RuntimeError("native duplex session changed the audio format")
        clock = time.monotonic()
        if trace_id := ready.get("turn_timing_trace_id"):
            events.append({"type": "client.trace_session", "session": trace_id, "time_s": 0.0})

        async def send(kind, **fields):
            await socket.send(json.dumps({"type": kind, **fields}))

        async def acknowledge(generation, playback_end):
            await asyncio.sleep(max(0, playback_end - time.monotonic()))
            if playback_eligible and generation == committed and generation > fence:
                await send("playback.finished", generation=generation)

        async def receive():
            nonlocal committed, fence, last_generation, next_sequence, playback, playback_eligible
            nonlocal transport_error
            async for message in socket:
                elapsed = time.monotonic() - clock
                if isinstance(message, bytes):
                    generation, sequence = OUTPUT_HEADER.unpack_from(message)
                    samples = message[OUTPUT_HEADER.size:]
                    if generation != committed or generation <= fence or not samples or len(samples) % 2:
                        raise RuntimeError("invalid or uncommitted native duplex PCM")
                    if generation != last_generation:
                        last_generation, next_sequence = generation, 0
                    if sequence != next_sequence:
                        raise RuntimeError("native duplex output sequence gap")
                    next_sequence += 1
                    cursor = 2 * round(elapsed * SAMPLE_RATE)
                    if cursor > len(output):
                        output.extend(bytes(cursor - len(output)))
                    output.extend(samples)
                    events.append({"type": "audio_chunk", "time_s": elapsed, "samples": len(samples) // 2,
                                   "generation": generation})
                    continue
                event = json.loads(message)
                kind = event["type"]
                generation = event.get("generation")
                if kind in {"error", "input.rejected"}:
                    code = event.get("code") if kind == "error" else event.get("reason")
                    if not record_transport_errors:
                        raise RuntimeError(f"native duplex worker reported {kind}: {code}")
                    transport_error = True
                    events.append({"type": kind, "time_s": elapsed, "generation": generation, "code": code})
                    return
                if kind == "input.staged":
                    staged.put_nowait(event)
                elif kind == "input.committed":
                    committed = generation
                    playback_eligible = True
                elif kind == "response.cancel":
                    fence = max(fence, generation)
                    kind = "response.cancelled"
                    if playback is not None:
                        playback.cancel()
                    if generation == last_generation:
                        del output[2 * round(elapsed * SAMPLE_RATE):]
                elif kind == "response.done":
                    status = event["status"]
                    if status not in {"ok", "error", "cancelled"}:
                        raise RuntimeError("unexpected native duplex response status")
                    if status == "error" and not record_generation_errors:
                        raise RuntimeError("native duplex generation failed")
                    if status == "ok" and playback_eligible:
                        end = clock + len(output) / (2 * SAMPLE_RATE)
                        playback = asyncio.create_task(acknowledge(generation, end))
                record = {"type": kind, "time_s": elapsed, "generation": generation}
                if kind in {"response.tool.call", "tool.result", "response.text.final"}:
                    record.update(event)
                elif kind == "response.done":
                    record["status"] = status
                events.append(record)

        async def feed():
            nonlocal playback_eligible
            generation = None
            for seq, offset in enumerate(range(0, len(pcm), frame_bytes)):
                frame = pcm[offset:offset + frame_bytes]
                await socket.send(INPUT_HEADER.pack(seq) + frame)
                for boundary in boundaries.feed(seq, frame):
                    if boundary.kind in {"speech_started", "speech_resumed"}:
                        generation = None
                        playback_eligible = False
                        events.append({"type": "input_audio_buffer.speech_started", "time_s": time.monotonic() - clock})
                        await send("input.speech_started")
                    elif boundary.kind == "draft":
                        events.append({"type": "input_audio_buffer.speech_stopped", "time_s": time.monotonic() - clock,
                                       "through_seq": boundary.through_seq})
                        await send("input.speech_stopped", through_seq=boundary.through_seq)
                        reply = await asyncio.wait_for(staged.get(), timeout=3)
                        if reply["through_seq"] != boundary.through_seq:
                            raise RuntimeError("native duplex staged the wrong input boundary")
                        generation = reply["generation"]
                    elif generation is not None:
                        await send("input.commit", generation=generation)
                await asyncio.sleep(max(0, clock + (seq + 1) * 0.02 - time.monotonic()))

        sender = asyncio.create_task(feed())
        reader = asyncio.create_task(receive())
        try:
            done, _ = await asyncio.wait((sender, reader), return_when=asyncio.FIRST_COMPLETED)
            if reader in done:
                reader.result()
                if not transport_error:
                    raise RuntimeError("native duplex worker closed before capture completed")
            if not transport_error:
                sender.result()
        finally:
            reader.cancel()
            sender.cancel()
            if playback is not None:
                playback.cancel()
            await asyncio.gather(*(task for task in (reader, sender, playback) if task is not None), return_exceptions=True)
    return bytes(output), SAMPLE_RATE, events
