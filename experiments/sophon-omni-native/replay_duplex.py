"""Replay local audio in real time and save aligned input/output tracks."""

from __future__ import annotations

import argparse
import asyncio
import base64
import hashlib
import json
import subprocess
import tempfile
import time
import wave
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from urllib.parse import urlsplit

import websockets

AUDIO_EVENTS = {"response.output_audio.delta", "response.audio.delta"}


async def replay(url: str, source: Path, trailing_seconds: float, *, tools=None,
                 language: str = "en", observe=None):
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
        session = {
            "modalities": ["text", "audio"], "input_audio_format": "pcm_f32le",
            "output_audio_format": "pcm16", "turn_detection": {"type": "server_vad"},
            "voice": "chelsie", "extra_body": {"auto_response": True, "language": language},
        }
        if tools is not None:
            session["instructions"] = tools.instructions
            session["extra_body"].update(tools.session_parameters)
        await client.send(json.dumps({"type": "session.update", "session": session}))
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
                if tools is not None:
                    tools.observe(event, elapsed)
                if observe is not None and kind not in AUDIO_EVENTS:
                    observe(event, elapsed)
                if kind in AUDIO_EVENTS:
                    samples = base64.b64decode(event["delta"], validate=True)
                    if len(samples) % 2:
                        raise RuntimeError("odd PCM byte count")
                    cursor = 2 * round(elapsed * sample_rate)
                    if cursor > len(output):
                        output.extend(b"\0" * (cursor - len(output)))
                    chunk = {"type": "audio_chunk", "time_s": elapsed, "samples": len(samples) // 2}
                    if observe is not None:
                        chunk.update(response_id=event.get("response_id"), output_start_sample=len(output) // 2)
                    output.extend(samples)
                    events.append(chunk)
                else:
                    events.append({"type": kind, "time_s": elapsed})
                    if kind == "response.cancelled":
                        del output[2 * round(elapsed * sample_rate):]
                    if kind == "error":
                        raise RuntimeError("realtime worker reported an error")

        reader = asyncio.create_task(read_output())
        bridge = asyncio.create_task(tools.poll(clock)) if tools is not None else None
        try:
            silence = b"\0" * input_chunk
            for index in range(len(pcm) // input_chunk + round(trailing_seconds * 50)):
                if bridge is not None and bridge.done():
                    bridge.result()
                    raise RuntimeError("tool bridge finished before capture completed")
                if reader.done():
                    reader.result()
                    raise RuntimeError("realtime worker closed during input")
                chunk = pcm[index * input_chunk : (index + 1) * input_chunk] or silence
                await client.send(json.dumps({
                    "type": "input_audio_buffer.append", "audio": base64.b64encode(chunk).decode(),
                    "format": "pcm_f32le", "sample_rate_hz": 16000,
                }))
                await asyncio.sleep(max(0, clock + (index + 1) * 0.02 - time.monotonic()))
            if reader.done():
                reader.result()
                raise RuntimeError("realtime worker closed before capture completed")
            if bridge is not None and bridge.done():
                bridge.result()
                raise RuntimeError("tool bridge finished before capture completed")
        finally:
            reader.cancel()
            if bridge is not None:
                bridge.cancel()
                await asyncio.gather(reader, bridge, return_exceptions=True)
            else:
                await asyncio.gather(reader, return_exceptions=True)
    return bytes(output), sample_rate, events


def replay_batch(args, cases: list[int]) -> None:
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (args.out / "replay.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        for case in cases:
            source = args.subset / str(case) / "input.wav"
            folder = args.out / str(case)
            audio = source.read_bytes()
            identity = {
                "input_sha256": hashlib.sha256(audio).hexdigest(),
                "runtime_id": args.runtime_id, "trailing_seconds": args.trailing_seconds,
                "endpoint": args.realtime,
            }
            if args.native_vad_model is not None:
                identity["native_vad_sha256"] = hashlib.sha256(args.native_vad_model.read_bytes()).hexdigest()
                if args.native_commit_silence_ms is not None:
                    identity["native_commit_silence_ms"] = args.native_commit_silence_ms
            if folder.exists():
                if not args.resume:
                    raise FileExistsError(folder)
                previous = json.loads((folder / "replay.json").read_text())
                if not all(previous.get(key) == value for key, value in identity.items()):
                    raise ValueError(f"case {case} has a different frozen input or runtime")
                for name, key in (("input.wav", "input_sha256"), ("output.wav", "output_sha256")):
                    if hashlib.sha256((folder / name).read_bytes()).hexdigest() != previous[key]:
                        raise ValueError(f"case {case} has a corrupted {name}")
                continue
            try:
                if args.native_vad_model is None:
                    capture = replay(args.realtime, source, args.trailing_seconds)
                else:
                    from replay_native_duplex import replay_native

                    options = ({} if args.native_commit_silence_ms is None
                               else {"commit_silence_ms": args.native_commit_silence_ms})
                    capture = replay_native(
                        args.realtime, source, args.trailing_seconds, args.native_vad_model,
                        record_generation_errors=args.retain_native_failures,
                        record_transport_errors=args.retain_native_failures, **options,
                    )
                pcm, rate, events = asyncio.run(capture)
            except Exception as exc:
                with (args.out / "failures.jsonl").open("a", encoding="utf-8") as errors:
                    errors.write(json.dumps({"case": case, **identity, "error_type": type(exc).__name__}) + "\n")
                raise
            with tempfile.TemporaryDirectory(prefix=f".{case}-", dir=args.out) as tmp:
                stage = Path(tmp) / "capture"
                stage.mkdir(mode=0o700)
                (stage / "input.wav").write_bytes(audio)
                with wave.open(str(stage / "output.wav"), "wb") as dest:
                    dest.setparams((1, 2, rate, 0, "NONE", ""))
                    dest.writeframes(pcm)
                (stage / "replay.json").write_text(json.dumps({
                    **identity, "output_sha256": hashlib.sha256((stage / "output.wav").read_bytes()).hexdigest(),
                    "clock": "client receipt and simulated PCM queue", "sample_rate": rate, "events": events,
                }, indent=2) + "\n")
                stage.rename(folder)
            print(f"case {case}: {sum(event.get('samples', 0) for event in events)} output samples", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--realtime", required=True)
    parser.add_argument("--subset", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--case", type=int, action="append")
    selection.add_argument("--all", action="store_true")
    parser.add_argument("--trailing-seconds", type=float, default=5)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runtime-id", help="Pinned model and runtime identifier for saved receipts")
    parser.add_argument("--native-vad-model", type=Path, help="Pinned Silero model for the native acoustic transport")
    parser.add_argument("--native-commit-silence-ms", type=int, help="Silence before committing a native draft")
    parser.add_argument("--retain-native-failures", action="store_true", help="Save partial PCM and explicit native worker errors")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    endpoint = urlsplit(args.realtime)
    if endpoint.scheme != "ws" or endpoint.hostname not in {"127.0.0.1", "::1", "localhost"}:
        parser.error("replay requires a local realtime worker")
    cases = sorted(
        int(path.parent.name) for path in args.subset.glob("*/input.wav") if path.parent.name.isdecimal()
    ) if args.all else args.case
    if not 0 < args.trailing_seconds <= 30 or not cases or any(case < 1 for case in cases):
        parser.error("invalid capture tail or clip identifier")
    if (args.all or args.resume or args.native_vad_model is not None) and not args.runtime_id:
        parser.error("batch, native and resume runs require a pinned --runtime-id")
    if args.native_commit_silence_ms is not None and (
        args.native_vad_model is None or args.native_commit_silence_ms <= 192
    ):
        parser.error("native commit silence requires a native VAD and must exceed the 192 ms draft threshold")
    if args.retain_native_failures and args.native_vad_model is None:
        parser.error("recording native failures requires a native acoustic worker")
    replay_batch(args, cases)


if __name__ == "__main__":
    main()
