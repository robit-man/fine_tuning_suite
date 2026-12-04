"""Replay frozen synthetic controls through two already-running Omni adapters."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import struct
import time
import wave
import zlib
from pathlib import Path

import httpx


def encoded(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def green_image() -> str:
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    size = 96
    rows = (b"\0" + b"\0\xff\0" * size) * size
    return encoded(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def cases(audio: bytes, video: bytes):
    tool = {
        "type": "function",
        "function": {
            "name": "get_temperature",
            "description": "Reads the temperature in a city.",
            "parameters": {
                "type": "object", "required": ["city"], "additionalProperties": False,
                "properties": {"city": {"type": "string"}},
            },
        },
    }
    tool_request = {
        "role": "user",
        "content": "Use the get_temperature tool to check the temperature in Seattle.",
    }
    yield "text", [{"role": "user", "content": "Reply exactly: The lantern is beside the blue door."}], {}
    yield "image", [{
        "role": "user", "content": "Name the color in one word.", "images": [green_image()],
    }], {}
    yield "audio", [{
        "role": "user", "content": "Transcribe the speech.",
        "audios": [{"data": encoded(audio), "mime_type": "audio/wav"}],
    }], {"omni": {"schema": "robit.ollama.omni-adapter.v1", "task": "transcribe"}}
    yield "video", [{
        "role": "user", "content": "State the colors you see in chronological order.",
        "videos": [{
            "data": encoded(video), "mime_type": "video/mp4",
            "sampling": {"fps": 2, "max_frames": 4, "include_audio": False},
        }],
    }], {"omni": {"schema": "robit.ollama.omni-adapter.v1", "task": "describe"}}
    yield "tool_call", [tool_request], {"tools": [tool]}
    yield "tool_result", [
        tool_request,
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "id": "call_temperature_fixture",
             "function": {"name": "get_temperature", "arguments": {"city": "Seattle"}}},
        ]},
        {"role": "tool", "tool_name": "get_temperature", "name": "get_temperature",
         "tool_call_id": "call_temperature_fixture", "content": '{"temperature_c": 17}'},
        {"role": "user", "content": "Summarize the returned temperature in one sentence."},
    ], {"tools": [tool]}


def request(client: httpx.Client, url: str, payload: dict) -> dict:
    started = time.monotonic()
    with client.stream("POST", f"{url}/api/chat/stream", json=payload) as response:
        if response.is_error:
            return {"error": response.read().decode(errors="replace")[:500], "http": response.status_code}
        first_pcm_ms = None
        result = None
        for line in response.iter_lines():
            event = json.loads(line)
            if event.get("type") == "error":
                return {"error": event}
            if event.get("type") == "audio_delta" and first_pcm_ms is None:
                first_pcm_ms = round((time.monotonic() - started) * 1000, 3)
            if event.get("type") == "final":
                result = event.get("response")
    if not isinstance(result, dict):
        return {"error": "missing final adapter response"}
    message = result["message"]
    calls = [call.get("function", {}) for call in message.get("tool_calls") or []]
    calls = [{k: f[k] for k in ("name", "arguments")} for f in calls]
    output = {
        "text": message.get("content", ""), "calls": calls,
        "audio_synthesized": bool(message.get("audio")),
        "first_pcm_ms": first_pcm_ms,
        "route": result.get("adapter", {}).get("route"),
        "observation": result.get("adapter", {}).get("observation"),
    }
    audio = message.get("audio")
    if audio:
        raw = base64.b64decode(audio["data"], validate=True)
        with wave.open(io.BytesIO(raw), "rb") as wav:
            output["wav_preset"] = [wav.getframerate(), wav.getnchannels(), wav.getsampwidth()]
            output["audio_seconds"] = wav.getnframes() / wav.getframerate()
        output["wav_sha256"] = hashlib.sha256(raw).hexdigest()
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--model", default="robit/inkling-2-mini-omni:iq4-xs")
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    audio, video = args.audio.read_bytes(), args.video.read_bytes()
    report = {"fixture_hashes": {
        "audio": hashlib.sha256(audio).hexdigest(),
        "video": hashlib.sha256(video).hexdigest(),
        "image": hashlib.sha256(base64.b64decode(green_image())).hexdigest(),
    }, "model": args.model, "cases": {}}
    with httpx.Client(timeout=90, trust_env=False) as client:
        for name, messages, options in cases(audio, video):
            payload = {
                "model": args.model, "messages": messages, "stream": True,
                "think": False, "options": {"temperature": 0, "seed": 42, "num_predict": 96, "num_ctx": 4096},
                "response_modalities": ["text", "audio"], "speech_mode": "always",
                **options,
            }
            old = request(client, args.baseline, payload)
            new = request(client, args.candidate, payload)
            both_valid = all(
                "error" not in output
                and (
                    bool(output["calls"]) and not output["audio_synthesized"]
                    if name == "tool_call" else bool(output["text"] and output["audio_synthesized"])
                )
                for output in (old, new)
            )
            same = both_valid and all(
                old[key] == new[key] for key in ("text", "calls", "observation", "route")
            )
            row = {"original": old, "candidate": new, "matched": same}
            report["cases"][name] = row
            print(json.dumps({name: row}, ensure_ascii=False), flush=True)
            args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    if not all(row["matched"] for row in report["cases"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
