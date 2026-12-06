"""Capture matched causal-prefix audio replays on a pinned live Sophon runtime."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
import sys
import tempfile
import wave
from pathlib import Path

from websockets.exceptions import WebSocketException

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sophon-omni-native"))
from replay_duplex import replay

RATE = 16_000


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_audio(root, source):
    path = (root / source["path"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"fixture outside audio root: {path}")
    data = path.read_bytes()
    if sha256(data) != source["sha256"]:
        raise ValueError(f"fixture digest mismatch: {path}")
    return subprocess.check_output(
        ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0", "-ac", "1",
         "-ar", str(RATE), "-f", "s16le", "pipe:1"], input=data,
    )


def write_wav(path, pcm, rate):
    with wave.open(str(path), "wb") as output:
        output.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        output.writeframes(pcm)


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def fixture_folder(root, name):
    if not name or name in (".", "..") or Path(name).name != name:
        raise ValueError(f"invalid fixture name: {name!r}")
    return root / name


def response_windows(controls, chunks):
    windows = {}
    for row in controls:
        event = row["event"]
        if event["type"] not in {"response.created", "response.done"}:
            continue
        response = event["response"]
        window = windows.setdefault(response["id"], {})
        if event["type"] == "response.created":
            window["created_s"] = row["time_s"]
        else:
            window.update(done_s=row["time_s"], status=response["status"])
    for chunk in chunks:
        response_id = chunk["response_id"]
        if response_id is None:
            continue
        window = windows.setdefault(response_id, {})
        window.setdefault("first_pcm_chunk_s", chunk["time_s"])
        window["last_pcm_chunk_s"] = chunk["time_s"]
        window["pcm_chunks"] = window.get("pcm_chunks", 0) + 1
    return windows


async def capture(args):
    raw_plan = args.fixtures.read_bytes()
    plan = json.loads(raw_plan)
    args.out.mkdir(mode=0o700)
    (args.out / "fixtures.json").write_bytes(raw_plan)
    summary = {
        "runtime_id": args.runtime_id,
        "fixtures_sha256": sha256(raw_plan),
        "scope": "paced WebSocket audio with the stock bundled voice",
        "captures": [],
    }
    for pair in plan["groups"]:
        prefix = read_audio(args.audio_root, pair["prefix"])
        if not prefix:
            raise ValueError(f"empty shared prefix: {pair['id']}")
        group = fixture_folder(args.out, pair["id"])
        group.mkdir()
        for variant in pair["variants"]:
            target = fixture_folder(group, variant["id"])
            pcm = prefix
            for segment in variant.get("extension", []):
                if "silence_ms" in segment:
                    ms = segment["silence_ms"]
                    if not isinstance(ms, int) or not 0 <= ms <= 10_000:
                        raise ValueError(f"invalid fixture silence: {ms!r}")
                    pcm += bytes(2 * RATE * ms // 1000)
                else:
                    pcm += read_audio(args.audio_root, segment)
            row = {
                "group": pair["id"], "variant": variant["id"],
                "prefix_pcm_sha256": sha256(prefix), "prefix_samples": len(prefix) // 2,
                "input_samples": len(pcm) // 2,
            }
            with tempfile.TemporaryDirectory(dir=group) as temp:
                staging = Path(temp) / "capture"
                staging.mkdir()
                source = staging / "input.wav"
                write_wav(source, pcm, RATE)
                row["input_sha256"] = sha256(source.read_bytes())
                controls = []

                def observe(event, elapsed):
                    controls.append({"time_s": elapsed, "event": event})

                with args.server_log.open("rb") as log:
                    log.seek(0, 2)
                    try:
                        output, rate, events = await replay(
                            args.realtime, source, args.trailing_seconds,
                            language=pair["language"], observe=observe,
                        )
                        write_wav(staging / "output.wav", output, rate)
                        chunks = [event for event in events if event["type"] == "audio_chunk"]
                        row.update(
                            status="captured", output_pcm_sha256=sha256(output),
                            output_sample_rate=rate, output_audio_chunks=len(chunks),
                            first_pcm_chunk_s=chunks[0]["time_s"] if chunks else None,
                            response_windows=response_windows(controls, chunks),
                        )
                        write_json(staging / "timeline.json", events)
                    except (RuntimeError, OSError, WebSocketException) as error:
                        row.update(status="failed", error=f"{type(error).__name__}: {error}")
                    (staging / "worker.log").write_bytes(log.read())
                write_json(staging / "control-events.json", controls)
                write_json(staging / "capture.json", row)
                staging.rename(target)
            summary["captures"].append(row)
            write_json(args.out / "summary.json", summary)
            print(json.dumps(row), flush=True)
    return int(any(row["status"] == "failed" for row in summary["captures"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--realtime", required=True)
    parser.add_argument("--runtime-id", required=True)
    parser.add_argument("--server-log", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--audio-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--trailing-seconds", type=float, default=8)
    args = parser.parse_args()
    if not 0 < args.trailing_seconds <= 60:
        parser.error("--trailing-seconds must be in (0, 60]")
    args.audio_root = args.audio_root.resolve(strict=True)
    raise SystemExit(asyncio.run(capture(args)))


if __name__ == "__main__":
    main()
