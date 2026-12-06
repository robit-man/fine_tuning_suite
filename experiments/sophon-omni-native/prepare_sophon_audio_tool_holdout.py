"""Freeze synthetic spoken and nonverbal circuit checks for the 4B tool controls."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import struct
import subprocess
import wave
from pathlib import Path

from training_suite.sophon_speech import SophonSpeech, render_sophon_pcm16

SAMPLE_RATE = 16_000
WEATHER = "For weather requests, use get_weather. Give the forecast from the tool result."
CALCULATOR = "Use multiply for multiplication requests. Give the product from the tool result in digits."
ALARM = "If the audio contains two clear beeps and no speech, call check_alarm with pattern double_beep. Give the status from the tool result. If the audio is silent, say 'Please repeat that.'"


def tool(name: str, description: str, args: dict[str, str]) -> dict:
    return {
        "type": "function", "name": name, "description": description,
        "parameters": {
            "type": "object", "properties": {arg: {"type": kind} for arg, kind in args.items()},
            "required": list(args), "additionalProperties": False,
        },
    }


GET_WEATHER = tool("get_weather", "Look up the weather forecast for the specified city.", {"city": "string"})
MULTIPLY = tool("multiply", "Return the product of two integers.", {"left": "integer", "right": "integer"})
CHECK_ALARM = tool("check_alarm", "Look up the status of an audible alarm pattern.", {"pattern": "string"})


CASES = (
    ("seattle_weather", "What is the weather like in Seattle today?", "en-us", WEATHER, [GET_WEATHER, MULTIPLY],
     "get_weather", {"city": "Seattle"}, {"city": "Seattle", "forecast": "heavy rain"}, ["heavy rain"]),
    ("integer_arguments", "Could you multiply nineteen by seven for me?", "en-gb", CALCULATOR, [GET_WEATHER, MULTIPLY],
     "multiply", {"left": 19, "right": 7}, {"product": 133}, ["133"]),
    ("double_beep", None, None, ALARM, [CHECK_ALARM],
     "check_alarm", {"pattern": "double_beep"}, {"status": "calibration mode"}, ["calibration mode"]),
    ("silent_abstention", None, None, ALARM, [CHECK_ALARM],
     None, None, None, ["repeat"]),
    ("no_tool_dialogue", "What color is a clear daytime sky?", "en-us", WEATHER, [GET_WEATHER, MULTIPLY],
     None, None, None, ["blue"]),
)


def talker_fixture_pcm(worker: SophonSpeech, text: str) -> bytes:
    return render_sophon_pcm16(worker, text, "en", sample_rate=SAMPLE_RATE)


def speech_workers(primary: str, alternate: str | None) -> dict[str, SophonSpeech]:
    return {"en-us": SophonSpeech(primary), "en-gb": SophonSpeech(alternate or primary)}


def audio_fixture(case: str, text: str | None, voice: str | None, *, workers: dict[str, SophonSpeech]) -> bytes:
    if text is not None:
        return talker_fixture_pcm(workers[voice], text)

    samples = [0] * (2 * SAMPLE_RATE)
    if case == "double_beep":
        duration = SAMPLE_RATE // 4
        ramp = SAMPLE_RATE // 100
        for start in (SAMPLE_RATE // 4, SAMPLE_RATE):
            for index in range(duration):
                envelope = min(1, index / ramp, (duration - 1 - index) / ramp)
                samples[start + index] = round(8_000 * envelope * math.sin(2 * math.pi * 880 * index / SAMPLE_RATE))
    return struct.pack(f"<{len(samples)}h", *samples)


def write_bytes(path: Path, value: bytes) -> str:
    with path.open("xb") as stream:
        stream.write(value)
    return hashlib.sha256(value).hexdigest()


def write_json(path: Path, content: dict) -> str:
    return write_bytes(path, (json.dumps(content, ensure_ascii=False, indent=2) + "\n").encode())


def prepare(out: Path, workers: dict[str, SophonSpeech]) -> None:
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows = []
    for case, text, voice, instructions, tools, name, arguments, result, phrases in CASES:
        samples = audio_fixture(case, text, voice, workers=workers)
        data = io.BytesIO()
        with wave.open(data, "wb") as stream:
            stream.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
            stream.writeframes(samples)
        scenario = {
            "instructions": instructions, "tools": tools, "expected_name": name,
            "expected_arguments": arguments, "result": result, "required_phrases": phrases,
        }
        audio_file, scenario_file = f"{case}.wav", f"{case}.json"
        rows.append({
            "id": case, "source": "synthetic", "spoken_request": text,
            "speech_worker": workers[voice].url if voice else None,
            "audio_file": audio_file, "audio_sha256": write_bytes(out / audio_file, data.getvalue()),
            "scenario_file": scenario_file, "scenario_sha256": write_json(out / scenario_file, scenario),
        })
    write_json(out / "manifest.json", {
        "schema": "robit.sophon-audio-tool-holdout.v1", "sample_rate_hz": SAMPLE_RATE,
        "speech_engine": "Sophon Talker",
        "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
        "rows": rows,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--speech-worker-url", required=True)
    parser.add_argument("--alternate-speech-worker-url")
    args = parser.parse_args()
    prepare(args.out, speech_workers(args.speech_worker_url, args.alternate_speech_worker_url))


if __name__ == "__main__":
    main()
