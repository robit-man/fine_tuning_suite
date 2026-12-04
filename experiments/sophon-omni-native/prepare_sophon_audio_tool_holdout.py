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


def audio_fixture(case: str, text: str | None, voice: str | None) -> bytes:
    if text is not None:
        generated = subprocess.check_output(["espeak-ng", "--stdout", "-s", "150", "-v", voice, text])
        return subprocess.check_output([
            "ffmpeg", "-nostdin", "-loglevel", "error", "-i", "pipe:0",
            "-ar", str(SAMPLE_RATE), "-ac", "1", "-f", "s16le", "pipe:1",
        ], input=generated)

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


def prepare(out: Path) -> None:
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows = []
    for case, text, voice, instructions, tools, name, arguments, result, phrases in CASES:
        samples = audio_fixture(case, text, voice)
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
            "id": case, "source": "synthetic", "spoken_request": text, "espeak_voice": voice,
            "audio_file": audio_file, "audio_sha256": write_bytes(out / audio_file, data.getvalue()),
            "scenario_file": scenario_file, "scenario_sha256": write_json(out / scenario_file, scenario),
        })
    write_json(out / "manifest.json", {
        "schema": "robit.sophon-audio-tool-holdout.v1", "sample_rate_hz": SAMPLE_RATE,
        "espeak": subprocess.check_output(["espeak-ng", "--version"], text=True).splitlines()[0],
        "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
        "rows": rows,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    prepare(parser.parse_args().out)


if __name__ == "__main__":
    main()
