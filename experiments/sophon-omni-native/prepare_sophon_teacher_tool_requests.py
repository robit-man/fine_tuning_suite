"""Freeze synthetic read-only requests for live Sophon 32B behavior capture."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import wave
from pathlib import Path

from prepare_sophon_audio_tool_holdout import SAMPLE_RATE, audio_fixture, speech_workers, tool, write_bytes, write_json


WEATHER = tool("get_weather", "Get tomorrow's weather forecast for the specified city.", {"city": "string"})
LIBRARY = tool("get_library_hours", "Get today's opening hours for the specified public library.", {"branch": "string"})
TRANSIT = tool("get_route_status", "Get today's status for the named transit line.", {"route": "string"})
PACKAGE = tool("track_package", "Find the delivery status of a package by its tracking code.", {"code": "string"})
TOOLS = [WEATHER, LIBRARY, TRANSIT, PACKAGE]
PROMPT = (
    "You are a concise phone assistant. For weather, library hours, transit status, or package tracking, "
    "call the appropriate tool using the value the caller actually spoke. You may acknowledge the request "
    "while waiting. After the tool returns, answer in one short sentence using the result."
)
CASES = (
    ("oslo_forecast", "What is tomorrow's weather in Oslo?", "en-gb", WEATHER, "Oslo", {"forecast": "light snow"}),
    ("tokyo_forecast", "Will it be sunny in Tokyo tomorrow?", "en-us", WEATHER, "Tokyo", {"forecast": "steady rain"}),
    ("madrid_forecast", "Can you check the forecast for Madrid tomorrow?", "en-gb", WEATHER, "Madrid", {"forecast": "clear skies"}),
    ("riverdale_library", "When does the Riverdale library open today?", "en-us", LIBRARY, "Riverdale", {"opens": "10 a.m."}),
    ("oakwood_library", "Could you check today's opening hours for the Oakwood library?", "en-gb", LIBRARY, "Oakwood", {"opens": "9 a.m.", "closes": "6 p.m."}),
    ("fairview_library", "Is the Fairview library open today?", "en-us", LIBRARY, "Fairview", {"status": "closed for maintenance"}),
    ("yellow_route", "Is the yellow transit line running today?", "en-gb", TRANSIT, "yellow", {"status": "running on schedule"}),
    ("purple_route", "How is the purple line running today?", "en-us", TRANSIT, "purple", {"status": "twenty minute delays"}),
    ("silver_route", "Any service interruptions on the silver line today?", "en-gb", TRANSIT, "silver", {"status": "suspended today"}),
    ("orbit_package", "Can you track a package with the code Orbit?", "en-us", PACKAGE, "orbit", {"status": "out for delivery"}),
    ("cedar_package", "What is the delivery status for tracking code Cedar?", "en-gb", PACKAGE, "cedar", {"status": "delivered at noon"}),
    ("juniper_package", "Where is the package with tracking code Juniper?", "en-us", PACKAGE, "juniper", {"status": "awaiting pickup"}),
)


def prepare(out: Path, held_out: Path, workers: dict) -> dict:
    holdout = json.loads(held_out.read_text())
    if holdout["schema"] != "robit.sophon-audio-tool-holdout.v1":
        raise ValueError("expected the pinned holdout fixture manifest")
    excluded = {row["audio_sha256"] for row in holdout["rows"]}
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows = []
    for case, request, voice, definition, argument, result in CASES:
        samples = audio_fixture(case, request, voice, workers=workers)
        data = io.BytesIO()
        with wave.open(data, "wb") as stream:
            stream.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
            stream.writeframes(samples)
        audio_name, scenario_name = f"{case}.wav", f"{case}.json"
        audio_sha = write_bytes(out / audio_name, data.getvalue())
        if audio_sha in excluded:
            raise ValueError("synthetic training recording duplicates a holdout or training source")
        excluded.add(audio_sha)
        argument_name, = definition["parameters"]["required"]
        scenario = {
            "instructions": PROMPT, "tools": TOOLS, "expected_name": definition["name"],
            "expected_arguments": {argument_name: argument}, "result": result,
        }
        rows.append({
            "id": case, "split": "train", "language": "en", "transcript": request,
            "tool_policy": "read_only", "speech_worker": workers[voice].url, "audio_path": audio_name,
            "audio_sha256": audio_sha, "scenario_path": scenario_name,
            "scenario_sha256": write_json(out / scenario_name, scenario),
            "status": "awaiting_verified_live_teacher_capture",
        })
    manifest = {
        "schema": "robit.sophon-synthetic-teacher-requests.v1", "sample_rate_hz": SAMPLE_RATE,
        "holdout_manifest_sha256": hashlib.sha256(held_out.read_bytes()).hexdigest(),
        "speech_engine": "Sophon Talker",
        "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
        "rows": rows,
    }
    write_json(out / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--holdout-manifest", required=True, type=Path)
    parser.add_argument("--speech-worker-url", required=True)
    parser.add_argument("--alternate-speech-worker-url")
    args = parser.parse_args()
    workers = speech_workers(args.speech_worker_url, args.alternate_speech_worker_url)
    print(json.dumps({"source_groups": len(prepare(args.out, args.holdout_manifest, workers)["rows"])}))


if __name__ == "__main__":
    main()
