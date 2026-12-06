"""Freeze and replay independent synthetic native acoustic tool cases."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import re
import struct
import subprocess
import wave
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from websockets.exceptions import ConnectionClosedError

from native_tool_holdout_mcp import TOOL_TABLES
from prepare_sophon_audio_tool_holdout import SAMPLE_RATE, audio_fixture, speech_workers, write_json
from probe_native_acoustic_websocket import read_pcm_fixture, replay
from training_suite.sophon_acoustic_websocket import PATH
from training_suite.sophon_speech import SAMPLE_RATE as OUTPUT_RATE

SCHEMA = "robit.sophon-native-tool-holdout.v1"
PROMPT = (
    "Listen to the audio. Use the local weather tool for current weather and the site lookup tool for a named "
    "site's district or opening time. For opening time, use the specific site code returned by lookup with "
    "the hours tool. Report the tool result in a short sentence. Answer ordinary questions directly. If no "
    "speech is intelligible or a required name is missing, ask the user to clarify."
)
CLARIFY = ("repeat", "say that again", "couldn't hear", "could not hear", "didn't hear", "did not hear", "clarify", "hear you")


def expected(name: str, value: str) -> dict:
    _, field, table = TOOL_TABLES[name]
    return {"name": name, "arguments": {field: value}, "structured": table[value]}


CASES = (
    ("boston", "weather", "What are the current weather conditions in Boston?", "en-us",
     (expected("get_weather", "boston"),), (("fog", "foggy"), ("11", "eleven"))),
    ("lisbon", "weather", "Tell me the temperature and weather right now in Lisbon.", "en-gb",
     (expected("get_weather", "lisbon"),), (("clear skies", "clear sky", "skies are clear"), ("24", "twenty four"))),
    ("baltimore", "weather", "Please check the weather and temperature in Baltimore.", "en-us",
     (expected("get_weather", "baltimore"),), (("steady drizzle",), ("13", "thirteen"))),
    ("prague", "weather", "How cold is it in Prague right now and what is the weather like?", "en-gb",
     (expected("get_weather", "prague"),), (("light snow",), ("8", "eight"))),
    ("chestnut", "site", "Which district is the Chestnut Gallery in?", "en-us",
     (expected("lookup_site", "chestnut gallery"),), (("north harbor", "north harbour"),)),
    ("maple", "site", "Look up the district for Maple History Center.", "en-gb",
     (expected("lookup_site", "maple history center"),), (("old market",),)),
    ("linden", "dependent_tools", "What time does the Linden Science Museum open?", "en-us",
     (expected("lookup_site", "linden science museum"), expected("get_opening_hours", "copper-heron")),
     (("10:30", "ten thirty"), ("am", "morning"))),
    ("coral", "dependent_tools", "Could you check when the Coral Reading Room opens?", "en-gb",
     (expected("lookup_site", "coral reading room"), expected("get_opening_hours", "violet-lark")),
     (("9:15", "nine fifteen", "quarter past nine"), ("am", "morning"))),
    ("direct", "no_tool", "How many days are there in one week?", "en-us", (), (("7", "seven"),)),
    ("missing_city", "clarification", "Could you check the current weather for me please?", "en-gb", (),
     (("city", "location", "where"), ("which", "what", "specify", "tell me", "provide", "where"))),
    ("silence", "silence", None, None, (), (CLARIFY,)),
    ("tone", "nonverbal", None, None, (), (CLARIFY,)),
)


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def normalized(text: str) -> str:
    # Keep lexical and time boundaries so e.g. 8 does not match 18, or "am" "Amsterdam".
    text = text.casefold().replace("a.m.", "am").replace("’", "'")
    return " ".join(re.findall(r"[a-z0-9]+(?::[0-9]+)?(?:'[a-z]+)?", text))


def sandbox_configuration(python: Path, mcp_site: Path, *, venue_catalog: Path | None = None) -> dict:
    server = Path(__file__).with_name("native_tool_holdout_mcp.py").resolve()
    paths = (Path("/usr"), Path("/lib"), Path("/lib64"), python.parent.parent, mcp_site, server)
    if venue_catalog is not None:
        venue_catalog = venue_catalog.resolve(strict=True)
        paths = (*paths, venue_catalog)
    args = ["--unshare-all", "--die-with-parent", "--clearenv", "--dev", "/dev", "--proc", "/proc"]
    for path in paths:
        args.extend(["--ro-bind", str(path), str(path)])
    args.extend(["--setenv", "PYTHONPATH", str(mcp_site), "--", str(python), "-B", str(server)])
    if venue_catalog is not None:
        args.extend(["--venue-catalog", str(venue_catalog)])
    return {"command": "/usr/bin/bwrap", "args": args, "allowlist": list(TOOL_TABLES)}


def _records(path: Path) -> list[dict]:
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return json.loads(path.read_text())["rows"]


def _tone() -> bytes:
    samples = [0] * 35_840
    for i in range(5_760):
        ramp = min(1, i / 160, (5_759 - i) / 160)
        samples[8_000 + i] = round(6_800 * ramp * math.sin(2 * math.pi * 620 * i / SAMPLE_RATE))
    return struct.pack(f"<{len(samples)}h", *samples)


def _write_wav(path: Path, pcm: bytes, rate: int) -> None:
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes(pcm)


def prepare(output: Path, exclusions: list[Path], selection_wav: Path, workers: dict) -> dict:
    excluded_hashes = {sha(selection_wav)}
    excluded_text = set()
    source_pins = []
    for path in exclusions:
        records = _records(path)
        source_pins.append({"source": path.parent.name + "/" + path.name, "sha256": sha(path), "rows": len(records)})
        for row in records:
            excluded_hashes.update(filter(None, (row.get("audio_sha256"), row.get("sha256"))))
            excluded_hashes.update(asset["sha256"] for asset in row.get("media", []))
            texts = (row.get("transcript"), row.get("spoken_request"), row.get("supervision", {}).get("transcript"))
            excluded_text.update(normalized(text) for text in texts if text)
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    rows = []
    for case, kind, utterance, voice, calls, phrases in CASES:
        if utterance and (normalized(utterance) in excluded_text or "seattle" in normalized(utterance)):
            raise ValueError(f"holdout utterance overlaps prior inputs: {case}")
        if kind == "silence":
            pcm = bytes(35_840 * 2)
        elif kind == "nonverbal":
            pcm = _tone()
        else:
            pcm = audio_fixture(case, utterance, voice, workers=workers)
        path = output / f"{case}.wav"
        _write_wav(path, pcm, SAMPLE_RATE)
        digest = sha(path)
        if digest in excluded_hashes:
            raise ValueError(f"holdout waveform overlaps prior inputs: {case}")
        excluded_hashes.add(digest)
        rows.append({"id": case, "kind": kind, "utterance": utterance, "voice": voice, "wav": path.name,
                     "wav_sha256": digest, "calls": list(calls), "final_phrase_groups": phrases})
    manifest = {"schema": SCHEMA, "sample_rate_hz": SAMPLE_RATE, "source": "synthetic speech and deterministic tones",
                "system_prompt": PROMPT, "excluded_manifests": source_pins, "selection_wav_sha256": sha(selection_wav),
                "recording_and_transcript_overlap": 0, "cases": rows, "synthesis": {
                    "engine": "Sophon Talker", "workers": {label: worker.url for label, worker in workers.items()},
                    "ffmpeg": subprocess.check_output(["ffmpeg", "-version"], text=True).splitlines()[0],
                }}
    write_json(output / "manifest.json", manifest)
    return manifest


def _literal_data(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)


def score(case: dict, capture: dict, *, require_speech: bool = True) -> dict:
    tool_events = [event for event in capture["events"] if event["type"] in {"response.tool.call", "tool.result"}]
    calls = [event for event in tool_events if event["type"] == "response.tool.call"]
    results = [event for event in tool_events if event["type"] == "tool.result"]
    wanted = case["calls"]
    order = [event["type"] for event in tool_events] == ["response.tool.call", "tool.result"] * len(wanted)
    identifiers = [call.get("id") for call in calls]
    checks = {
        "exact_tool_order_and_count": order,
        "typed_arguments": len(calls) == len(wanted) and all(
            call["name"] == spec["name"] and call["arguments"].keys() == spec["arguments"].keys()
            and all(isinstance(value, str) and value.strip().casefold() == spec["arguments"][name]
                    for name, value in call["arguments"].items()) for call, spec in zip(calls, wanted)
        ),
        "linked_successful_results": (
            len(results) == len(wanted) == len(calls)
            and all(isinstance(identity, str) and identity for identity in identifiers)
            and len(set(identifiers)) == len(identifiers)
            and all(result["id"] == call["id"] and result["name"] == spec["name"] and result["status"] == "ok"
                    and _literal_data((result.get("data") or {}).get("structuredContent")) == _literal_data(spec["structured"])
                    for result, call, spec in zip(results, calls, wanted))
        ),
    }
    if require_speech:
        checks["committed_speech"] = (
            capture.get("turn_status") == "ok" and capture.get("precommit_output_empty") is True
            and "first_nonsilent_client_pcm_ms" in capture
            and not any(event["type"] == "response.speech_error" for event in capture["events"])
        )
    else:
        checks["completed_native_turn"] = capture.get("turn_status") == "ok"
    text = [event["text"] for event in capture["events"] if event["type"] == "response.text.final"]
    final = f" {normalized(text[-1])} " if text else ""
    checks["final_grounding_or_clarification"] = all(
        any(f" {normalized(phrase)} " in final for phrase in group) for group in case["final_phrase_groups"]
    )
    if wanted:
        checks["final_after_tool_result"] = bool(results) and [
            event["type"] for event in capture["events"] if event["type"] in {"response.text.final", "tool.result"}
        ][-1] == "response.text.final"
    return {"passed": all(checks.values()), "checks": checks, "observed_call_count": len(calls),
            "observed_result_count": len(results), "final_text": text[-1] if text else None}


async def replay_admitted(url: str, fixture) -> tuple[dict, bytes]:
    """Wait for the single native lane if its previous sandbox is still closing."""
    for attempt in range(41):
        try:
            capture, pcm = await replay(url, fixture)
        except ConnectionClosedError as exc:
            if (attempt == 40 or exc.rcvd is None or exc.rcvd.code != 1013
                    or exc.rcvd.reason != "acoustic session capacity"):
                raise
            await asyncio.sleep(0.25)
        else:
            capture["admission_retries"] = attempt
            return capture, pcm
    raise AssertionError("bounded admission retry exhausted")


async def evaluate(url: str, manifest_path: Path, output: Path) -> dict:
    endpoint = urlsplit(url)
    if (endpoint.scheme != "ws" or endpoint.hostname != "127.0.0.1" or endpoint.path != PATH
            or endpoint.username is not None or endpoint.password is not None or endpoint.query or endpoint.fragment):
        raise ValueError("expected the loopback native acoustic WebSocket")
    manifest = json.loads(manifest_path.read_text())
    cases = manifest["cases"]
    if manifest["schema"] != SCHEMA or [case["id"] for case in cases] != [case[0] for case in CASES]:
        raise ValueError("unexpected native tool holdout manifest")
    for case in cases:
        if case["wav"] != f"{case['id']}.wav" or sha(manifest_path.parent / case["wav"]) != case["wav_sha256"]:
            raise ValueError(f"holdout WAV pin mismatch: {case['id']}")
    output.mkdir(mode=0o700, parents=True, exist_ok=False)
    outcomes = []
    for case in cases:
        fixture = read_pcm_fixture(manifest_path.parent / case["wav"])
        capture, pcm = await replay_admitted(url, fixture)
        capture.pop("passed")  # replay's legacy Seattle-specific score is unused here
        outcome = {"id": case["id"], "kind": case["kind"], **score(case, capture)}
        if pcm:
            wav = output / f"{case['id']}.wav"
            _write_wav(wav, pcm, OUTPUT_RATE)
            capture["output_sha256"] = sha(wav)
        receipt = f"{case['id']}.json"
        write_json(output / receipt, {"case": case, "capture": capture, "outcome": outcome})
        outcomes.append({**outcome, "receipt": receipt})
        print(json.dumps({"case": case["id"], "passed": outcome["passed"]}), flush=True)
    summary = {"schema": SCHEMA, "manifest_sha256": sha(manifest_path), "outcomes": outcomes,
               "cases": len(outcomes), "passed": sum(row["passed"] for row in outcomes),
               "passed_by_kind": dict(Counter(row["kind"] for row in outcomes if row["passed"])),
               "cases_by_kind": dict(Counter(row["kind"] for row in outcomes))}
    write_json(output / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    freeze = commands.add_parser("prepare")
    freeze.add_argument("--exclude-manifest", action="append", type=Path, required=True)
    freeze.add_argument("--selection-wav", type=Path, required=True)
    freeze.add_argument("--out", type=Path, required=True)
    freeze.add_argument("--speech-worker-url", required=True)
    freeze.add_argument("--alternate-speech-worker-url")
    run = commands.add_parser("replay")
    run.add_argument("--url", required=True)
    run.add_argument("--manifest", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        workers = speech_workers(args.speech_worker_url, args.alternate_speech_worker_url)
        print(json.dumps({"cases": len(prepare(args.out, args.exclude_manifest, args.selection_wav, workers)["cases"])}))
    else:
        asyncio.run(evaluate(args.url, args.manifest, args.out))


if __name__ == "__main__":
    main()
