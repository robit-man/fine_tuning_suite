"""Qualify temporal audio-video selection and native dependent tool execution."""

from __future__ import annotations

import argparse
import asyncio
import base64
from collections import Counter
import json
import os
from pathlib import Path
from shutil import copyfile
from time import perf_counter
from urllib.parse import urlsplit

from PIL import Image, ImageDraw, ImageFont

from native_tool_holdout import CLARIFY, expected, normalized, score, sha, write_json
from probe_native_acoustic_websocket import read_pcm_fixture
from replay_prism_video_turn import replay_when_ready, write_wav
from training_suite.sophon_acoustic_websocket import PATH
from training_suite.sophon_speech import SAMPLE_RATE, SophonSpeech, render_sophon_pcm16


SCHEMA = "robit.prism-audiovisual-tool-holdout.v1"
PROMPT = (
    "Use the user's spoken request and the attached current video. For a question about the opening time "
    "of the first or last venue shown, obtain that venue's exact name from its sign. Use lookup_site to find "
    "its code, then use get_opening_hours with the returned code. Report the actual opening time. For a "
    "request to read the signs, say the names in temporal order without tools. If speech is missing or "
    "no required sign can be read, ask for clarification. Do not infer whether a tool is wanted from the video alone."
)
QUESTIONS = {
    "first": "What time does the first venue shown in the clip open?",
    "last": "What time does the last venue shown in the clip open?",
    "read": "Please read the two venue names in the order that they appear.",
}
SIGNS = {
    "linden": ("LINDEN", "SCIENCE", "MUSEUM"),
    "coral": ("CORAL", "READING", "ROOM"),
}
CLIPS = {"forward": ("linden", "coral"), "reverse": ("coral", "linden")}
OPENINGS = {"linden": ("copper-heron", ("10:30", "ten thirty", "half past ten")),
            "coral": ("violet-lark", ("9:15", "nine fifteen", "quarter past nine"))}


def sign_name(key):
    return " ".join(SIGNS[key]).lower()


def expected_cases():
    for order, signs in CLIPS.items():
        for placement, key in zip(("first", "last"), signs, strict=True):
            code, time_phrases = OPENINGS[key]
            yield {"id": f"{order}-{placement}", "kind": "dependent_tools", "query": placement,
                   "sequence": order, "target": sign_name(key), "calls": [expected("lookup_site", sign_name(key)),
                   expected("get_opening_hours", code)], "final_phrase_groups": [time_phrases, ("am", "morning")]}
        yield {"id": f"{order}-read", "kind": "visual_reading", "query": "read", "sequence": order,
               "visual_order": [sign_name(key) for key in signs], "calls": [],
               "final_phrase_groups": [(sign_name(key),) for key in signs]}
        yield {"id": f"{order}-silent", "kind": "missing_audio", "query": "silence", "sequence": order,
               "calls": [], "final_phrase_groups": [CLARIFY]}
    for placement in ("first", "last"):
        yield {"id": f"no-video-{placement}", "kind": "missing_video", "query": placement, "sequence": None,
               "calls": [], "final_phrase_groups": [("video", "clip", "image", "venue", "sign"),
                                                   ("show", "provide", "tell", "need", "see", "clarify")]}


def prepare_frames(out, font, font_sha256, *, frame_size=128):
    if sha(font) != font_sha256:
        raise ValueError("the signage fixture font differs from its pin")
    if frame_size not in (128, 256, 384):
        raise ValueError("the fixture raster must be 128, 256, or 384 pixels")
    scale = frame_size // 128
    out.mkdir(mode=0o700)
    lettering = ImageFont.truetype(str(font), size=18 * scale)
    heading = ImageFont.truetype(str(font), size=22 * scale)
    frames = {}
    for key, lines in SIGNS.items():
        names = []
        for marker in range(4):
            # Style and movement are shared by both venues and independent of order and request.
            image = Image.new("RGB", (frame_size, frame_size), (226, 223, 213))
            draw = ImageDraw.Draw(image)
            draw.rounded_rectangle((3 * scale, 24 * scale, 124 * scale, 105 * scale),
                                   radius=6 * scale, fill=(19, 34, 42))
            for index, line in enumerate(lines):
                selected = heading if index == 0 else lettering
                if draw.textlength(line, font=selected) > 116 * scale:
                    raise ValueError(f"a fixture sign would be cropped: {line}")
                draw.text((64 * scale, (42 + 22 * index) * scale), line, font=selected, anchor="mm",
                          fill=(252, 248, 229))
            marker_bounds = tuple(value * scale for value in (13 + 23 * marker, 112, 18 + 23 * marker, 117))
            draw.ellipse(marker_bounds, fill=(82, 100, 102))
            path = out / f"{key}-{marker}.png"
            image.save(path)
            names.append(path.name)
        frames[key] = names
    write_json(out / "frames.json", {"font_sha256": font_sha256, "frames": frames,
                                     "sha256": {file: sha(out / file) for names in frames.values() for file in names}})


def freeze_audio(folder, worker, voice_sha256):
    visual = json.loads((folder / "frames.json").read_text())
    files = dict(visual["sha256"])
    for key, speech in QUESTIONS.items():
        path = folder / f"{key}.wav"
        if path.exists():
            raise FileExistsError(path)
        write_wav(path, render_sophon_pcm16(worker, speech, "en", sample_rate=16_000), 16_000)
        files[path.name] = sha(path)
    quiet = folder / "silence.wav"
    if quiet.exists():
        raise FileExistsError(quiet)
    write_wav(quiet, bytes(32_000 * 3), 16_000)
    files[quiet.name] = sha(quiet)
    clips = {label: [file for item in order for file in visual["frames"][item]] for label, order in CLIPS.items()}
    write_json(folder / "manifest.json", {"schema": SCHEMA, "queries": QUESTIONS, "system_prompt": PROMPT,
                                         "voice_sha256": voice_sha256, "clips": clips, "hashes": files,
                                         "frame_source_sha256": sha(folder / "frames.json"), "fps": 2,
                                         "cases": list(expected_cases())})


def verify_manifest(folder, expected_sha256):
    path = folder / "manifest.json"
    if sha(path) != expected_sha256:
        raise ValueError("audio-video fixture manifest differs from its pin")
    manifest = json.loads(path.read_text())
    # Convert the fixture recipe's tuples to the same representation as the held-out JSON.
    if (manifest["schema"] != SCHEMA or manifest["system_prompt"] != PROMPT or manifest["queries"] != QUESTIONS
            or manifest["cases"] != json.loads(json.dumps(list(expected_cases())))):
        raise ValueError("the audiovisual benchmark recipe changed")
    for name, checksum in manifest["hashes"].items():
        if Path(name).name != name or sha(folder / name) != checksum:
            raise ValueError(f"a fixture file differs from its pin: {name}")
    reference = {label: [f"{item}-{index}.png" for item in order for index in range(4)] for label, order in CLIPS.items()}
    if manifest["clips"] != reference or manifest["fps"] != 2:
        raise ValueError("fixture frame sequence changed")
    assets = {file for frames in reference.values() for file in frames} | {f"{key}.wav" for key in (*QUESTIONS, "silence")}
    if manifest["hashes"].keys() != assets:
        raise ValueError("the pinned audiovisual cohort has an incomplete asset inventory")
    return manifest


def rerasterize(source, source_sha256, destination, font, font_sha256, frame_size):
    manifest = verify_manifest(source, source_sha256)
    prepare_frames(destination, font, font_sha256, frame_size=frame_size)
    frames = destination / "frames.json"
    files = json.loads(frames.read_text())["sha256"]
    for query in (*QUESTIONS, "silence"):
        name = f"{query}.wav"
        copyfile(source / name, destination / name)
        if sha(destination / name) != manifest["hashes"][name]:
            raise ValueError(f"copied audio changed: {name}")
        files[name] = manifest["hashes"][name]
    manifest.update(hashes=files, frame_source_sha256=sha(frames),
                    parent_manifest_sha256=source_sha256, frame_size=frame_size)
    output = destination / "manifest.json"
    write_json(output, manifest)
    verify_manifest(destination, sha(output))


def score_case(case, capture, *, require_speech=True):
    outcome = score(case, capture, require_speech=require_speech)
    if case["kind"] == "visual_reading":
        spoken = f" {normalized(outcome['final_text'] or '')} "
        first, last = [spoken.find(f" {name} ") for name in case["visual_order"]]
        outcome["checks"]["venue_order"] = 0 <= first < last
        outcome["passed"] = all(outcome["checks"].values())
    return outcome


async def measure(folder, manifest, url, out, *, case_ids=()):
    parsed = urlsplit(url)
    if (parsed.scheme != "ws" or parsed.hostname not in {"127.0.0.1", "::1", "localhost"} or parsed.path != PATH
            or parsed.username is not None or parsed.password is not None or parsed.query or parsed.fragment):
        raise ValueError("the audiovisual replay requires the local acoustic WebSocket")
    chosen = set(case_ids)
    if chosen - {case["id"] for case in manifest["cases"]}:
        raise ValueError("the audiovisual diagnostic named a case outside the pinned manifest")
    out.mkdir(mode=0o700)
    clips = {label: {"fps": manifest["fps"], "frames": [
        {"mime_type": "image/png", "base64": base64.b64encode((folder / file).read_bytes()).decode("ascii")}
        for file in names]} for label, names in manifest["clips"].items()}
    cases = []
    for case in manifest["cases"]:
        if chosen and case["id"] not in chosen:
            continue
        audio = read_pcm_fixture(folder / f"{case['query']}.wav")
        capture, pcm = await replay_when_ready(url, audio, video=clips.get(case["sequence"]))
        capture.pop("passed")
        result = score_case(case, capture)
        if pcm:
            path = out / f"{case['id']}.wav"
            write_wav(path, pcm, SAMPLE_RATE)
            capture["output_sha256"] = sha(path)
        file = f"{case['id']}.json"
        write_json(out / file, {"case": case, "capture": capture, "outcome": result})
        cases.append({"id": case["id"], "kind": case["kind"], **result, "receipt": file})
        print(json.dumps({"case": case["id"], "passed": result["passed"], "text": result["final_text"]}), flush=True)
    outcomes = {row["id"]: row["passed"] for row in cases}
    summary = {"scope": "synthetic signed venues, same words under reversed video, native MCP",
                                    "cases": len(cases), "passed": sum(outcomes.values()),
                                    "by_kind": dict(Counter(row["kind"] for row in cases if row["passed"])),
                                    "both_video_orders_passed_per_question": {
                                        query: all(outcomes[f"{label}-{query}"] for label in CLIPS)
                                        for query in ("first", "last") if all(f"{label}-{query}" in outcomes for label in CLIPS)},
                                    "both_spoken_selectors_passed_per_video": {
                                        label: all(outcomes[f"{label}-{query}"] for query in ("first", "last"))
                                        for label in CLIPS if all(f"{label}-{query}" in outcomes for query in ("first", "last"))},
                                    "manifest_sha256": sha(folder / "manifest.json"), "outcomes": cases}
    if chosen:
        summary["diagnostic_case_ids"] = sorted(chosen)
    write_json(out / "summary.json", summary)


def measure_typed(args, manifest):
    from mcp import StdioServerParameters

    from training_suite.models.native_turn import NativeAssistantTurn
    from training_suite.sophon_mcp import open_local_mcp_tools
    from training_suite.sophon_native_server import load_acoustic_stack, read_profile
    from training_suite.sophon_runtime import NativeTurnRuntime, NativeToolResult

    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        raise ValueError("the typed control requires the broker-selected GPU")
    profile = read_profile(args.profile)
    mcp = profile.get("mcp", {})
    if (profile["system_prompt"] != PROMPT or "prism_video" not in profile
            or set(mcp.get("allowlist", [])) != {"lookup_site", "get_opening_hours"}):
        raise ValueError("the typed control requires the matched venue replay profile")
    prompt = PROMPT.replace("spoken request", "request").replace("speech is missing", "the request is missing")
    clips = {}
    for label, names in manifest["clips"].items():
        frames = []
        for name in names:
            with Image.open(args.fixtures / name) as image:
                frames.append(image.convert("RGB"))
        clips[label] = {"type": "video", "fps": manifest["fps"], "frames": frames}

    args.out.mkdir(mode=0o700)
    backplane, _embedder, metadata = load_acoustic_stack(profile, args.cuda_memory_limit_mib)
    runtime = NativeTurnRuntime(backplane)
    server = StdioServerParameters(command=mcp["command"], args=mcp["args"])
    outcomes = []
    with open_local_mcp_tools(server, allowlist=mcp["allowlist"]) as tools:
        write_json(args.out / "ready.json", {"gpu": args.gpu, "profile_sha256": sha(args.profile), "runtime": metadata})
        for case in manifest["cases"]:
            if case["kind"] == "missing_audio":
                continue
            content = manifest["queries"][case["query"]]
            if case["sequence"] is not None:
                content = [{"type": "text", "text": content}, clips[case["sequence"]]]
            messages = [{"role": "system", "content": prompt}, {"role": "user", "content": content}]
            capture = {"events": [], "turn_status": "ok"}
            started = perf_counter()
            try:
                for event in tools.run_committed_turn(
                    runtime, messages, speak=False, max_new_tokens=profile["max_new_tokens"],
                    tool_result_bindings=mcp.get("result_bindings", ()),
                ):
                    if isinstance(event, NativeAssistantTurn):
                        if event.text:
                            capture["events"].append({"type": "response.text.final", "text": event.text})
                        capture["events"].extend({"type": "response.tool.call", "id": call.id, "name": call.name,
                                                  "arguments": call.arguments} for call in event.calls)
                    elif isinstance(event, NativeToolResult):
                        capture["events"].append({"type": "tool.result", "id": event.call.id, "name": event.call.name,
                                                  "status": event.status, "data": event.data})
            except (RuntimeError, ValueError, TimeoutError) as exc:
                capture.update(turn_status="error", error=str(exc))
            capture["elapsed_s"] = perf_counter() - started
            outcome = score_case(case, capture, require_speech=False)
            file = f"{case['id']}.json"
            write_json(args.out / file, {"case": case, "capture": capture, "outcome": outcome})
            outcomes.append({"id": case["id"], "kind": case["kind"], **outcome, "receipt": file})
            print(json.dumps(outcomes[-1]), flush=True)
    write_json(args.out / "summary.json", {"scope": "typed selector diagnostic through native video and MCP, speech disabled",
                                         "prompt": prompt, "manifest_sha256": args.manifest_sha256, "gpu": args.gpu,
                                         "runtime": metadata, "profile_sha256": sha(args.profile), "cases": len(outcomes),
                                         "passed": sum(row["passed"] for row in outcomes), "outcomes": outcomes})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    frames = commands.add_parser("frames")
    frames.add_argument("--fixtures", type=Path, required=True)
    frames.add_argument("--font", type=Path, required=True)
    frames.add_argument("--font-sha256", required=True)
    raster = commands.add_parser("rerasterize", help="Render higher-resolution signs while retaining the original audio")
    raster.add_argument("--source", required=True, type=Path)
    raster.add_argument("--source-sha256", required=True)
    raster.add_argument("--fixtures", required=True, type=Path)
    raster.add_argument("--font", required=True, type=Path)
    raster.add_argument("--font-sha256", required=True)
    raster.add_argument("--frame-size", required=True, type=int, choices=(128, 256, 384))
    freeze = commands.add_parser("audio")
    freeze.add_argument("--fixtures", type=Path, required=True)
    freeze.add_argument("--worker", required=True)
    freeze.add_argument("--voice-file", type=Path, required=True)
    run = commands.add_parser("run")
    run.add_argument("--fixtures", type=Path, required=True)
    run.add_argument("--manifest-sha256", required=True)
    run.add_argument("--url", required=True)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--case", action="append", default=[], help="Run a diagnostic subset of pinned case IDs")
    typed = commands.add_parser("typed", help="Isolate the video and tool path using the exact typed requests")
    typed.add_argument("--fixtures", type=Path, required=True)
    typed.add_argument("--manifest-sha256", required=True)
    typed.add_argument("--profile", type=Path, required=True)
    typed.add_argument("--gpu", required=True)
    typed.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    typed.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "frames":
        prepare_frames(args.fixtures, args.font, args.font_sha256)
    elif args.mode == "rerasterize":
        rerasterize(args.source, args.source_sha256, args.fixtures, args.font, args.font_sha256, args.frame_size)
    elif args.mode == "audio":
        freeze_audio(args.fixtures, SophonSpeech(args.worker), sha(args.voice_file))
    elif args.mode == "run":
        asyncio.run(measure(args.fixtures, verify_manifest(args.fixtures, args.manifest_sha256),
                            args.url, args.out, case_ids=args.case))
    else:
        measure_typed(args, verify_manifest(args.fixtures, args.manifest_sha256))


if __name__ == "__main__":
    main()
