"""Replay native acoustic calls with and without deferred EOS inside assistant blocks."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from threading import Event
from unittest.mock import patch

from native_tool_holdout import SCHEMA, score, sha, write_json
from probe_native_acoustic_websocket import read_pcm_fixture
from training_suite.sophon_native_server import read_profile


def describe_generation(generation, delimiters):
    if generation is None:
        return {"cancelled": True}
    tokens, stopped = generation
    close = None
    for token in tokens:
        if close is None:
            close = delimiters.get(token)
        elif token == close:
            close = None
    return {
        "tokens": len(tokens), "stopped_at_eos": stopped, "unclosed_delimiter_id": close,
        "token_ids_sha256": sha256(json.dumps(tokens).encode()).hexdigest(),
    }


def run_case(backplane, runtime, tools, profile, case, audio, defer_eos):
    from jsonschema.exceptions import ValidationError
    from torch.cuda import OutOfMemoryError

    from training_suite.models.native_turn import NativeAssistantTurn
    from training_suite.sophon_runtime import NativeToolResult

    capture = {"events": [], "turn_status": "ok", "native_rounds": [], "codec_errors": []}
    generate = backplane.generate_token_ids
    parse = backplane.parse_assistant_ids

    def observe(*args, **kwargs):
        output = generate(*args, **kwargs)
        capture["native_rounds"].append(describe_generation(output, backplane._native_block_ends))
        return output

    def trace_parse(*args):
        try:
            return parse(*args)
        except ValueError as error:
            capture["codec_errors"].append(str(error))
            raise

    messages = [{"role": "system", "content": profile["system_prompt"]}, {"role": "user", "content": ""}]
    with (patch.object(backplane, "generate_token_ids", new=observe),
          patch.object(backplane, "parse_assistant_ids", new=trace_parse),
          patch.object(backplane, "defer_eos_in_native_blocks", defer_eos)):
        try:
            for event in tools.run_committed_turn(runtime, messages, media=audio, speak=False,
                                                  max_new_tokens=profile["max_new_tokens"]):
                if isinstance(event, NativeAssistantTurn):
                    if event.text:
                        capture["events"].append({"type": "response.text.final", "text": event.text})
                    capture["events"].extend({
                        "type": "response.tool.call", "id": call.id, "name": call.name, "arguments": call.arguments,
                    } for call in event.calls)
                elif isinstance(event, NativeToolResult):
                    capture["events"].append({"type": "tool.result", "id": event.call.id, "name": event.call.name,
                                              "status": event.status, "data": event.data})
        except (RuntimeError, ValueError, ValidationError, TimeoutError) as error:
            if isinstance(error, OutOfMemoryError) or "CUDA error" in str(error):
                raise
            capture.update(turn_status="error", error_type=type(error).__name__)
    return {"case": case["id"], "defer_eos": defer_eos, "outcome": score(case, capture, require_speech=False),
            "capture": capture}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profile", "manifest", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--case", action="append", required=True)
    parser.add_argument("--cuda-memory-limit-mib", type=int)
    args = parser.parse_args()
    profile = read_profile(args.profile)
    if not profile.get("mcp") or profile.get("qwen4", {}).get("defer_eos_in_native_blocks") is not True:
        raise ValueError("the EOS replay requires an explicit native Qwen4 profile with MCP and block deferral")
    if sha(args.manifest) != args.manifest_sha256:
        raise ValueError("spoken tool manifest changed")
    manifest = json.loads(args.manifest.read_text())
    if manifest["schema"] != SCHEMA:
        raise ValueError("unsupported spoken tool manifest")
    cases = {row["id"]: row for row in manifest["cases"]}
    if len(cases) != len(manifest["cases"]) or len(set(args.case)) != len(args.case) or set(args.case) - cases.keys():
        raise ValueError("choose distinct case IDs from the pinned spoken tool manifest")
    probes = []
    for label in args.case:
        case = cases[label]
        if case["wav"] != f"{label}.wav":
            raise ValueError("case WAV must be local to its manifest")
        path = args.manifest.parent / case["wav"]
        if sha(path) != case["wav_sha256"]:
            raise ValueError("case WAV changed")
        probes.append((case, read_pcm_fixture(path)))
    args.out.mkdir(mode=0o700)
    report = {"scope": "actual native acoustic decoder and sandboxed MCP, speech disabled",
              "manifest_sha256": args.manifest_sha256, "profile_sha256": sha(args.profile),
              "cases": [case["id"] for case, _ in probes]}
    write_json(args.out / "preflight.json", report)
    if args.cuda_memory_limit_mib is None:
        return

    from mcp import StdioServerParameters

    from training_suite.sophon_mcp import open_local_mcp_tools
    from training_suite.sophon_native_server import load_acoustic_stack
    from training_suite.sophon_runtime import NativeTurnRuntime

    backplane, embed, metadata = load_acoustic_stack(profile, args.cuda_memory_limit_mib)
    runtime = NativeTurnRuntime(backplane)
    settings = profile["mcp"]
    outcomes = []
    server = StdioServerParameters(command=settings["command"], args=settings["args"])
    with open_local_mcp_tools(server, allowlist=settings["allowlist"]) as tools:
        write_json(args.out / "ready.json", metadata)
        for index, (case, fixture) in enumerate(probes):
            audio = embed(fixture.pcm, Event())
            if audio is None:
                raise RuntimeError("native decoder did not receive the archived acoustic span")
            order = (False, True) if index % 2 == 0 else (True, False)
            for enabled in order:
                row = run_case(backplane, runtime, tools, profile, case, audio, enabled)
                row["committed_pcm_sha256"] = fixture.receipt["committed_pcm_sha256"]
                outcomes.append(row)
                write_json(args.out / f"{case['id']}-{int(enabled)}.json", row)
                print(json.dumps({"case": row["case"], "defer_eos": enabled,
                                  "passed": row["outcome"]["passed"], "rounds": row["capture"]["native_rounds"]}), flush=True)
    write_json(args.out / "summary.json", {**report, "runtime": metadata, "outcomes": outcomes})


if __name__ == "__main__":
    main()
