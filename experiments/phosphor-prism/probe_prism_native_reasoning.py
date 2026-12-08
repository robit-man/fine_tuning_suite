"""Pair native Qwen4 reasoning settings on frozen input without recording private text."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from threading import Event
from time import perf_counter
from unittest.mock import patch

from native_tool_holdout import normalized, score, sha, write_json
from probe_native_acoustic_websocket import read_pcm_fixture


def load_cases(path, digest):
    if sha(path) != digest:
        raise ValueError("reasoning cohort manifest changed")
    cases = json.loads(path.read_text())["cases"]
    if not cases or len({case["id"] for case in cases}) != len(cases):
        raise ValueError("reasoning cohort requires unique cases")
    frozen = []
    for case in cases:
        if not case["id"] or any(char not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for char in case["id"]):
            raise ValueError("reasoning cohort needs local case identifiers")
        wav = Path(case["wav"])
        if not wav.is_absolute() or sha(wav) != case["wav_sha256"]:
            raise ValueError(f"reasoning case input changed: {case['id']}")
        if case["diagnostic"] not in {"conversation", "tool_holdout"}:
            raise ValueError("unsupported native reasoning diagnostic")
        frozen.append((case, read_pcm_fixture(wav)))
    return frozen


def codec_states(profile, out, effort):
    from training_suite.models.qwen4_audio_backplane import verified_qwen4_codec

    pins = profile["qwen4"]
    tokenizer, codec = verified_qwen4_codec(
        profile["model"], tokenizer_sha256=pins["tokenizer_sha256"], encoder_sha256=pins["encoder_sha256"],
    )
    encoder = codec.Qwen4ChatEncoder(tokenizer)
    start = tokenizer.tokenize_segment("<think>", allow_special=True)
    end = tokenizer.tokenize_segment("</think>", allow_special=True)
    if len(start) != 1 or len(end) != 1 or start == end:
        raise ValueError("native reasoning requires distinct, atomic delimiters")
    receipts = {}
    for source, content in (
        ("typed", "How many days are in one week?"),
        ("audio", [{"type": "audio"}, {"type": "text", "text": ""}]),
    ):
        messages = [{"role": "system", "content": profile["system_prompt"]}, {"role": "user", "content": content}]
        direct = encoder.render_tokens(messages, [], add_generation_prompt=True, enable_thinking=False)
        reasoning = encoder.render_tokens(messages, [], add_generation_prompt=True,
                                          enable_thinking=True, reasoning_effort=effort)
        if reasoning[-1:] != start or direct[-2:] != start + end:
            raise ValueError(f"unexpected native reasoning prefill for {source}")
        receipts[source] = {name: {"tokens": len(ids), "ids_sha256": sha256(json.dumps(ids).encode()).hexdigest()}
                            for name, ids in (("off", direct), (effort, reasoning))}
    write_json(out / "codec.json", {"renderer": receipts, "compared_effort": effort,
                                    "thinking_start_id": start[0], "thinking_end_id": end[0],
                                    "tokenizer_sha256": pins["tokenizer_sha256"], "encoder_sha256": pins["encoder_sha256"]})
    return start[0], end[0]


def generation_shape(generation, opened, closed):
    if generation is None:
        return {"cancelled": True}
    ids, ended = generation
    active = bool(ids) and ids[0] == opened
    end = ids.index(closed, 1) if active and closed in ids[1:] else None
    return {"tokens": len(ids), "terminated": ended, "reasoning_opened": active,
            "reasoning_closed": end is not None, "reasoning_tokens": end - 1 if end is not None else None}


def run_case(case, acoustic_span, pcm_sha256, backplane, runtime, tools, prompt, budget, delimiters, effort):
    from jsonschema.exceptions import ValidationError
    from torch.cuda import OutOfMemoryError

    from training_suite.models.native_turn import NativeAssistantTurn
    from training_suite.sophon_runtime import NativeToolResult
    from training_suite.sophon_speech import validate_speech_text

    modes = ["audio"]
    if case["diagnostic"] == "conversation":
        modes.append("typed")
    results = []
    for mode in modes:
        cancel = Event()
        media = acoustic_span if mode == "audio" else None
        messages = [{"role": "system", "content": prompt},
                    {"role": "user", "content": case["utterance"] if mode == "typed" else ""}]
        capture = {"turn_status": "ok", "events": [], "decode_rounds": []}
        original = backplane.generate_token_ids
        def observe(*args, **kwargs):
            generation = original(*args, **kwargs)
            capture["decode_rounds"].append(generation_shape(generation, *delimiters))
            return generation

        started = perf_counter()
        with (patch.object(backplane, "generate_token_ids", new=observe),
              patch.object(backplane, "think", effort != "off"),
              patch.object(backplane, "reasoning_effort", effort)):
            try:
                for event in tools.run_committed_turn(
                    runtime, messages, media=media, cancelled=cancel, speak=False, max_new_tokens=budget,
                ):
                    if isinstance(event, NativeAssistantTurn):
                        if event.text:
                            capture["events"].append({"type": "response.text.final", "text": event.text})
                        capture["events"].extend(
                            {"type": "response.tool.call", "id": call.id, "name": call.name, "arguments": call.arguments}
                            for call in event.calls
                        )
                    elif isinstance(event, NativeToolResult):
                        capture["events"].append({"type": "tool.result", "id": event.call.id, "name": event.call.name,
                                                  "status": event.status, "data": event.data})
            except (RuntimeError, ValueError, TimeoutError, ValidationError) as error:
                if isinstance(error, OutOfMemoryError) or "CUDA error" in str(error):
                    raise
                capture.update(turn_status="error", error_type=type(error).__name__)
        capture["elapsed_s"] = perf_counter() - started
        public_text = [event["text"] for event in capture["events"] if event["type"] == "response.text.final"]
        speech_grammar = bool(public_text)
        for public in public_text:
            try:
                validate_speech_text(public)
            except ValueError:
                speech_grammar = False
        row = {"id": case["id"], "input": mode, "reasoning_effort": effort, "kind": case["diagnostic"],
               "pcm_sha256": pcm_sha256 if mode == "audio" else None,
               "capture": capture, "visible_speech_grammar": speech_grammar,
               "exact_request_echo": bool(case["utterance"] and public_text
                                          and normalized(case["utterance"]) == normalized(public_text[-1]))}
        if case["diagnostic"] == "tool_holdout":
            row["outcome"] = score(case, capture, require_speech=False)
        results.append(row)
    return results


def main():
    from training_suite.sophon_native_server import read_profile

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profile", "manifest", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--cuda-memory-limit-mib", type=int)
    parser.add_argument("--effort", choices=("low", "high"), default="low")
    parser.add_argument("--case", action="append", help="Run only these diagnostic cases from the pinned manifest")
    args = parser.parse_args()
    profile = read_profile(args.profile)
    if "qwen4" not in profile or "prism_video" in profile or not profile.get("mcp"):
        raise ValueError("reasoning probe requires the pinned native audio and MCP profile")
    fixtures = load_cases(args.manifest, args.manifest_sha256)
    if args.case:
        selected = set(args.case)
        if selected - {case["id"] for case, _ in fixtures}:
            parser.error("--case must select IDs in the pinned manifest")
        fixtures = [(case, fixture) for case, fixture in fixtures if case["id"] in selected]
    args.out.mkdir(mode=0o700)
    delimiters = codec_states(profile, args.out, args.effort)
    if args.cuda_memory_limit_mib is None:
        write_json(args.out / "preflight.json", {
            "scope": "verified native codec and frozen cohort without model inference", "cases": len(fixtures),
            "case_ids": [case["id"] for case, _ in fixtures], "manifest_sha256": args.manifest_sha256,
            "profile_sha256": sha(args.profile),
        })
        return
    from mcp import StdioServerParameters

    from training_suite.sophon_mcp import open_local_mcp_tools
    from training_suite.sophon_native_server import load_acoustic_stack
    from training_suite.sophon_runtime import NativeTurnRuntime

    backplane, embed, metadata = load_acoustic_stack(profile, args.cuda_memory_limit_mib)
    runtime = NativeTurnRuntime(backplane)
    mcp = profile["mcp"]
    server = StdioServerParameters(command=mcp["command"], args=mcp["args"])
    rows = []
    with open_local_mcp_tools(server, allowlist=mcp["allowlist"]) as tools:
        write_json(args.out / "ready.json", {"runtime": metadata, "profile_sha256": sha(args.profile)})
        for index, (case, fixture) in enumerate(fixtures):
            acoustic_span = embed(fixture.pcm, Event())
            if acoustic_span is None:
                raise RuntimeError("native donor did not produce the benchmark acoustic span")
            pcm_sha256 = fixture.receipt["committed_pcm_sha256"]
            # Alternate which setting runs first within each fixed case.
            order = ("off", args.effort) if index % 2 == 0 else (args.effort, "off")
            for effort in order:
                for row in run_case(case, acoustic_span, pcm_sha256, backplane, runtime, tools,
                                    profile["system_prompt"], profile["max_new_tokens"], delimiters, effort):
                    rows.append(row)
                    write_json(args.out / f'{case["id"]}-{row["input"]}-{effort}.json', row)
    evidence = {
        "scope": "native-model acoustic and typed response diagnosis with speech disabled",
        "manifest_sha256": args.manifest_sha256,
        "profile_sha256": sha(args.profile),
        "max_new_tokens_per_round": profile["max_new_tokens"],
        "turn_status_counts": dict(Counter(
            f'{row["input"]}/{row["reasoning_effort"]}/{row["capture"]["turn_status"]}' for row in rows
        )),
        "rows": rows,
    }
    write_json(args.out / "summary.json", evidence)


if __name__ == "__main__":
    main()
