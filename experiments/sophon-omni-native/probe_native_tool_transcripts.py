"""Replay frozen holdout transcripts through the actual native tool runtime."""

from __future__ import annotations

import argparse
import json
import os
import time
from copy import deepcopy
from pathlib import Path

from jsonschema.exceptions import ValidationError
from mcp import StdioServerParameters

from native_tool_holdout import SCHEMA, score, sha, write_json
from training_suite.models.backplane import load_cuda_backplane
from training_suite.models.native_turn import NativeAssistantTurn
from training_suite.sophon_mcp import open_local_mcp_tools
from training_suite.sophon_native_server import _load_backplane, configure_scoped_cuda, read_profile
from training_suite.sophon_runtime import NativeToolResult, NativeTurnRuntime, StructuredIntelligenceBackplane

CONTROL_SCHEMA = "robit.sophon-native-tool-transcript-control.v1"
GPU2 = "GPU-fc9d264d-8a20-bf8c-eb72-72a6dcbdaf2a"


class TraceBackplane:
    """Capture actual tool-role reinjection around the unchanged text path."""

    def __init__(self, backplane):
        self.backplane = backplane
        self.signature = backplane.signature
        self.tokenizer = backplane.tokenizer
        self.rounds = []

    def record(self, messages, media, audio_index):
        if media is not None or audio_index is not None:
            raise ValueError("transcript control does not accept acoustic media")
        records = [message for message in messages if message["role"] == "tool"]
        self.rounds.append({"round": len(self.rounds) + 1, "injected_tool_messages": deepcopy(records)})

    def pack(self, messages, media=None, *, tools=None, audio_index=None):
        self.record(messages, media, audio_index)
        return self.backplane.pack(messages, media, tools=tools, audio_index=audio_index)

    def generate(self, packed, *, max_new_tokens, cancelled):
        return self.backplane.generate(packed, max_new_tokens=max_new_tokens, cancelled=cancelled)


class TraceStructuredBackplane(TraceBackplane):
    def complete_turn(self, messages, *, media=None, tools=None, audio_index=None, max_new_tokens, cancelled):
        self.record(messages, media, audio_index)
        return self.backplane.complete_turn(messages, media=media, tools=tools, audio_index=audio_index,
                                            max_new_tokens=max_new_tokens, cancelled=cancelled)


def _matches_call(expected: dict, actual: dict) -> bool:
    args = actual.get("arguments")
    return (actual.get("name") == expected["name"] and isinstance(args, dict)
            and args.keys() == expected["arguments"].keys()
            and all(isinstance(value, str) and value.strip().casefold() == expected["arguments"][key]
                    for key, value in args.items()))


def _same_payload(expected: dict, actual) -> bool:
    return json.dumps(expected, sort_keys=True) == json.dumps(actual, sort_keys=True)


def chain_phase(case: dict, events: list[dict]) -> str:
    """Describe the first blocked phase, with exact typed calls and linked results."""
    events = [event for event in events if event["type"] in {"response.tool.call", "tool.result"}]
    calls = [event for event in events if event["type"] == "response.tool.call"]
    wanted = case["calls"]
    if not wanted:
        return "unexpected_tool_call" if calls else "no_tool_call"
    index = 0
    for step, expected in enumerate(wanted):
        prefix = "first" if step == 0 else "dependent"
        if index == len(events) or events[index]["type"] != "response.tool.call":
            return f"{prefix}_call_missing"
        call = events[index]
        if not _matches_call(expected, call):
            return f"{prefix}_call_mismatch"
        index += 1
        if index == len(events) or events[index]["type"] != "tool.result":
            return f"{prefix}_result_missing_or_out_of_order"
        result = events[index]
        if (result["id"] != call["id"] or result["name"] != expected["name"] or result["status"] != "ok"
                or not _same_payload(expected["structured"], (result.get("data") or {}).get("structuredContent"))):
            return f"{prefix}_result_mismatch"
        index += 1
    return "chain_complete" if index == len(events) else "extra_tool_event"


def run_case(case, system_prompt, backplane, sandbox, max_new_tokens):
    trace_type = TraceStructuredBackplane if isinstance(backplane, StructuredIntelligenceBackplane) else TraceBackplane
    trace = trace_type(backplane)
    events = []
    start = time.monotonic()
    messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": case["utterance"] or ""}]
    status = "ok"
    error = None
    params = StdioServerParameters(command=sandbox["command"], args=sandbox["args"])
    with open_local_mcp_tools(params, allowlist=sandbox["allowlist"]) as tools:
        definitions = tools.definitions
        try:
            for item in tools.run_committed_turn(NativeTurnRuntime(trace), messages, speak=False,
                                                 max_new_tokens=max_new_tokens):
                if isinstance(item, NativeAssistantTurn):
                    if item.text:
                        events.append({"type": "response.text.final", "text": item.text})
                    for call in item.calls:
                        events.append({"type": "response.tool.call", "name": call.name, "id": call.id,
                                       "arguments": call.arguments})
                if isinstance(item, NativeToolResult):
                    events.append({"type": "tool.result", "name": item.call.name, "id": item.call.id,
                                   "status": item.status, "data": item.data})
        except (RuntimeError, ValueError, TimeoutError, ValidationError) as exc:
            if "CUDA" in str(exc) or "out of memory" in str(exc).casefold():
                raise
            status, error = "error", f"{type(exc).__name__}: {exc}"
    capture = {"events": events, "turn_status": status, "error": error, "tool_schemas": definitions,
               "model_rounds": trace.rounds, "elapsed_ms": round((time.monotonic() - start) * 1000, 3)}
    outcome = score(case, capture)
    outcome["checks"].pop("committed_speech")
    outcome["checks"]["text_turn_completed"] = status == "ok"
    outcome["passed"] = all(outcome["checks"].values())
    outcome["chain_phase"] = chain_phase(case, events)
    return {"case": case, "user_transcript": messages[-1]["content"], "capture": capture, "outcome": outcome}


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--gpu-uuid", default=GPU2)
    parser.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if sha(args.manifest) != args.manifest_sha256:
        parser.error("holdout manifest SHA-256 mismatch")
    manifest = json.loads(args.manifest.read_text())
    profile = read_profile(args.profile)
    if (manifest["schema"] != SCHEMA or len(manifest["cases"]) != 12 or manifest["system_prompt"] != profile["system_prompt"]
            or profile["max_new_tokens"] != 160 or "mcp" not in profile):
        parser.error("transcript control requires the frozen holdout prompt and tool profile")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu_uuid:
        parser.error("transcript control requires the specified broker GPU UUID")
    configure_scoped_cuda(args.cuda_memory_limit_mib)
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    backplane, metadata = _load_backplane(profile, load_cuda_backplane)
    expected = ("qwen4_moe_text", 2048) if "qwen4" in profile else ("qwen3", 2560)
    if (backplane.signature.architecture, backplane.signature.hidden_width) != expected:
        raise ValueError("transcript control requires the pinned Qwen language backplane")
    (args.out / "ready").write_text("ready\n")
    outcomes = []
    schemas = None
    for case in manifest["cases"]:
        receipt = run_case(case, profile["system_prompt"], backplane, profile["mcp"], profile["max_new_tokens"])
        actual = receipt["capture"]["tool_schemas"]
        if schemas is not None and actual != schemas:
            raise ValueError("sandbox tool schemas changed between cases")
        schemas = actual
        outcome = {"id": case["id"], "kind": case["kind"], **receipt["outcome"]}
        write_json(args.out / f"{case['id']}.json", receipt)
        outcomes.append(outcome)
        print(json.dumps({"id": case["id"], "passed": outcome["passed"], "chain_phase": outcome["chain_phase"]}), flush=True)
    write_json(args.out / "summary.json", {
        "schema": CONTROL_SCHEMA, "diagnostic_only": True, "conditioning": "reference transcript as native user text",
        "nonverbal_control": "empty user text for both silence and tone; neither supplies a transcript",
        "speech_scored": False, "acoustic_projection_loaded": False,
        "manifest_sha256": args.manifest_sha256, "profile_sha256": sha(args.profile), "model_revision": profile["model"].name,
        "tool_schemas": schemas, **metadata, "budget_per_round": profile["max_new_tokens"],
        "max_tool_rounds": 3, "decoding": "greedy", "gpu_uuid": args.gpu_uuid,
        "memory_limit_mib": args.cuda_memory_limit_mib, "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
        "cases": len(outcomes), "passed": sum(outcome["passed"] for outcome in outcomes), "outcomes": outcomes,
    })


if __name__ == "__main__":
    main()
