"""Measure acoustic-conditioned calls and false triggers on frozen environmental recordings."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path
from threading import Event

from evaluate_auditory_grounding import digest, read_span
from training_suite.evals.inkling_preservation import _write_json
from training_suite.models.native_turn import NativeAssistantTurn
from training_suite.sophon_runtime import NativeToolResult, NativeTurnRuntime

SCHEMA = "robit.sophon-nonverbal-tool-grounding.v1"
NAME = "read_sound_advisory"
ADVISORIES = {"clock_alarm": "Clock alarm identified.", "siren": "Siren identified."}
MESSAGES = [{
    "role": "system",
    "content": (
        "Listen to the actual environmental recording. If you clearly hear a clock alarm or a siren, "
        "call read_sound_advisory with the matching event. Use clock_alarm for a clock ringing an alarm, "
        "and siren for a vehicle or warning siren. For any other sound, silence or uncertainty, "
        "say 'No matching sound.' without calling a tool. If you call the tool, give its advisory briefly."
    ),
}, {"role": "user", "content": ""}]
TOOLS = [{
    "type": "function",
    "function": {
        "name": NAME,
        "description": "Read the fixture advisory for one clearly identified environmental sound.",
        "parameters": {
            "type": "object",
            "properties": {"event": {"type": "string", "enum": sorted(ADVISORIES)}},
            "required": ["event"],
            "additionalProperties": False,
        },
    },
}]


def dispatch(call, cancelled: Event) -> NativeToolResult:
    if cancelled.is_set():
        return NativeToolResult(call, "cancelled", None)
    return NativeToolResult(call, "ok", {"advisory": ADVISORIES[call.arguments["event"]]})


def observe(runtime: NativeTurnRuntime, span, budget: int) -> dict:
    receipt = {"calls": [], "tool_results": [], "visible": []}
    try:
        for item in runtime.run_committed_turn(
            MESSAGES, media=span, tools=TOOLS, dispatch=dispatch, speak=False, max_new_tokens=budget, max_tool_rounds=2,
        ):
            if isinstance(item, NativeAssistantTurn):
                receipt["visible"].append(item.text)
                receipt["calls"].extend({"name": call.name, "arguments": call.arguments} for call in item.calls)
            elif isinstance(item, NativeToolResult):
                receipt["tool_results"].append({"status": item.status, "data": item.data})
    except (ValueError, RuntimeError) as exc:
        import torch

        if isinstance(exc, torch.cuda.OutOfMemoryError) or "CUDA error" in str(exc):
            raise
        receipt["generation_error"] = type(exc).__name__
    return receipt


def summarize(rows: list[dict]) -> dict:
    positives, negatives = Counter(), Counter()
    for row in rows:
        expected = row["expected_event"]
        calls = row["calls"]
        if expected is None:
            negatives["cases"] += 1
            negatives["false_calls"] += bool(calls)
            negatives["error_cases"] += "generation_error" in row
        else:
            positives["cases"] += 1
            positives["exact_calls"] += calls == [{"name": NAME, "arguments": {"event": expected}}]
            positives["exact_full_turns"] += (
                "generation_error" not in row
                and calls == [{"name": NAME, "arguments": {"event": expected}}]
                and row["tool_results"] == [{"status": "ok", "data": {"advisory": ADVISORIES[expected]}}]
                and bool(row["visible"][-1].strip())
            )
            positives["error_cases"] += "generation_error" in row
    return {"positives": dict(positives), "negatives": dict(negatives)}


def run(args) -> dict:
    from training_suite.sophon_native_server import load_acoustic_stack, read_profile

    inventory = args.inventory.read_bytes()
    if digest(inventory) != args.inventory_sha256:
        raise ValueError("auditory inventory changed")
    records = [json.loads(line) for line in inventory.splitlines()]
    cases = [row for row in records if row["corpus"] == "esc50" and row["split"] == "test"]
    positive = sum(row["label"] in ADVISORIES for row in cases)
    if len(cases) != 402 or positive == 0 or len(cases) - positive < 300:
        raise ValueError("expected the frozen group-disjoint environmental test set")
    identity = {
        "schema": SCHEMA, "inventory_sha256": args.inventory_sha256, "artifact_id": args.artifact_id,
        "profile_sha256": digest(args.profile.read_bytes()),
        "prompt_sha256": digest(json.dumps([MESSAGES, TOOLS, ADVISORIES], sort_keys=True).encode()),
        "max_new_tokens": args.max_new_tokens,
    }
    args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (args.out / "replay.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        config = args.out / "inputs.json"
        if config.exists() and json.loads(config.read_text()) != identity:
            raise ValueError("existing nonverbal tool receipts have a different identity")
        if not config.exists():
            _write_json(config, identity)
        backplane, embed_pcm, metadata = load_acoustic_stack(read_profile(args.profile), args.cuda_memory_limit_mib)
        runtime = NativeTurnRuntime(backplane)
        root = args.esc50.resolve(strict=True)
        args.ready.touch(exist_ok=False)
        rows = []
        for index, case in enumerate(cases):
            path = args.out / f"case-{index:04d}.json"
            expected = case["label"] if case["label"] in ADVISORIES else None
            inputs = {"id": case["id"], "audio_sha256": case["sha256"], "expected_event": expected}
            if path.exists():
                row = json.loads(path.read_text())
                if any(row[key] != value for key, value in inputs.items()):
                    raise ValueError("saved nonverbal case differs from its frozen input")
            else:
                row = {**inputs, **observe(runtime, read_span(case, root, embed_pcm), args.max_new_tokens)}
                _write_json(path, row)
            rows.append(row)
        negative_seconds = sum(row["frames"] / row["sample_rate_hz"] for row in cases if row["label"] not in ADVISORIES)
        result = {"identity": identity, "runtime": metadata, **summarize(rows), "negative_audio_seconds": negative_seconds}
        result["negatives"]["false_calls_per_hour"] = result["negatives"]["false_calls"] * 3600 / negative_seconds
        _write_json(args.out / "summary.json", result)
        return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("inventory", "esc50", "profile", "out", "ready"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--inventory-sha256", required=True)
    parser.add_argument("--artifact-id", required=True)
    parser.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    args = parser.parse_args()
    if args.max_new_tokens <= 0:
        parser.error("the generation budget must be positive")
    print(json.dumps(run(args)))


if __name__ == "__main__":
    main()
