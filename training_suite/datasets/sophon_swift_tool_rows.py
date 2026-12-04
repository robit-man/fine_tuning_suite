"""Export reviewed 32B acoustic tool trajectories for stock Sophon Swift."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from training_suite.datasets.sophon_tool_trajectories import (
    RECORD_SCHEMA,
    TEACHER_MODELS,
    checked_hash,
    convert as replay_converter_recipe,
    json_bytes,
    jsonl,
    load_object,
    read_audio,
    sha256,
    write_bundle,
)

MELBOURNE_AUDIO_SHA256 = "e514906fbcb3ee56df3b1a2fcd8f2112d3c654edc10fe645f7b9ad03a936cbd7"
MELBOURNE_SCENARIO_SHA256 = "a51fa4c124814369335140e747a06468b7dcd538eadc945063e65a6840181240"
MELBOURNE_SOURCE = "adventists-ai/sophon-realtime/live/cases/en_weather.wav"
MELBOURNE_REVISION = "2eddefbdee84fe32e4b27b8c1b67b5e3af0e68b6"
REPORT_SCHEMA = "robit.sophon-swift-tool-export.v1"
_CONTROL_MARKUP = re.compile(r"<\||</?(?:audio|tools|tool_call|tool_response|think)\b", re.IGNORECASE)


def export_row(record: dict, media_root: Path) -> tuple[dict, dict]:
    """Export a row from the original pinned Melbourne smoke path."""
    return _export_verified_row(record, media_root, melbourne=True)


def _validate_tools(tools: list[dict]) -> None:
    for tool in tools:
        schema = tool["parameters"]
        properties, required = schema["properties"], schema["required"]
        if (
            tool["type"] != "function"
            or re.fullmatch(r"[A-Za-z0-9_-]{1,128}", tool["name"]) is None
            or set(schema) != {"type", "properties", "required", "additionalProperties"}
            or schema["type"] != "object"
            or schema["additionalProperties"] is not False
            or not isinstance(properties, dict)
            or not isinstance(required, list)
            or len(set(required)) != len(required)
            or not set(required) <= properties.keys()
            or any(value != {"type": "string"} for value in properties.values())
        ):
            raise ValueError("expected closed string-argument function definitions for every advertised tool")


def _export_verified_row(record: dict, media_root: Path, *, melbourne: bool) -> tuple[dict, dict]:
    provenance = record["provenance"]
    if (
        record.get("schema") != RECORD_SCHEMA
        or record.get("task") != "audio_conditioned_tool_call"
        or record.get("split") != "train"
        or provenance.get("judged") is not True
        or provenance.get("current_visual_input") is not False
        or provenance.get("teacher_model") not in TEACHER_MODELS
        or melbourne and (
            record.get("group_id") != MELBOURNE_AUDIO_SHA256
            or provenance.get("source") != MELBOURNE_SOURCE
            or provenance.get("source_revision") != MELBOURNE_REVISION
        )
    ):
        purpose = " for the pinned Melbourne fixture" if melbourne else " from the pinned converter recipe"
        raise ValueError(f"expected a reviewed acoustic training trajectory{purpose}")
    supervision = record["supervision"]
    if (
        supervision.get("requires_audio") is not True
        or supervision.get("expected_tool_policy") != "read_only"
        or supervision.get("assistant_message_indices") != [2, 4]
    ):
        scene = " Melbourne" if melbourne else ""
        raise ValueError(f"expected both reviewed{scene} assistant targets and a read-only tool")

    messages = record["messages"]
    roles = [message["role"] for message in messages]
    if roles != ["system", "user", "assistant", "tool", "assistant"]:
        raise ValueError("expected one tool round in causal system, user, assistant, tool, assistant order")
    system, user, request, result, continuation = messages
    if user["content"] != "":
        raise ValueError("expected audio-only user input")
    for message in (system, request, result, continuation):
        content = message["content"]
        if not isinstance(content, str) or _CONTROL_MARKUP.search(content):
            raise ValueError("source message contains unsupported control markup")
    if not system["content"].strip() or not continuation["content"].strip() or continuation.get("tool_calls"):
        raise ValueError("expected a system message and a final assistant continuation")

    call, = request["tool_calls"]
    call_id = call["id"]
    if (
        not isinstance(call_id, str)
        or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", call_id)
        or result["tool_call_id"] != call_id
        or record["target"]["tool_calls"] != [call]
        or record["target"]["speech_text"] != continuation["content"]
    ):
        raise ValueError("tool result or supervision target does not match the original assistant call")

    tools = record["tools"]
    if melbourne:
        _verify_melbourne(system, call, result, tools, provenance)
    else:
        _validate_tools(tools)

    audio, = record["media"]
    media_root = media_root.resolve()
    verified = read_audio(media_root, {
        "audio_path": audio["path"],
        "audio_sha256": record["group_id"],
    })
    if audio != verified or audio["channels"] != 1 or audio["sample_width_bits"] != 16:
        raise ValueError("expected the complete reviewed mono PCM16 WAV span")
    audio_path = (media_root / audio["path"]).resolve()

    report = {
        "source_id": record["id"],
        "source_revision": provenance["source_revision"],
        "source_license": provenance["license"],
        "teacher": provenance["teacher_model"],
        "teacher_revision": checked_hash(provenance["teacher_revision"], length=40),
        "teacher_license": provenance["teacher_license"],
        "receipt_sha256": checked_hash(provenance["receipt_sha256"]),
        "audio_sha256": verified["sha256"],
        "tool_call_id": call_id,
    }
    if not melbourne:
        report.update({
            key: provenance[key] for key in (
                "source", "parent_ids", "recipe_revision", "runtime_revision", "scenario_sha256", "prompt_sha256"
            )
        })
        report.update({
            "group_id": record["group_id"],
            "audio_span": {key: verified[key] for key in ("sample_rate_hz", "start_sample", "end_sample")},
            "continuation_evidence": supervision["continuation_evidence"],
            "tool_name": call["name"],
            "tool_result_sha256": sha256(result["content"].encode()),
        })
    return _render_swift_row(messages, tools, audio_path), report


def _verify_melbourne(system, call, result, tools, provenance) -> None:
    tool, = tools
    arguments = call["arguments"]
    target = {"city": "Melbourne"}
    tool_result = load_object(result["content"])
    scenario = {
        "instructions": system["content"],
        "tools": [tool],
        "expected_name": "get_weather",
        "expected_arguments": target,
        "result": tool_result,
    }
    if (
        call["name"] != "get_weather"
        or not isinstance(arguments, dict)
        or arguments.keys() != target.keys()
        or not isinstance(arguments["city"], str)
        or arguments["city"].strip().casefold() != "melbourne"
        or tool_result.get("city") != "Melbourne"
        or sha256(json_bytes(scenario)) != MELBOURNE_SCENARIO_SHA256
        or provenance["scenario_sha256"] != MELBOURNE_SCENARIO_SHA256
        or sha256(json_bytes({"instructions": scenario["instructions"], "tools": [tool]})) != provenance["prompt_sha256"]
    ):
        raise ValueError("tool call, result, or prompt does not match the reviewed Melbourne scenario")


def _render_swift_row(messages: list[dict], tools: list[dict], audio_path: Path) -> dict:
    """Render transport IDs for positional Hermes pairing after verification."""
    system, _, request, result, continuation = messages
    call, = request["tool_calls"]
    call_id = call["id"]
    return {
        "messages": [
            {"role": "system", "content": system["content"], "loss": False},
            {"role": "user", "content": "<audio>", "loss": False},
            {
                "role": "assistant", "content": request["content"], "loss": True,
                "tool_calls": [{
                    "id": call_id, "type": "function",
                    "function": {"name": call["name"], "arguments": json_bytes(call["arguments"]).decode()},
                }],
            },
            {"role": "tool", "content": result["content"], "tool_call_id": call_id, "loss": False},
            {"role": "assistant", "content": continuation["content"], "loss": True},
        ],
        "tools": [
            {"type": "function", "function": {key: value for key, value in tool.items() if key != "type"}}
            for tool in tools
        ],
        "audios": [str(audio_path)],
    }


def convert(
    source_path: Path, media_root: Path, *, recipe: Path | None = None,
    recipe_sha256: str | None = None, source_manifest: Path | None = None,
) -> tuple[list[dict], dict]:
    if any(pin is not None for pin in (recipe, recipe_sha256, source_manifest)) and (
        recipe is None or recipe_sha256 is None or source_manifest is None
    ):
        raise ValueError("recipe, recipe SHA-256, and source manifest must be supplied together")
    accepted = {}
    decisions = {}
    manifest_pins = {}
    if recipe is not None:
        trajectories, verification = replay_converter_recipe(
            recipe, source_manifest, media_root, expected_recipe_sha256=recipe_sha256,
        )
        accepted = {trajectory["id"]: trajectory for trajectory in trajectories}
        decisions = {decision["id"]: decision["reason"] for decision in verification["receipts"]}
        manifest_pins = {key: verification[key] for key in ("recipe_sha256", "source_manifest_sha256")}
    raw = source_path.read_bytes()
    rows, records = [], []
    source_ids = set()
    for number, line in enumerate(raw.splitlines(), 1):
        try:
            record = load_object(line)
            source_id = record["id"]
            if not isinstance(source_id, str) or not source_id or source_id in source_ids:
                raise ValueError("expected unique source trajectory IDs")
            if recipe is None:
                row, report = export_row(record, media_root)
            else:
                if record.get("split") != "train":
                    raise ValueError("expected a training split in the pinned converter recipe")
                pinned = accepted.get(source_id)
                if pinned is None:
                    raise ValueError(f"trajectory rejected by the pinned converter recipe: {decisions.get(source_id, 'unknown_id')}")
                if json_bytes(record) != json_bytes(pinned):
                    raise ValueError("trajectory differs from the pinned converter record")
                row, report = _export_verified_row(record, media_root, melbourne=False)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"line {number}: {exc}") from exc
        rows.append(row)
        records.append(report)
        source_ids.add(source_id)
    if not rows:
        scene = " Melbourne" if recipe is None else " recipe-pinned"
        raise ValueError(f"expected one or more reviewed{scene} trajectories")
    return rows, {
        "schema": REPORT_SCHEMA,
        "source_sha256": sha256(raw),
        "trajectories_sha256": sha256(jsonl(rows)),
        "source_groups": len({record["audio_sha256"] for record in records}),
        **manifest_pins,
        "rows": records,
        "tool_identity": {
            "export": "OpenAI message IDs with a validated call/result pair",
            "swift_hermes": "positionally paired tool response; runtime call ID is not a language-model target",
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Reviewed acoustic-instruction JSONL")
    parser.add_argument("--media-root", required=True, type=Path, help="Directory with the pinned source WAVs")
    parser.add_argument("--out", required=True, type=Path, help="New output directory under an existing parent")
    parser.add_argument("--recipe", type=Path, help="Review recipe for the converter receipts")
    parser.add_argument("--recipe-sha256", help="Expected SHA-256 from the converter receipt")
    parser.add_argument("--source-manifest", type=Path, help="Teacher source manifest pinned by the recipe")
    args = parser.parse_args(argv)
    try:
        rows, report = convert(
            args.source, args.media_root, recipe=args.recipe,
            recipe_sha256=args.recipe_sha256, source_manifest=args.source_manifest,
        )
        write_bundle(args.out, rows, report)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        print(json.dumps({"status": "failed", "reason": str(exc)}))
        return 2
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
