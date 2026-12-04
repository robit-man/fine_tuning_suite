"""Export reviewed multi-round audio targets to the original Sophon Swift template."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from training_suite.datasets.sophon_swift_tool_rows import _CONTROL_MARKUP, _render_swift_row
from training_suite.datasets.sophon_tool_trajectories import RECORD_SCHEMA, json_bytes, load_object, read_audio, sha256


def convert(trajectory: dict, media_root: Path) -> dict:
    provenance, supervision = trajectory["provenance"], trajectory["supervision"]
    if (trajectory["schema"] != RECORD_SCHEMA or trajectory["split"] != "train"
            or provenance["source_kind"] != "scripted_sandbox" or provenance["judged"] is not True
            or supervision["expected_tool_policy"] != "read_only" or supervision["requires_audio"] is not True):
        raise ValueError("scripted Swift export requires source-verified training records")
    media, = trajectory["media"]
    verified = read_audio(media_root, {"audio_path": media["path"], "audio_sha256": media["sha256"]})
    if verified != media:
        raise ValueError("scripted source audio changed")
    messages = trajectory["messages"]
    roles = [message["role"] for message in messages]
    targets = [index for index, role in enumerate(roles) if role == "assistant"]
    if (roles[:2] != ["system", "user"] or roles[-1] != "assistant"
            or set(roles[2:]) - {"assistant", "tool"} or messages[1]["content"] != ""
            or targets != supervision["assistant_message_indices"]):
        raise ValueError("scripted Swift requires an audio-only user turn and assistant-only labels")
    tools = trajectory["tools"]
    offered = {tool["name"] for tool in tools if tool["type"] == "function"}
    if len(offered) != len(tools):
        raise ValueError("scripted Swift requires uniquely named function tools")
    pending = []
    seen = set()
    for source in messages:
        role, text = source["role"], source["content"]
        if not isinstance(text, str) or _CONTROL_MARKUP.search(text):
            raise ValueError("source message contains unsupported control markup")
        if role == "assistant" and pending:
            raise ValueError("scripted tool round still has pending results")
        if "tool_calls" in source:
            if role != "assistant" or not source["tool_calls"]:
                raise ValueError("only an assistant message may make tool calls")
            for call in source["tool_calls"]:
                call_id = call["id"]
                if (not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", call_id) or call_id in seen
                        or call["name"] not in offered or not isinstance(call["arguments"], dict)):
                    raise ValueError("scripted tool call has an invalid ID, name or argument object")
                seen.add(call_id)
                pending.append(call_id)
        if role == "tool":
            if not pending or source["tool_call_id"] != pending.pop(0):
                raise ValueError("scripted results must follow their call order")
            load_object(text)
    if pending:
        raise ValueError("scripted tool trajectory ended before its results")
    return _render_swift_row(messages, tools, media_root / media["path"])


def export(args) -> dict:
    source = args.trajectories.read_bytes()
    if sha256(source) != args.trajectories_sha256:
        raise ValueError("reviewed scripted input does not match its digest")
    media_root = args.media_root.resolve(strict=True)
    rows = [convert(load_object(line), media_root) for line in source.splitlines()]
    if not rows:
        raise ValueError("no reviewed scripted tool records")
    output = b"".join(json_bytes(row) + b"\n" for row in rows)
    with args.out.open("xb") as stream:
        stream.write(output)
    return {"rows": len(rows), "swift_rows_sha256": sha256(output)}


def verify(args) -> dict:
    import torch

    if torch.version.cuda is not None or torch.cuda.is_available():
        raise RuntimeError("use the pinned CPU-only Swift format-check environment")
    from sophon_swift import swift_register
    from swift.model import get_model_processor
    from swift.template import get_template

    source = args.swift_rows.read_bytes()
    if sha256(source) != args.swift_rows_sha256:
        raise ValueError("scripted Swift export does not match its digest")
    model, processor = get_model_processor(
        str(args.model), model_type=swift_register.MODEL_TYPE, load_model=False, download_model=False, device_map="cpu",
    )
    if model is not None:
        raise RuntimeError("Swift format verification requires the processor alone")
    template = get_template(processor, template_type=swift_register.TEMPLATE_TYPE, max_length=2048)
    template.set_mode("train")
    counts = {"rows": 0, "native_calls": 0, "native_results": 0, "multi_round_rows": 0, "parallel_rows": 0}
    for line in source.splitlines():
        row = json.loads(line)
        packed = template.encode(row)
        tokens, labels = packed["input_ids"], packed["labels"]
        selected = [token for token, label in zip(tokens, labels, strict=True) if label != -100]
        full = processor.decode(tokens, skip_special_tokens=False)
        target = processor.decode(selected, skip_special_tokens=False)
        audio_positions = [index for index, token in enumerate(tokens) if token == swift_register.AUDIO_TOKEN_INDEX]
        if not audio_positions or any(labels[index] != -100 for index in audio_positions):
            raise ValueError("Swift audio spans must remain masked")
        expected_calls = [
            {"name": call["function"]["name"], "arguments": json.loads(call["function"]["arguments"])}
            for msg in row["messages"] for call in msg.get("tool_calls", [])
        ]
        actual_calls = [json.loads(match) for match in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", target, re.S)]
        expected_results = [json.loads(msg["content"]) for msg in row["messages"] if msg["role"] == "tool"]
        actual_results = [json.loads(match) for match in re.findall(r"<tool_response>\s*(.*?)\s*</tool_response>", full, re.S)]
        if (expected_calls != actual_calls or expected_results != actual_results or "<tool_response>" in target
                or sum(msg["loss"] for msg in row["messages"]) != target.count("<|im_end|>")):
            raise ValueError("native Swift assistant targets or masked results changed")
        counts["rows"] += 1
        counts["native_calls"] += len(actual_calls)
        counts["native_results"] += len(actual_results)
        counts["multi_round_rows"] += sum(bool(msg.get("tool_calls")) for msg in row["messages"]) > 1
        counts["parallel_rows"] += any(len(msg.get("tool_calls", [])) > 1 for msg in row["messages"])
    report = {"schema": "robit.sophon-swift-scripted-format.v1", "swift_rows_sha256": args.swift_rows_sha256, **counts}
    with args.out.open("xb") as stream:
        stream.write(json_bytes(report) + b"\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    generate = sub.add_parser("export")
    generate.add_argument("--trajectories", type=Path, required=True)
    generate.add_argument("--trajectories-sha256", required=True)
    generate.add_argument("--media-root", type=Path, required=True)
    generate.add_argument("--out", type=Path, required=True)
    check = sub.add_parser("verify")
    check.add_argument("--swift-rows", type=Path, required=True)
    check.add_argument("--swift-rows-sha256", required=True)
    check.add_argument("--model", type=Path, required=True)
    check.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(export(args) if args.mode == "export" else verify(args)))


if __name__ == "__main__":
    main()
