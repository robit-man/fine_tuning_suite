"""Render reviewed acoustic tool trajectories as native assistant targets."""

from __future__ import annotations

from training_suite.datasets.sophon_tool_trajectories import RECORD_SCHEMA
from training_suite.models.native_turn import NativeToolCall
from training_suite.training.acoustic_projection import AcousticExample


def acoustic_tool_examples(record: dict, features, *, partition: str = "train") -> list[AcousticExample]:
    """Keep tool responses and audio in context while supervising assistant steps."""
    supervision = record["supervision"]
    if (
        partition not in {"train", "validation"} or record["schema"] != RECORD_SCHEMA or record["split"] != partition
        or not record["provenance"].get("judged") or not supervision.get("requires_audio")
        or [item["kind"] for item in record["media"]] != ["audio"]
    ):
        raise ValueError("expected a reviewed single-audio training trajectory")

    tools = []
    for definition in record["tools"]:
        if definition.get("type") != "function":
            raise ValueError("acoustic supervision requires functional tool definitions")
        tools.append({"type": "function", "function": {
            key: definition[key] for key in ("name", "description", "parameters") if key in definition
        }})
    tool_names = {tool["function"]["name"] for tool in tools}
    if not tools or len(tool_names) != len(tools):
        raise ValueError("acoustic supervision requires distinct declared tools")

    targets = supervision["assistant_message_indices"]
    if not targets or sorted(set(targets)) != targets:
        raise ValueError("assistant targets must be distinct and ordered")
    messages = []
    examples = []
    audio_index = None
    pending = set()
    seen_calls = set()
    for index, message in enumerate(record["messages"]):
        role, content = message["role"], message["content"]
        if role not in {"system", "user", "assistant", "tool"} or not isinstance(content, str):
            raise ValueError("expected a known role and text content in an acoustic trajectory")
        native = {"role": role, "content": content}
        if role == "user":
            if audio_index is not None:
                raise ValueError("the single audio span has more than one candidate user message")
            audio_index = index
        elif role == "assistant" and message.get("tool_calls"):
            if pending:
                raise ValueError("a call round is missing its tool result")
            calls = []
            for call in message["tool_calls"]:
                if call["name"] not in tool_names or not isinstance(call["arguments"], dict):
                    raise ValueError("tool call does not match its declaration")
                if call["id"] in seen_calls:
                    raise ValueError("duplicate tool call ID")
                calls.append(NativeToolCall(call["id"], call["name"], call["arguments"]).as_message_call())
                pending.add(call["id"])
                seen_calls.add(call["id"])
            native["tool_calls"] = calls
        elif role == "tool":
            call_id = message["tool_call_id"]
            if call_id not in pending:
                raise ValueError("tool result does not match a pending tool call")
            pending.remove(call_id)
            native["tool_call_id"] = call_id
            native["content"] = content.replace("<", r"\u003c").replace(">", r"\u003e")

        if index in targets:
            if role != "assistant" or audio_index is None:
                raise ValueError("a supervised assistant message must follow the acoustic input")
            response = native if native.get("tool_calls") else content
            examples.append(AcousticExample(messages[:], response, features, tools=tools, audio_index=audio_index))
        messages.append(native)

    if len(examples) != len(targets) or pending:
        raise ValueError("acoustic supervision has incomplete responses or tool results")
    return examples
