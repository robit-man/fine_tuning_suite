"""Decode the supported backbones' native assistant output into typed events."""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass
from typing import Any, Literal

MAX_ASSISTANT_TEXT_CHARS = 65_536


class NativeAssistantFormatError(ValueError):
    """The model finished a response that its native assistant codec could not read."""


@dataclass(frozen=True)
class NativeToolCall:
    id: str
    name: str
    arguments: dict[str, Any]

    def as_message_call(self) -> dict:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }


@dataclass(frozen=True)
class NativeAssistantTurn:
    text: str
    calls: tuple[NativeToolCall, ...]
    disposition: Literal["ignored", "intentional_repeat", "progress", "clarification"] | None = None

    def as_message(self) -> dict:
        return {
            "role": "assistant", "content": self.text,
            "tool_calls": [call.as_message_call() for call in self.calls],
        }


def _unique_object(pairs: list[tuple]) -> dict:
    fields: dict = {}
    for key, value in pairs:
        if key in fields:
            raise ValueError("tool call contains a duplicate JSON member")
        fields[key] = value
    return fields


def _reject_nonfinite(value: str) -> None:
    raise ValueError(f"tool call contains a non-finite value ({value})")


_JSON = json.JSONDecoder(object_pairs_hook=_unique_object, parse_constant=_reject_nonfinite)
_CONTROL = re.compile(r"<\||</?(?:tool_call|tool_response|function|parameter|think)\b", re.IGNORECASE)
_QWEN_CONTROL = re.compile(r"<think>|<tool_call>|<\|(?:im_end|endoftext)\|>")
_INKLING_HEADER = "<|message_model|>"
_INKLING_END = "<|end_message|>"
_INKLING_STOP = "<|content_model_end_sampling|>"
_INKLING_PAYLOAD = re.compile(
    r"(?P<name>[A-Za-z0-9_.-]*)<\|content_(?P<kind>text|thinking|invoke_tool_json)\|>"
)


def _tool_call(value: dict, arguments_field: str, *, header_name: str = "") -> NativeToolCall:
    if not isinstance(value, dict) or set(value) != {"name", arguments_field}:
        raise ValueError("invalid native tool call fields")
    name, arguments = value["name"], value[arguments_field]
    if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", name):
        raise ValueError("invalid native tool name")
    if header_name and header_name != name:
        raise ValueError("Inkling tool header conflicts with its JSON name")
    if not isinstance(arguments, dict):
        raise ValueError("native tool call arguments must be a JSON object")
    return NativeToolCall(f"call_{uuid.uuid4().hex}", name, arguments)


def _json_block(text: str, end: str) -> tuple[dict, str]:
    candidate = text.lstrip()
    try:
        payload, consumed = _JSON.raw_decode(candidate)
    except RecursionError as exc:
        raise ValueError("native tool call exceeds JSON nesting limits") from exc
    if consumed > 16_384:
        raise ValueError("native tool call exceeds the argument limit")
    tail = candidate[consumed:].lstrip()
    if not tail.startswith(end):
        raise ValueError("native tool call has no closing delimiter")
    return payload, tail[len(end):]


def _decode_qwen(raw: str) -> NativeAssistantTurn:
    # Qwen3-4B-Instruct-2507 uses the same Hermes delimiters as Sophon.
    # Accept only closed calls so a canceled generation cannot become a call.
    visible: list[str] = []
    calls: list[NativeToolCall] = []
    while match := _QWEN_CONTROL.search(raw):
        visible.append(raw[:match.start()])
        marker, raw = match.group(), raw[match.end():]
        if marker == "<tool_call>":
            payload, raw = _json_block(raw, "</tool_call>")
            calls.append(_tool_call(payload, "arguments"))
        elif marker == "<think>":
            _, close, raw = raw.partition("</think>")
            if not close:
                raise ValueError("unclosed reasoning block")
        else:
            if raw.strip():
                raise ValueError("unexpected data after Qwen end-of-turn token")
            break
    visible.append(raw)
    return NativeAssistantTurn("".join(visible).strip(), tuple(calls))


def _decode_inkling(raw: str) -> NativeAssistantTurn:
    # Inkling's pinned renderer and llama.cpp parser use role-prefixed blocks.
    visible: list[str] = []
    calls: list[NativeToolCall] = []
    raw = raw.strip()
    while raw and raw != _INKLING_STOP:
        if not raw.startswith(_INKLING_HEADER):
            raise ValueError("expected an Inkling model block")
        raw = raw[len(_INKLING_HEADER):]
        match = _INKLING_PAYLOAD.match(raw)
        if match is None:
            raise ValueError("unknown Inkling model block")
        raw = raw[match.end():]
        if match["kind"] == "invoke_tool_json":
            payload, raw = _json_block(raw, _INKLING_END)
            calls.append(_tool_call(payload, "args", header_name=match["name"]))
        else:
            content, end, raw = raw.partition(_INKLING_END)
            if match["name"] or not end:
                raise ValueError("invalid or incomplete Inkling model block")
            if match["kind"] == "text":
                visible.append(content)
        raw = raw.lstrip()
    return NativeAssistantTurn("\n".join(visible).strip(), tuple(calls))


_DECODERS = {"qwen3": _decode_qwen, "inkling2_loop_text": _decode_inkling}


def decode_native_turn(architecture: str, raw: str) -> NativeAssistantTurn:
    """Parse a completed generation without exposing thinking or tool syntax as text."""
    if len(raw) > MAX_ASSISTANT_TEXT_CHARS:
        raise ValueError("native model output exceeds the turn limit")
    if architecture not in _DECODERS:
        raise ValueError(f"no native output parser for {architecture}")
    return validate_visible_turn(_DECODERS[architecture](raw))


def validate_visible_turn(turn: NativeAssistantTurn) -> NativeAssistantTurn:
    """Reject control markup in text received from any native parser."""
    if len(turn.text) > MAX_ASSISTANT_TEXT_CHARS:
        raise ValueError("native model output exceeds the turn limit")
    if _CONTROL.search(turn.text):
        raise ValueError("control markup in native assistant text")
    return turn
