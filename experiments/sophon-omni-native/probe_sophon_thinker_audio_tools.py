"""Test native audio-conditioned tools at Sophon's text-output stage."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import time
from dataclasses import asdict
from functools import partial
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from probe_native_tool import MELBOURNE
from training_suite.models.native_turn import NativeToolCall, decode_native_turn


def parse_message(message: dict) -> tuple[str, tuple[NativeToolCall, ...]]:
    if message.get("audio"):
        raise ValueError("text-only Thinker control returned an audio payload")
    turn = decode_native_turn("qwen3", message.get("content") or "")
    if not message.get("tool_calls"):
        return turn.text, turn.calls
    if turn.calls:
        raise ValueError("tool calls arrived through two independent output channels")
    calls = tuple(NativeToolCall(
        call["id"], call["function"]["name"], json.loads(call["function"]["arguments"]),
    ) for call in message["tool_calls"])
    if any(not isinstance(call.arguments, dict) or not isinstance(call.id, str) or not call.id for call in calls):
        raise ValueError("invalid tool call identity or arguments")
    return turn.text, calls


def request(client, url, model, messages, tools) -> dict:
    start = time.monotonic()
    response = client.post(url, json={
        "model": model, "messages": messages, "tools": tools, "tool_choice": "auto",
        "modalities": ["text"], "temperature": 0, "seed": 42, "max_tokens": 240,
    })
    if response.is_error:
        return {"http": response.status_code, "error": response.text[:1_024]}
    raw = response.json()
    choice = raw["choices"][0]
    record = {"elapsed_ms": 1_000 * (time.monotonic() - start), "response": choice, "usage": raw["usage"]}
    try:
        visible, calls = parse_message(choice["message"])
        record.update({"visible_text": visible, "native_calls": [asdict(call) for call in calls]})
    except ValueError as error:
        record["invalid_native_output"] = str(error)
    return record


def match_argument(observed, expected) -> bool:
    if type(observed) is not type(expected):
        return False
    if isinstance(expected, str):
        return observed.strip().casefold() == expected.strip().casefold()
    return observed == expected


def answer_matches(round_result: dict, required_phrases: list[str]) -> bool:
    visible = round_result.get("visible_text", "").casefold()
    return (
        round_result.get("native_calls") == []
        and round_result.get("response", {}).get("finish_reason") != "length"
        and all(re.search(rf"(?<!\w){re.escape(phrase.casefold())}(?!\w)", visible) for phrase in required_phrases)
    )


def probe_rounds(run_round, model: str, audio: bytes, fixture: dict | None = None) -> dict:
    if fixture is None:
        fixture = {**MELBOURNE, "required_phrases": ["light rain"]}
    required_phrases = fixture["required_phrases"]
    if not isinstance(required_phrases, list) or not required_phrases or any(
        not isinstance(phrase, str) or not phrase.strip() for phrase in required_phrases
    ):
        raise ValueError("the fixture must specify its required answer phrases")
    tools = [{"type": "function", "function": {key: value for key, value in tool.items() if key != "type"}} for tool in fixture["tools"]]
    messages = [
        {"role": "system", "content": fixture["instructions"]},
        {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": base64.b64encode(audio).decode(), "format": "wav"}}]},
    ]
    report = {
        "mode": "native_audio_to_text_only", "model": model, "audio_sha256": hashlib.sha256(audio).hexdigest(),
        "tools": tools, "tool_result_fixture": fixture.get("result"), "passed": False,
        "expected_tool_name": fixture["expected_name"], "expected_arguments": fixture.get("expected_arguments"),
        "required_phrases": required_phrases,
    }
    first = report["initial"] = run_round(messages, tools)
    if fixture["expected_name"] is None:
        report["passed"] = answer_matches(first, required_phrases)
        return report
    calls = first.get("native_calls", [])
    if len(calls) != 1 or first.get("response", {}).get("finish_reason") == "length":
        return report
    call = NativeToolCall(**calls[0])
    expected = fixture["expected_arguments"]
    if (call.name != fixture["expected_name"] or call.arguments.keys() != expected.keys()
            or not all(match_argument(call.arguments[key], value) for key, value in expected.items())):
        return report
    attached_call = call.as_message_call()
    attached_call["function"]["arguments"] = json.dumps(call.arguments)
    messages.extend([
        {"role": "assistant", "content": first["visible_text"], "tool_calls": [attached_call]},
        {"role": "tool", "tool_call_id": call.id, "content": json.dumps(fixture["result"])},
    ])
    report["result_reinjected_call_id"] = call.id
    final = report["continuation"] = run_round(messages, tools)
    report["passed"] = answer_matches(final, required_phrases)
    return report


def probe(url: str, model: str, audio: bytes, fixture: dict | None = None) -> dict:
    with httpx.Client(timeout=150, trust_env=False) as client:
        return probe_rounds(partial(request, client, url, model), model, audio, fixture)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chat-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--scenario", type=Path, help="pinned tool fixture and required answer phrases")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    endpoint = urlsplit(args.chat_url)
    if endpoint.scheme != "http" or endpoint.hostname not in {"127.0.0.1", "::1", "localhost"} or endpoint.username is not None:
        parser.error("the Thinker endpoint must be on loopback")
    fixture = json.loads(args.scenario.read_text()) if args.scenario else None
    report = probe(args.chat_url, args.model, args.wav.read_bytes(), fixture)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"model": args.model, "passed": report["passed"], "observed_calls": len(report["initial"].get("native_calls", []))}))


if __name__ == "__main__":
    main()
