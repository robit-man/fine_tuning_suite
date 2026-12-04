"""Test native audio-conditioned tools at Sophon's text-output stage."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import time
from dataclasses import asdict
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


def probe(url: str, model: str, audio: bytes) -> dict:
    fixture = MELBOURNE
    tools = [{"type": "function", "function": {key: value for key, value in tool.items() if key != "type"}} for tool in fixture["tools"]]
    messages = [
        {"role": "system", "content": fixture["instructions"]},
        {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": base64.b64encode(audio).decode(), "format": "wav"}}]},
    ]
    report = {
        "mode": "native_audio_to_text_only", "model": model, "audio_sha256": hashlib.sha256(audio).hexdigest(),
        "tools": tools, "tool_result_fixture": fixture["result"], "passed": False,
    }
    with httpx.Client(timeout=150, trust_env=False) as client:
        first = report["initial"] = request(client, url, model, messages, tools)
        calls = first.get("native_calls", [])
        if len(calls) != 1:
            return report
        call = NativeToolCall(**calls[0])
        city = call.arguments.get("city")
        if (call.name != fixture["expected_name"] or call.arguments.keys() != {"city"}
                or not isinstance(city, str) or city.strip().casefold() != "melbourne"):
            return report
        attached_call = call.as_message_call()
        attached_call["function"]["arguments"] = json.dumps(call.arguments)
        messages.extend([
            {"role": "assistant", "content": first["visible_text"], "tool_calls": [attached_call]},
            {"role": "tool", "tool_call_id": call.id, "content": json.dumps(fixture["result"])},
        ])
        report["result_reinjected_call_id"] = call.id
        final = report["continuation"] = request(client, url, model, messages, tools)
        visible = final.get("visible_text", "").casefold()
        report["passed"] = final.get("native_calls") == [] and "light rain" in visible
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chat-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    endpoint = urlsplit(args.chat_url)
    if endpoint.scheme != "http" or endpoint.hostname not in {"127.0.0.1", "::1", "localhost"} or endpoint.username is not None:
        parser.error("the Thinker endpoint must be on loopback")
    report = probe(args.chat_url, args.model, args.wav.read_bytes())
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps({"model": args.model, "passed": report["passed"], "observed_calls": len(report["initial"].get("native_calls", []))}))


if __name__ == "__main__":
    main()
