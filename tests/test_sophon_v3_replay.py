"""Replay tool results require a completed native response and a current speech turn."""

import asyncio
import importlib
import json
import time
from pathlib import Path

import httpx
import pytest


@pytest.fixture
def replay_tools(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/sophon-omni-native"))
    module = importlib.import_module("replay_duplex_v3")
    definitions = [{
        "name": "order", "parameters": {
            "type": "object", "properties": {"id": {"type": "string"}},
            "required": ["id"], "additionalProperties": False,
        },
    }]
    tools = module.ReplayTools("http://127.0.0.1:18822", definitions, {"order": lambda id: {"found": id}}, "fast")
    return tools


def test_v3_dropped_drafts_and_completed_calls(replay_tools):
    async def exercise():
        outputs = []

        def handler(request):
            outputs.append(json.loads(request.content))
            return httpx.Response(200)

        def queue_call(call_id, args):
            replay_tools.queue([{
                "type": "tool_call", "name": "order", "call_id": call_id,
                "arguments": args, "t": time.time(),
            }], time.monotonic())

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            queue_call("draft", {"id": "A0"})
            replay_tools.observe({"type": "response.created"}, 0.1)
            replay_tools.observe({"type": "response.speak"}, 0.2)
            queue_call("call1", {"id": "ABC123"})
            queue_call("call2", {"id": 999})
            await replay_tools.send_committed_results(client, time.monotonic() - 1)
            assert not outputs
            replay_tools.observe({"type": "response.done", "response": {"status": "completed"}}, 0.3)
            await replay_tools.send_committed_results(client, time.monotonic() - 1)
            assert [item["call_id"] for item in outputs] == ["call1", "call2"]
            assert [item["speak"] for item in outputs] == [False, True]
            assert json.loads(outputs[0]["output"]) == {"found": "ABC123"}
            assert json.loads(outputs[1]["output"])["status"] == "error"
            assert replay_tools.calls[0]["status"] == "pending"

    asyncio.run(exercise())


@pytest.mark.parametrize("interruption_during_response", [False, True])
def test_v3_interruption_prevents_stale_reinjection(replay_tools, interruption_during_response):
    async def exercise():
        def unexpected_dispatch(_request):
            pytest.fail("an interrupted response attempted to send a tool result")

        replay_tools.observe({"type": "response.created"}, 0.1)
        replay_tools.observe({"type": "response.speak"}, 0.2)
        replay_tools.queue([{
            "type": "tool_call", "name": "order", "call_id": "one",
            "arguments": {"id": "ABC123"}, "t": time.time(),
        }], time.monotonic())
        if not interruption_during_response:
            replay_tools.observe({"type": "response.done"}, 0.3)
        replay_tools.observe({"type": "input_audio_buffer.speech_started"}, 0.4)
        replay_tools.observe({"type": "input_audio_buffer.speech_stopped"}, 0.5)
        if interruption_during_response:
            replay_tools.observe({"type": "response.done"}, 0.6)
        async with httpx.AsyncClient(transport=httpx.MockTransport(unexpected_dispatch)) as client:
            await replay_tools.send_committed_results(client, time.monotonic() - 1)

    asyncio.run(exercise())
