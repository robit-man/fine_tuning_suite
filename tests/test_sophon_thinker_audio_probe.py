"""The original Thinker control reinjects its native call in text-only mode."""

import importlib
import json
from pathlib import Path

import httpx


def test_thinker_probe_preserves_audio_and_call_identity(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/sophon-omni-native"))
    module = importlib.import_module("probe_sophon_thinker_audio_tools")
    original_client = httpx.Client
    requests = []

    def handle(request):
        payload = json.loads(request.content)
        requests.append(payload)
        assert payload["modalities"] == ["text"]
        if len(requests) == 1:
            message = {
                "content": "<think>private reasoning</think>I'll check.",
                "tool_calls": [{"id": "call_test", "function": {"name": "get_weather", "arguments": '{"city":"Melbourne"}'}}],
            }
        else:
            assert payload["messages"][:2] == requests[0]["messages"]
            assistant, result = payload["messages"][-2:]
            assert assistant["content"] == "I'll check."
            assert assistant["tool_calls"][0]["id"] == result["tool_call_id"] == "call_test"
            assert json.loads(result["content"])["forecast"] == "light rain"
            message = {"content": "Melbourne will have light rain."}
        return httpx.Response(200, json={"choices": [{"message": message}], "usage": {}})

    monkeypatch.setattr(module.httpx, "Client", lambda **kwargs: original_client(transport=httpx.MockTransport(handle), **kwargs))
    report = module.probe("http://127.0.0.1:18828/v1/chat/completions", "sophon4b", b"fixture")
    assert report["passed"] and report["result_reinjected_call_id"] == "call_test"
