"""The original Thinker control reinjects its native call in text-only mode."""

import importlib
import json
from pathlib import Path

import httpx
import pytest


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


@pytest.mark.parametrize(("argument", "expected_pass"), [(19, True), ("19", False), (True, False)])
def test_thinker_holdout_checks_native_argument_types(monkeypatch, argument, expected_pass):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/sophon-omni-native"))
    module = importlib.import_module("probe_sophon_thinker_audio_tools")
    fixture = importlib.import_module("prepare_sophon_audio_tool_holdout")
    original_client = httpx.Client
    requests = []

    def handle(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 1:
            message = {"tool_calls": [{
                "id": "call_multiply", "function": {
                    "name": "multiply", "arguments": json.dumps({"left": argument, "right": 7}),
                },
            }]}
        else:
            assert json.loads(payload["messages"][-1]["content"]) == {"product": 133}
            message = {"content": "The product is 133."}
        return httpx.Response(200, json={"choices": [{"message": message}], "usage": {}})

    monkeypatch.setattr(module.httpx, "Client", lambda **kwargs: original_client(transport=httpx.MockTransport(handle), **kwargs))
    report = module.probe("http://localhost:18828/v1/chat/completions", "sophon4b", b"fixture", {
        "instructions": fixture.CALCULATOR, "tools": [fixture.MULTIPLY], "expected_name": "multiply",
        "expected_arguments": {"left": 19, "right": 7}, "result": {"product": 133}, "required_phrases": ["133"],
    })
    assert report["passed"] is expected_pass
    assert len(requests) == (2 if expected_pass else 1)


def test_thinker_holdout_no_tool_case_checks_stop_and_visible_text(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/sophon-omni-native"))
    module = importlib.import_module("probe_sophon_thinker_audio_tools")
    monkeypatch.setattr(module, "request", lambda *args: {
        "native_calls": [], "visible_text": "Please repeat that.", "response": {"finish_reason": "stop"},
    })
    report = module.probe("http://localhost:18828/v1/chat/completions", "sophon4b", b"silence", {
        "instructions": "Ask the user to repeat a silent recording.", "tools": [], "expected_name": None,
        "required_phrases": ["repeat"],
    })
    assert report["passed"]
    assert "continuation" not in report
    assert not module.answer_matches({"native_calls": [], "visible_text": "1133"}, ["133"])
    assert not module.answer_matches({**report["initial"], "response": {"finish_reason": "length"}}, ["repeat"])
