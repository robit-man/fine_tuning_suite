"""Replay tool results require a completed native response and a current speech turn."""

import asyncio
import importlib
import json
import os
import tempfile
import time
import wave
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


def test_v3_mock_dispatch_applies_wrapper_default_without_changing_raw_args(replay_tools):
    def add_to_cart(product_id, quantity):
        return {"product_id": product_id, "quantity": quantity}

    definitions = [{"name": "cart", "parameters": {
        "type": "object", "required": ["product_id"],
        "properties": {"product_id": {"type": "string"}, "quantity": {"type": "integer", "default": 1}},
    }}]
    tools = type(replay_tools)("http://127.0.0.1:18822", definitions, {"cart": add_to_cart}, "fast")
    tools.queue([
        {"type": "tool_call", "call_id": "default", "name": "cart", "arguments": {"product_id": "A"}, "t": time.time()},
        {"type": "tool_call", "call_id": "explicit", "name": "cart", "arguments": {"product_id": "A", "quantity": 2}, "t": time.time()},
    ], time.monotonic())
    omitted, explicit = tools.calls
    assert tools.mock_output(omitted) == {"product_id": "A", "quantity": 1}
    assert omitted["args"] == {"product_id": "A"}
    assert omitted["applied_defaults"] == {"quantity": 1}
    assert omitted["mock_signature_bound"]
    assert tools.mock_output(explicit) == {"product_id": "A", "quantity": 2}
    assert "applied_defaults" not in explicit


def test_v3_deployed_client_keeps_later_tools_and_does_not_mix_playback_clocks(replay_tools, monkeypatch):
    probe_path = Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"
    monkeypatch.syspath_prepend(str(probe_path))
    replay = importlib.import_module("replay_prism_duplex_v3")
    audio = importlib.import_module("score_duplex_v3_audio")
    events = [
        {"type": "client.trace_session", "elapsed_ms": 0},
        {"type": "playback.acknowledged", "elapsed_ms": 300},
        {"type": "response.tool.call", "elapsed_ms": 500, "id": "a", "name": "order", "arguments": {"id": "A"}},
        {"type": "tool.result", "elapsed_ms": 750, "id": "a", "name": "order", "status": "ok",
         "data": {"structuredContent": {"found": "A"}}},
        {"type": "response.text.final", "elapsed_ms": 900},
        {"type": "response.cancel", "elapsed_ms": 1000},
        {"type": "playback.acknowledged", "elapsed_ms": 1200},
    ]
    receipt = replay.playback_receipt(events, replay_tools)
    assert receipt["tool_bridge_connected"] and receipt["playback_acknowledgments"] == 2
    assert receipt["calls"][0]["result"] == {"found": "A"}
    assert receipt["calls"][0]["result_sent_s"] == 0.75
    timing = audio.timing(receipt, [{"start_s": 1.5}])
    assert timing["first_recognized_word_s"] == 1.5 and timing["first_observed_tool_s"] == 0.5
    assert timing["first_word_minus_server_stop_s"] is None and timing["tool_result_word_windows"] == []
    assert timing["observed_cancellations"] == 1


def test_v3_ornith_requires_unique_fixture_receipt_and_current_native_commit(monkeypatch):
    probe_path = Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"
    monkeypatch.syspath_prepend(str(probe_path))
    bridge = importlib.import_module("ornith_duplex_v3_portal")
    calls = [{"name": "search_flights", "id_sha256": "decision"}]
    rows = [
        {"event": "turn_committed", "generation": 2, "monotonic_us": 100},
        {"event": "voice_native_decision", "generation": 2, "monotonic_us": 110, "committed": True,
         "tool_choice": "auto", "calls": calls},
        {"event": "tool_call", "generation": 2, "monotonic_us": 115, "calls": calls},
        {"event": "tool_result", "generation": 2, "monotonic_us": 235, "id_sha256": "decision",
         "name": "search_flights", "status": "ok"},
    ]
    arguments = {"destination": "Seattle", "date": "May 8"}
    receipt = {"function": "search_flights", "args": arguments, "mock_result": {"status": "success"},
               "schema_valid": True, "start_monotonic_ns": 114_000, "result_monotonic_ns": 233_000}
    result = bridge.link_native_results(rows, [receipt], {"search_flights"}, 99_000)
    assert [(call["function"], call["args"]) for call in result["calls"]] == [("search_flights", arguments)]
    call, = result["calls"]
    assert call["observed_s"] < call["native_call_log_received_s"] < call["result_sent_s"]
    duplicate = bridge.link_native_results(rows, [receipt, receipt], {"search_flights"}, 99_000)
    assert duplicate["calls"] == [] and duplicate["unlinked_fixture_receipts"] == [0, 1]
    cancelled = [*rows[:-1], {"event": "barge_in", "generation": 2, "monotonic_us": 201}, rows[-1]]
    fenced = bridge.link_native_results(cancelled, [receipt], {"search_flights"}, 99_000)
    assert fenced["calls"] == [] and len(fenced["unlinked_native_calls"]) == 1


def test_v3_ornith_links_parallel_fixture_receipts_by_call_id(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"))
    bridge = importlib.import_module("ornith_duplex_v3_portal")
    name = "get_exchange_rate"
    calls = [{"name": name, "id_sha256": digest} for digest in ("a" * 64, "b" * 64)]
    events = [
        {"event": "turn_committed", "generation": 4, "monotonic_us": 100},
        {"event": "voice_native_decision", "generation": 4, "monotonic_us": 110,
         "committed": True, "tool_choice": "auto", "calls": calls},
        {"event": "tool_call", "generation": 4, "monotonic_us": 120, "calls": calls},
        *({"event": "tool_result", "generation": 4, "monotonic_us": 230,
           "name": name, "status": "ok", "id_sha256": call["id_sha256"]} for call in calls),
    ]
    amounts = (50, 100)
    receipts = [{
        "function": name, "args": {"amount": amount}, "mock_result": {"converted_amount": amount * 0.9},
        "arguments_sha256": bridge.argument_digest({"amount": amount}), "schema_valid": True,
        "start_monotonic_ns": 114_000, "result_monotonic_ns": 215_000,
        "native_call_id_sha256": call["id_sha256"],
    } for call, amount in zip(calls, amounts, strict=True)]
    matched = bridge.link_native_results(events, receipts[::-1], {name}, 99_000, require_call_ids=True)
    assert [call["args"]["amount"] for call in matched["calls"]] == list(amounts)
    assert matched["unlinked_native_calls"] == matched["unlinked_fixture_receipts"] == []

    without_ids = [{key: value for key, value in receipt.items() if key != "native_call_id_sha256"}
                   for receipt in receipts]
    unlinked = bridge.link_native_results(events, without_ids, {name}, 99_000, require_call_ids=True)
    assert unlinked["calls"] == []
    assert unlinked["unlinked_fixture_receipts"] == [0, 1]
    duplicated = bridge.link_native_results(events, [*receipts, receipts[0]], {name}, 99_000, require_call_ids=True)
    assert [call["args"]["amount"] for call in duplicated["calls"]] == [100]


def test_v3_isolated_client_uses_a_short_socket_when_tmpdir_is_long(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"))
    bridge = importlib.import_module("ornith_duplex_v3_portal")
    long_tmp = tmp_path / ("long-path-" * 12)
    long_tmp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(long_tmp))

    sockets, stopped = [], []
    relay = object()

    def open_relay(command, *, start_new_session):
        endpoint = Path(command[1].removeprefix("UNIX-LISTEN:").split(",")[0])
        assert start_new_session and len(os.fsencode(endpoint)) < bridge.UNIX_SOCKET_PATH_BYTES
        sockets.append(endpoint)
        return relay

    monkeypatch.setattr(bridge.subprocess, "Popen", open_relay)
    monkeypatch.setattr(bridge, "stop_relay", stopped.append)
    monkeypatch.setattr(Path, "is_socket", lambda path: path in sockets)

    with bridge.isolated_client_command(["fixture"], tmp_path, [23871]) as invocation:
        endpoint, = sockets
        assert endpoint.parent.parent == Path("/tmp")
        assert not endpoint.is_relative_to(long_tmp)
        assert str(endpoint) in invocation and str(endpoint.parent) in invocation
        assert str(tmp_path) in invocation

    assert stopped == [relay]
    assert not endpoint.parent.exists() and not any(long_tmp.iterdir())


def test_v3_audio_checks_recorded_waveform_rate_against_its_receipt(replay_tools, tmp_path):
    audio = importlib.import_module("score_duplex_v3_audio")
    capture = tmp_path / "output.wav"
    with wave.open(str(capture), "wb") as stream:
        stream.setparams((1, 2, 16_000, 0, "NONE", "not compressed"))
    assert audio.transcribe(None, capture, 16_000) == []
    with pytest.raises(ValueError, match="unexpected v3 capture format"):
        audio.transcribe(None, capture, 24_000)


def test_v3_native_trace_retains_arguments_and_requires_a_linked_mcp_result(replay_tools):
    module = importlib.import_module("replay_duplex_v3")
    first = {"type": "response.tool.call", "id": "call-a", "name": "order",
             "arguments": {"id": "ABC123"}, "time_s": 0.5}
    result = {"type": "tool.result", "id": "call-a", "name": "order", "status": "ok",
              "data": {"content": [], "structuredContent": {"found": "ABC123"}}, "time_s": 1.0}
    cancelled = {"type": "tool.result", "id": "call-a", "name": "order", "status": "cancelled", "time_s": 1.0}
    final = {"type": "response.text.final", "text": "The order was found.", "time_s": 1.2}
    calls, captions = module.native_trace([first, result, final], replay_tools)
    assert calls == [{
        "call_id": "call-a", "function": "order", "args": {"id": "ABC123"}, "observed_s": 0.5,
        "schema_valid": True, "status": "result_delivered", "result_sent_s": 1.0, "result": {"found": "ABC123"},
    }]
    assert captions == [{"text": "The order was found.", "time_s": 1.2}]
    assert module.native_trace([first, cancelled], replay_tools)[0][0]["status"] == "cancelled"
    with pytest.raises(ValueError, match="match its original call"):
        module.native_trace([first, {**result, "id": "different"}], replay_tools)


def test_v3_mock_dispatch_rejects_unbindable_call_without_executing_mock(replay_tools):
    def mock(id, undeclared_required_argument):
        pytest.fail("an unbindable call reached the mock")

    definitions = [{"name": "order", "parameters": {
        "type": "object", "required": ["id"], "properties": {"id": {"type": "string"}},
    }}]
    tools = type(replay_tools)("http://127.0.0.1:18822", definitions, {"order": mock}, "fast")
    tools.queue([
        {"type": "tool_call", "call_id": "inconsistent", "name": "order", "arguments": {"id": "A"}, "t": time.time()},
    ], time.monotonic())
    call = tools.calls[0]
    assert call["schema_valid"]
    assert tools.mock_output(call) == {"status": "error", "message": "Unknown tool or invalid arguments"}
    assert call["mock_signature_bound"] is False
    assert call["args"] == {"id": "A"}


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
