import asyncio
import json
import os
import sys
import wave
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("mcp")
pytest.importorskip("websockets")
pytest.importorskip("torch")

from mcp import StdioServerParameters
from websockets.exceptions import ConnectionClosedError
from websockets.frames import Close

from test_native_turn_runtime import ScriptedBackplane
from training_suite.models.native_turn import decode_native_turn
from training_suite.sophon_acoustic_session import AcousticTurnSession
from training_suite.sophon_acoustic_websocket import AcousticWebSocketSession, serve_acoustic_websocket
from training_suite.sophon_mcp import open_local_mcp_tools
from training_suite.sophon_runtime import NativeTurnRuntime

PROBES = Path(__file__).resolve().parents[1] / "experiments/sophon-omni-native"
sys.path.insert(0, str(PROBES))
from native_tool_holdout import CASES, PROMPT, sandbox_configuration, score  # noqa: E402
import native_tool_holdout  # noqa: E402
import native_tool_holdout_mcp  # noqa: E402
from probe_native_acoustic_websocket import read_pcm_fixture, replay  # noqa: E402
from probe_native_tool_transcripts import chain_phase, run_case  # noqa: E402


def case_with_id(identifier):
    _, _, _, _, calls, phrases = next(row for row in CASES if row[0] == identifier)
    return {"calls": calls, "final_phrase_groups": phrases}


def test_venue_catalog_adds_local_receipts_and_rejects_duplicate_entries(tmp_path, monkeypatch):
    from copy import deepcopy

    monkeypatch.setattr(native_tool_holdout_mcp, "TOOL_TABLES", deepcopy(native_tool_holdout_mcp.TOOL_TABLES))
    record = {"name": "Example Clock Gallery", "site_code": "fixture-clock", "district": "South Gate", "opening_time": "8:30 AM"}
    catalog = tmp_path / "venues.json"
    catalog.write_text(json.dumps({"venues": [record, record]}))
    with pytest.raises(ValueError, match="collides"):
        native_tool_holdout_mcp.load_venue_catalog(catalog)
    assert "fixture-clock" not in native_tool_holdout_mcp.TOOL_TABLES["get_opening_hours"][2]
    catalog.write_text(json.dumps({"venues": [record]}))
    native_tool_holdout_mcp.load_venue_catalog(catalog)
    assert native_tool_holdout_mcp.TOOL_TABLES["lookup_site"][2][record["name"].casefold()]["site_code"] == "fixture-clock"
    assert native_tool_holdout_mcp.TOOL_TABLES["get_opening_hours"][2]["fixture-clock"] == {"opening_time": "8:30 AM"}
    assert "copper-heron" in native_tool_holdout_mcp.TOOL_TABLES["get_opening_hours"][2]


def test_strict_tool_score_rejects_wrong_calls_batched_rounds_and_fake_result():
    case = case_with_id("linden")
    events = []
    for i, step in enumerate(case["calls"]):
        events.extend([
            {"type": "response.tool.call", "id": str(i), "name": step["name"], "arguments": step["arguments"].copy()},
            {"type": "tool.result", "id": str(i), "name": step["name"], "status": "ok",
             "data": {"structuredContent": step["structured"].copy()}},
        ])
    events.append({"type": "response.text.final", "text": "The site opens at 10:30 a.m."})
    good = {"events": events, "turn_status": "ok", "precommit_output_empty": True,
            "first_nonsilent_client_pcm_ms": 600}
    assert score(case, good)["passed"]
    batch = {**good, "events": [events[0], events[2], events[1], *events[3:]]}
    assert not score(case, batch)["checks"]["exact_tool_order_and_count"]
    events[2]["arguments"]["site_code"] = 123
    assert not score(case, good)["checks"]["typed_arguments"]
    events[2]["arguments"]["site_code"] = "copper-heron"
    events[3]["data"]["structuredContent"]["opening_time"] = "something else"
    assert not score(case, good)["checks"]["linked_successful_results"]
    silent = case_with_id("silence")
    assert not score(silent, good)["checks"]["exact_tool_order_and_count"]
    clarification = {**good, "events": [{"type": "response.text.final", "text": "I couldn’t hear you. Please repeat."}]}
    assert score(silent, clarification)["passed"]


def test_only_exact_pre_session_capacity_close_can_retry(monkeypatch):
    replies = iter([
        ConnectionClosedError(Close(1013, "acoustic session capacity"), None),
        ({"turn_status": "ok"}, b"pcm"),
        ConnectionClosedError(Close(1013, "other close"), None),
    ])

    async def replay_once(_url, _fixture):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(native_tool_holdout, "replay", replay_once)
    capture, pcm = asyncio.run(native_tool_holdout.replay_admitted("local", object()))
    assert capture["admission_retries"] == 1 and pcm == b"pcm"
    with pytest.raises(ConnectionClosedError, match="other close"):
        asyncio.run(native_tool_holdout.replay_admitted("local", object()))


@pytest.mark.parametrize("structured", [False, True])
def test_transcript_control_preserves_typed_reinjection_and_dependent_phase(structured):
    mcp_site = os.environ.get("SOPHON_TEST_MCP_SITE")
    if mcp_site is None or not Path("/usr/bin/bwrap").exists():
        pytest.skip("sandbox fixture needs the installed local MCP dependency directory and bubblewrap")
    mcp = sandbox_configuration(Path(sys.executable), Path(mcp_site))
    case = {**case_with_id("linden"), "utterance": "What time does the Linden Science Museum open?"}
    scripted = ScriptedBackplane(
        '<tool_call>{"name":"lookup_site","arguments":{"name":"Linden Science Museum"}}</tool_call><|im_end|>',
        '<tool_call>{"name":"get_opening_hours","arguments":{"site_code":"copper-heron"}}</tool_call><|im_end|>',
        "It opens at 10:30 in the morning.<|im_end|>",
    )
    if structured:
        def complete_turn(_messages, **_kwargs):
            return decode_native_turn("qwen3", next(scripted.replies))

        backend = SimpleNamespace(signature=scripted.signature, tokenizer=scripted.tokenizer, complete_turn=complete_turn)
    else:
        backend = scripted
    receipt = run_case(case, PROMPT, backend, mcp, 160)
    assert receipt["outcome"]["passed"] and receipt["outcome"]["chain_phase"] == "chain_complete"
    events = receipt["capture"]["events"]
    assert chain_phase(case, events[:2]) == "dependent_call_missing"
    assert chain_phase(case, [{"type": "input.committed"}, *events]) == "chain_complete"
    wrong = {**events[0], "arguments": {"name": "corollary reading room"}}
    assert chain_phase(case, [{"type": "input.committed"}, wrong]) == "first_call_mismatch"
    assert [len(row["injected_tool_messages"]) for row in receipt["capture"]["model_rounds"]] == [0, 1, 2]
    first_result = receipt["capture"]["model_rounds"][1]["injected_tool_messages"][0]
    assert first_result["tool_call_id"] == events[0]["id"]
    assert json.loads(first_result["content"])["data"]["structuredContent"]["site_code"] == "copper-heron"
    assert all(prompt[1] is None and prompt[3] is None for prompt in scripted.prompts)


@pytest.mark.parametrize(("utterance", "scripted", "passing"), [
    ("linden", (
        '<tool_call>{"name":"lookup_site","arguments":{"name":"Linden Science Museum"}}</tool_call><|im_end|>',
        '<tool_call>{"name":"get_opening_hours","arguments":{"site_code":"copper-heron"}}</tool_call><|im_end|>',
        "The museum opens at 10:30 in the morning.<|im_end|>",
    ), True),
    ("boston", (
        '<tool_call>{"name":"get_weather","arguments":{"city":"Chicago"}}</tool_call><|im_end|>',
        "I have no fixture for that city.<|im_end|>",
    ), False),
    ("silence", ("I couldn't hear you. Please repeat.<|im_end|>",), True),
])
def test_actual_cpu_loopback_with_sandboxed_stdio(tmp_path, utterance, scripted, passing):
    mcp_site = os.environ.get("SOPHON_TEST_MCP_SITE")
    if mcp_site is None or not Path("/usr/bin/bwrap").exists():
        pytest.skip("sandbox fixture needs the installed local MCP dependency directory and bubblewrap")
    mcp = sandbox_configuration(Path(sys.executable), Path(mcp_site))
    backend = ScriptedBackplane(*scripted)
    fixture = tmp_path / "input.wav"
    pcm = bytes(640 * 5) if utterance == "silence" else b"\x01\x00" * 1600
    with wave.open(str(fixture), "wb") as stream:
        stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        stream.writeframes(pcm)

    class Speech:
        def frames(self, text, language, *, cancelled):
            yield b"\x02\x00" * 480

    @contextmanager
    def factory():
        params = StdioServerParameters(command=mcp["command"], args=mcp["args"])
        with open_local_mcp_tools(params, allowlist=mcp["allowlist"]) as tools:
            turn = partial(tools.run_committed_turn, NativeTurnRuntime(backend, Speech()))
            with AcousticTurnSession(turn, lambda data, _cancelled: data) as session:
                yield AcousticWebSocketSession(session, [{"role": "system", "content": PROMPT},
                                                         {"role": "user", "content": ""}])

    async def check_transport():
        async with serve_acoustic_websocket(factory, port=0) as server:
            port = server.sockets[0].getsockname()[1]
            return await replay(f"ws://127.0.0.1:{port}/acoustic", read_pcm_fixture(fixture))

    capture, speech = asyncio.run(check_transport())
    assert speech and score(case_with_id(utterance), capture)["passed"] is passing
    assert backend.prompts[0][1] == pcm
    if utterance == "linden":
        assert "copper-heron" in json.dumps(backend.prompts[1][0])
