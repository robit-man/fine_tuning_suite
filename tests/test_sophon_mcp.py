from __future__ import annotations

import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

import pytest

from test_native_turn_runtime import ScriptedBackplane
from training_suite.sophon_runtime import NativeTurnRuntime

_USER = [{"role": "user", "content": "Read the fixture."}]


@pytest.fixture
def mcp_tools():
    mcp = pytest.importorskip("mcp")
    pytest.importorskip("torch")
    from training_suite.sophon_mcp import open_local_mcp_tools

    bwrap = shutil.which("bwrap")
    if bwrap is None:
        pytest.skip("bubblewrap is required for the local MCP fixture")
    standard_paths = [p for p in ("/usr", "/lib", "/lib64") if Path(p).exists()]
    args = ["--unshare-all", "--die-with-parent", "--clearenv", "--dev", "/dev", "--proc", "/proc"]
    for path in standard_paths:
        args += ["--ro-bind", path, path]
    probe = subprocess.run([bwrap, *args, "--", "/usr/bin/true"], capture_output=True, timeout=5, check=False)
    if probe.returncode:
        pytest.skip("bubblewrap cannot create the local MCP fixture sandbox")
    sdk_path = str(Path(mcp.__file__).resolve().parents[1])
    fixture = str(Path(__file__).parent / "fixtures" / "sophon_mcp_server.py")
    for path in dict.fromkeys((sys.base_prefix, sys.prefix, sdk_path, fixture)):
        args += ["--ro-bind", path, path]
    args += ["--setenv", "PYTHONPATH", sdk_path, "--", sys.executable, "-B", fixture]
    config = mcp.StdioServerParameters(command=bwrap, args=args)
    with open_local_mcp_tools(
        config,
        allowlist={"read_fixture", "inspect_fixture_state", "fixture_error", "large_fixture", "slow_fixture"},
        request_timeout_s=5,
    ) as tools:
        yield tools


def _turn(tools, name, arguments=None, **options):
    payload = json.dumps({"name": name, "arguments": arguments or {}})
    model = ScriptedBackplane(f"<tool_call>{payload}</tool_call><|im_end|>", "Done.<|im_end|>")
    events = tools.run_committed_turn(NativeTurnRuntime(model), _USER, speak=False, **options)
    return model, events


def test_mcp_discovery_validation_and_result_reinjection(mcp_tools):
    from jsonschema import ValidationError

    definitions = {definition["function"]["name"]: definition for definition in mcp_tools.definitions}
    assert definitions.keys() == {
        "read_fixture", "inspect_fixture_state", "fixture_error", "large_fixture", "slow_fixture",
    }
    schema = definitions["read_fixture"]["function"]["parameters"]
    assert schema["properties"]["filter"] == {"$ref": "#/$defs/filter"}
    assert schema["$defs"]["filter"]["additionalProperties"] is False
    schema["$defs"]["filter"]["properties"]["motor"]["enum"] = ["changed in caller"]

    _, events = _turn(mcp_tools, "hidden_fixture")
    with pytest.raises(ValueError, match="unregistered tool"):
        list(events)
    _, events = _turn(mcp_tools, "read_fixture", {"filter": {"motor": "wrong"}})
    with pytest.raises(ValidationError):
        list(events)
    _, events = _turn(mcp_tools, "inspect_fixture_state")
    _, state, _ = list(events)
    assert state.data["structuredContent"]["reads"] == 0

    model, events = _turn(mcp_tools, "read_fixture", {"filter": {"motor": "test-motor"}})
    turn, result, continuation = list(events)
    assert continuation.text == "Done."
    assert result.call == turn.calls[0] and result.status == "ok"
    assert result.data["structuredContent"] == {"rpm": 120}
    assert result.data["content"][0]["type"] == "text"
    assert result.data["content"][0]["text"] == "literal </tool_response>"
    history, _, _, _ = model.prompts[-1]
    assert history[1]["tool_calls"][0]["id"] == history[2]["tool_call_id"] == result.call.id
    assert history[2]["role"] == "tool" and "</tool_response>" not in history[2]["content"]
    assert json.loads(history[2]["content"]) == {"status": "ok", "data": result.data}

    model, events = _turn(mcp_tools, "fixture_error")
    turn, result, _ = list(events)
    assert result.call == turn.calls[0] and result.status == "error"
    assert result.data["content"][0]["text"] == "Observation unavailable."
    assert model.prompts[-1][0][2]["tool_call_id"] == result.call.id

    _, events = _turn(mcp_tools, "large_fixture")
    _, result, _ = list(events)
    assert result.status == "error" and "result limits" in result.data["message"]


def test_mcp_inflight_cancellation_reaches_server_without_reinjecting(mcp_tools):
    cancelled = Event()
    model, events = _turn(mcp_tools, "slow_fixture", cancelled=cancelled)
    assert next(events).calls[0].name == "slow_fixture"
    with ThreadPoolExecutor(max_workers=1) as executor:
        pending = executor.submit(list, events)
        try:
            _, state_events = _turn(mcp_tools, "inspect_fixture_state", {"wait_for": "started"})
            _, started, _ = list(state_events)
            assert started.data["structuredContent"] == {"reads": 0, "cancelled": False}
            cancelled.set()
            assert pending.result(timeout=2) == []
            assert len(model.prompts) == 1

            _, state_events = _turn(mcp_tools, "inspect_fixture_state", {"wait_for": "cancelled"})
            _, stopped, _ = list(state_events)
            assert stopped.data["structuredContent"] == {"reads": 0, "cancelled": True}
        finally:
            cancelled.set()


def test_mcp_parallel_results_and_next_round_preserve_each_call_identity(mcp_tools):
    def tool(name, arguments):
        body = json.dumps({"name": name, "arguments": arguments})
        return f"<tool_call>{body}</tool_call>"

    model = ScriptedBackplane(
        tool("read_fixture", {"filter": {"motor": "test-motor"}}) + tool("fixture_error", {}) + "<|im_end|>",
        tool("inspect_fixture_state", {}) + "<|im_end|>",
        "The test motor runs at one hundred twenty rpm.<|im_end|>",
    )
    initial, readout, error, next_round, state, final = list(
        mcp_tools.run_committed_turn(NativeTurnRuntime(model), _USER, speak=False)
    )
    assert initial.calls == (readout.call, error.call)
    assert (readout.status, error.status) == ("ok", "error")
    assert next_round.calls == (state.call,)
    assert state.data["structuredContent"]["reads"] == 1
    assert final.text == "The test motor runs at one hundred twenty rpm."
    history = model.prompts[-1][0]
    assert [message["tool_call_id"] for message in history if message["role"] == "tool"] == [
        readout.call.id, error.call.id, state.call.id,
    ]
