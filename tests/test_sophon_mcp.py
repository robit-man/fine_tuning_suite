from __future__ import annotations

import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from queue import Queue
from threading import Event

import pytest

from test_native_turn_runtime import ScriptedBackplane
from test_sophon_speech import LocalWorker
from training_suite.models.native_turn import NativeAssistantTurn
from training_suite.sophon_acoustic_session import (
    INPUT_FRAME_BYTES,
    AcousticTurnCancelled,
    AcousticTurnDone,
    AcousticTurnSession,
)
from training_suite.sophon_runtime import NativeSpeechFrame, NativeToolResult, NativeTurnRuntime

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


def _pcm(amplitude):
    return amplitude.to_bytes(2, "little", signed=True) * (INPUT_FRAME_BYTES // 2)


def _audio_embedder(spans):
    import torch

    from training_suite.training.omni_encoder_bridge import BridgeOutput

    def embed(pcm, cancelled):
        assert not cancelled.is_set()
        spans.append(pcm)
        embeddings = torch.tensor(
            [int.from_bytes(pcm[i:i + 2], "little", signed=True) for i in range(0, len(pcm), INPUT_FRAME_BYTES)],
            dtype=torch.float32,
        ).reshape(1, -1, 1)
        return BridgeOutput(embeddings, torch.ones_like(embeddings[:, :, 0], dtype=torch.bool))

    return embed


def _receive_turn(session, generation):
    events = []
    while not events or not isinstance(events[-1], AcousticTurnDone):
        item = session.receive(timeout=3)
        assert item is not None and item.generation == generation
        events.append(item.event)
    assert events[-1].status == "ok", events[-1].error
    return events[:-1]


def test_native_acoustic_draft_holds_tool_text_and_speech_until_exact_commit(mcp_tools):
    call = '<tool_call>{"name":"read_fixture","arguments":{"filter":{"motor":"test-motor"}}}</tool_call><|im_end|>'
    speech = LocalWorker()
    model = ScriptedBackplane(
        "Draft acknowledgment." + call,
        "Checking the motor." + call,
        "The test motor runs at one hundred twenty rpm.<|im_end|>",
        "Next input received.<|im_end|>",
    )
    runner = partial(mcp_tools.run_committed_turn, NativeTurnRuntime(model, speech))
    spans, drafted = [], Queue()

    def run(messages, *, media, cancelled, await_commit):
        def wait_for_commit():
            drafted.put(media.embeddings.flatten().tolist())
            return await_commit()

        yield from runner(messages, media=media, cancelled=cancelled, await_commit=wait_for_commit)

    with AcousticTurnSession(run, _audio_embedder(spans)) as session:
        session.append_audio(100, _pcm(1))
        first = session.speech_stopped(_USER, through_seq=100)
        assert drafted.get(timeout=3) == [1.0]
        assert session.receive(0) is None and not speech.sockets
        _, state_events = _turn(mcp_tools, "inspect_fixture_state")
        assert list(state_events)[1].data["structuredContent"]["reads"] == 0

        session.append_audio(101, _pcm(2))
        assert session.speech_started() is None
        assert session.commit(first) is False and session.receive(0) is None
        second = session.speech_stopped(_USER, through_seq=101)
        session.append_audio(102, _pcm(3))
        assert drafted.get(timeout=3) == [1.0, 2.0]
        assert session.receive(0) is None and not speech.sockets
        assert session.commit(second) and not session.commit(second)
        events = _receive_turn(session, second)
        assert [type(event) for event in events] == [
            NativeAssistantTurn, NativeSpeechFrame, NativeSpeechFrame, NativeToolResult,
            NativeAssistantTurn, NativeSpeechFrame, NativeSpeechFrame,
        ]
        assert events[0].calls == (events[3].call,)
        assert events[3].data["structuredContent"] == {"rpm": 120}
        assert model.prompts[2][0][2]["tool_call_id"] == events[3].call.id
        assert [socket.sent[1]["t"] for socket in speech.sockets] == [
            "Checking the motor.", "The test motor runs at one hundred twenty rpm.",
        ]

        assert session.is_current(second) and session.speech_started() == second
        notice = session.receive(0)
        assert notice.generation == second and isinstance(notice.event, AcousticTurnCancelled)
        assert not session.is_current(second)
        third = session.speech_stopped(_USER, through_seq=102)
        assert session.commit(third)
        assert not session.playback_finished(third)
        assert _receive_turn(session, third)[0].text == "Next input received."
        assert spans == [_pcm(1), _pcm(1) + _pcm(2), _pcm(3)]
        assert session.playback_finished(third) and session.speech_started() is None


def test_native_acoustic_barge_in_cancels_live_tool_and_fences_late_pcm(mcp_tools):
    waiting_for_pcm, release_pcm = Event(), Event()

    class PausedPlaybackWorker(LocalWorker):
        @contextmanager
        def connect(self):
            with super().connect() as socket:
                if len(self.sockets) == 1:
                    frames = iter((b"\x01\x00", b"\x03\x00", None))

                    def recv(*, timeout):
                        frame = next(frames)
                        if frame is None:
                            waiting_for_pcm.set()
                            assert release_pcm.wait(timeout=3)
                            return b"\x02\x00"
                        return frame

                    socket.recv = recv
                yield socket

    speech = PausedPlaybackWorker()
    model = ScriptedBackplane(
        'Looking. <tool_call>{"name":"slow_fixture","arguments":{}}</tool_call><|im_end|>',
        "I heard the new input.<|im_end|>",
    )
    spans = []
    run = partial(mcp_tools.run_committed_turn, NativeTurnRuntime(model, speech))
    with AcousticTurnSession(run, _audio_embedder(spans), max_output_events=1) as session:
        try:
            session.append_audio(0, _pcm(1))
            first = session.speech_stopped(_USER, through_seq=0)
            assert session.commit(first)
            tool = session.receive(timeout=3)
            frame = session.receive(timeout=3)
            assert tool.generation == frame.generation == first
            assert tool.event.calls[0].name == "slow_fixture"
            assert frame.event.pcm == b"\x01\x00" and waiting_for_pcm.wait(timeout=3)
            _, state = _turn(mcp_tools, "inspect_fixture_state", {"wait_for": "started"})
            assert list(state)[1].data["structuredContent"]["cancelled"] is False

            session.append_audio(1, _pcm(2))
            assert session.speech_started() == first and not session.is_current(first)
            session.append_audio(2, _pcm(3))
            second = session.speech_stopped(_USER, through_seq=2)
            assert session.commit(second)
            release_pcm.set()
            notice = session.receive(timeout=3)
            assert notice.generation == first and isinstance(notice.event, AcousticTurnCancelled)
            events = _receive_turn(session, second)
            assert events[0].text == "I heard the new input."
            assert [event.pcm for event in events[1:]] == speech.frames_to_return[:-1]
            assert speech.sockets[0].sent[-1] == {"type": "cancel"}
            assert spans == [_pcm(1), _pcm(2) + _pcm(3)]
            _, state = _turn(mcp_tools, "inspect_fixture_state", {"wait_for": "cancelled"})
            assert list(state)[1].data["structuredContent"]["cancelled"] is True
        finally:
            release_pcm.set()
