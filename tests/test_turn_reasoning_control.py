"""A client can choose the thinking level for each turn without restarting the server."""

from concurrent.futures import ThreadPoolExecutor
import contextvars
import json

import pytest

from training_suite.models.native_turn import NativeAssistantTurn
from training_suite.models.qwen4_audio_backplane import TURN_REASONING, Qwen4AudioBackplane
from training_suite.sophon_acoustic_session import INPUT_FRAME_BYTES, AcousticTurnSession
from training_suite.sophon_acoustic_websocket import _ProtocolError, _control


def _turn_level(reasoning):
    seen = []

    def run(_messages, *, media, cancelled, await_commit):
        # Decoding runs on a worker thread; the level must reach it the way the runtime submits work.
        with ThreadPoolExecutor(max_workers=1) as executor:
            seen.append(executor.submit(contextvars.copy_context().run, TURN_REASONING.get).result())
        if await_commit():
            yield NativeAssistantTurn("ok", ())

    with AcousticTurnSession(run, lambda *_: object()) as session:
        session.append_audio(0, bytes(INPUT_FRAME_BYTES))
        generation = session.speech_stopped([{"role": "user", "content": ""}], through_seq=0, reasoning=reasoning)
        assert session.commit(generation)
        assert session.receive(timeout=2).generation == generation
        assert session.receive(timeout=2).event.status == "ok"
    return seen[0]


@pytest.mark.parametrize("level", ["off", "low", "high", "xhigh"])
def test_a_selected_level_reaches_the_decoding_thread_for_that_turn(level):
    assert _turn_level(level) == level
    assert TURN_REASONING.get() is None


@pytest.mark.parametrize("level", [None, "auto"])
def test_auto_keeps_the_profile_level(level):
    assert _turn_level(level) is None


def test_an_unknown_level_is_refused():
    with AcousticTurnSession(lambda *_a, **_k: iter(()), lambda *_: None) as session:
        session.append_audio(0, bytes(INPUT_FRAME_BYTES))
        with pytest.raises(ValueError, match="reasoning level"):
            session.speech_stopped([{"role": "user", "content": ""}], through_seq=0, reasoning="maximum")


def test_the_wire_accepts_a_level_only_on_speech_stop():
    message = json.dumps({"type": "input.speech_stopped", "through_seq": 3, "reasoning": "high"})
    assert _control(message, accepts_current_image=False) == ("input.speech_stopped", 3, None)
    for bad in ({"type": "input.speech_stopped", "through_seq": 3, "reasoning": "max"},
                {"type": "input.commit", "generation": 1, "reasoning": "high"}):
        with pytest.raises(_ProtocolError):
            _control(json.dumps(bad), accepts_current_image=False)


def test_the_backplane_follows_the_turn_level_and_falls_back_to_its_profile():
    plane = object.__new__(Qwen4AudioBackplane)
    plane._think, plane._reasoning_effort = True, "low"
    assert plane.thinking_controls() == {"enable_thinking": True, "reasoning_effort": "low"}
    token = TURN_REASONING.set("off")
    try:
        assert plane.thinking_controls() == {"enable_thinking": False, "reasoning_effort": "off"}
        assert not plane.think
    finally:
        TURN_REASONING.reset(token)
    token = TURN_REASONING.set("xhigh")
    try:
        assert plane.think and plane.reasoning_effort == "xhigh"
    finally:
        TURN_REASONING.reset(token)
    assert plane.reasoning_effort == "low"
