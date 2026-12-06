from threading import Event
from types import SimpleNamespace

import pytest

from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall
from training_suite.models.qwen4_audio_backplane import past_audio_parts
from training_suite.sophon_acoustic_session import AcousticTurnCancelled, AcousticTurnDone, AcousticTurnSession, INPUT_FRAME_BYTES
from training_suite.sophon_harness_session import PhosphorConversation
from training_suite.sophon_runtime import NativeSpeechFrame, NativeToolResult


MESSAGES = [{"role": "system", "content": "Answer the latest request."}, {"role": "user", "content": ""}]


def audio(value):
    torch = pytest.importorskip("torch")
    return SimpleNamespace(embeddings=torch.full((1, 2, 2), value),
                           attention_mask=torch.tensor([[True, True]]))


@pytest.mark.parametrize("phase", ["reasoning", "synthesis", "buffered_playback"])
def test_committed_barge_in_preserves_previous_question_in_next_prompt(phase):
    observed = []
    started = Event()

    def run(messages, *, media, cancelled, await_commit):
        observed.append(messages)
        if len(observed) == 1 and phase == "reasoning":
            started.set()
            assert cancelled.wait(2)
            return
        if not await_commit():
            return
        if len(observed) == 1:
            yield NativeAssistantTurn("An interrupted explanation.", ())
            yield NativeSpeechFrame(b"\x01\x00", 24_000)
            if phase == "synthesis":
                assert cancelled.wait(2)
        else:
            yield NativeAssistantTurn("A short answer to the earlier question.", ())

    with AcousticTurnSession(PhosphorConversation(run), lambda pcm, _: audio(pcm[0])) as session:
        session.append_audio(0, b"\x01" * INPUT_FRAME_BYTES)
        first = session.speech_stopped(MESSAGES, through_seq=0)
        assert session.commit(first)
        if phase == "reasoning":
            assert started.wait(2)
        else:
            assert isinstance(session.receive(timeout=2).event, NativeAssistantTurn)
            assert isinstance(session.receive(timeout=2).event, NativeSpeechFrame)
        if phase == "buffered_playback":
            assert isinstance(session.receive(timeout=2).event, AcousticTurnDone)
        assert session.speech_started() == first
        assert isinstance(session.receive(timeout=2).event, AcousticTurnCancelled)

        session.append_audio(1, b"\x02" * INPUT_FRAME_BYTES)
        second = session.speech_stopped(MESSAGES, through_seq=1)
        assert session.commit(second)
        reply = session.receive(timeout=2)
        assert reply.generation == second

    history, past = past_audio_parts(observed[1])
    assert [message["role"] for message in history] == ["system", "user", "user"]
    assert history[1]["content"][0] == {"type": "audio"}
    assert "interrupted" in history[1]["content"][1]["text"]
    assert len(past) == 1 and past[0].tolist() == [[1, 1], [1, 1]]


def test_cancelled_draft_and_unsettled_tool_proposals_stay_out_of_history():
    observed = []
    clock = NativeToolCall("clock", "get_current_time", {})
    unconfirmed = NativeToolCall("other", "get_system_snapshot", {})

    def run(messages, *, media, cancelled, await_commit):
        observed.append(messages)
        if not await_commit():
            return
        yield NativeAssistantTurn("I will check.", (clock, unconfirmed))
        yield NativeToolResult(clock, "ok", {"time": "14:45"})

    conversation = PhosphorConversation(run)
    cancel = Event()
    list(conversation(MESSAGES, media=audio(0), cancelled=cancel, await_commit=lambda: False))
    turn = conversation(MESSAGES, media=audio(1), cancelled=cancel, await_commit=lambda: True)
    assert isinstance(next(turn), NativeAssistantTurn)
    assert isinstance(next(turn), NativeToolResult)
    cancel.set()
    turn.close()
    list(conversation(MESSAGES, media=audio(2), cancelled=Event(), await_commit=lambda: False))

    assert observed[1] == MESSAGES
    history, past = past_audio_parts(observed[2])
    assert len(past) == 1 and past[0].tolist() == [[1, 1], [1, 1]]
    assert history[2]["content"] == ""
    assert [call["id"] for call in history[2]["tool_calls"]] == [clock.id]
    assert history[3]["tool_call_id"] == clock.id
