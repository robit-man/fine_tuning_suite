from threading import Event
from types import SimpleNamespace

import pytest

from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall
from training_suite.models.qwen4_audio_backplane import past_audio_parts
from training_suite.models.qwen4_video_backplane import ProjectedVisual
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


def test_visual_history_uses_only_committed_projected_media_and_preserves_interruption_note():
    torch = pytest.importorskip("torch")
    observed = []
    selected = []
    raw = object()
    visual = ProjectedVisual("image", torch.ones(1, 2, requires_grad=True), torch.tensor([[1, 2, 2]]))
    attached = [MESSAGES[0], {"role": "user", "content": [{"type": "image", "image": raw}]}]

    def remember(message):
        selected.append(message)
        return visual

    def run(messages, *, await_commit, **_):
        observed.append(messages)
        if await_commit():
            yield NativeAssistantTurn("Visible evidence.", ())

    conversation = PhosphorConversation(run, conversation_visual=remember)
    list(conversation(attached, media=audio(1), cancelled=Event(), await_commit=lambda: False))
    cancelled = Event()
    turn = conversation(attached, media=audio(2), cancelled=cancelled, await_commit=lambda: True)
    assert next(turn).text == "Visible evidence."
    cancelled.set()
    turn.close()
    list(conversation(MESSAGES, media=audio(3), cancelled=Event(), await_commit=lambda: False))

    assert selected == [attached[-1]] and observed[1] == attached
    history, spans = past_audio_parts(observed[2])
    acoustic, scene, note = history[1]["content"]
    assert acoustic == {"type": "audio"} and torch.equal(spans[0], audio(2).embeddings[0])
    assert scene.keys() == {"type", "_projected_visual"}
    retained = scene["_projected_visual"]
    assert retained.kind == "image" and retained.rows.device.type == "cpu" and not retained.rows.requires_grad
    assert torch.equal(retained.rows, visual.rows) and "interrupted" in note["text"]


def test_visual_row_budget_evicts_the_oldest_complete_turn():
    torch = pytest.importorskip("torch")
    observed = []

    def run(messages, **_):
        observed.append(messages)
        yield NativeAssistantTurn("Recorded.", ())

    def project(user):
        return ProjectedVisual("image", torch.full((2, 2), user["scene"]), torch.tensor([[1, 2, 4]]))

    conversation = PhosphorConversation(run, visual_rows=3, conversation_visual=project)
    for scene in (1, 2, 3):
        user = {"role": "user", "content": "", "scene": scene}
        list(conversation([MESSAGES[0], user], media=audio(scene), cancelled=Event()))

    assert [message["role"] for message in observed[-1]] == ["system", "user", "assistant", "user"]
    retained = observed[-1][1]
    assert torch.equal(retained["_projected_audio"], audio(2).embeddings[0])
    assert torch.equal(retained["content"][0]["_projected_visual"].rows, torch.full((2, 2), 2))
