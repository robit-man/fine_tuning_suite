import asyncio
from contextlib import contextmanager
import json
from threading import Event

import pytest

from training_suite.sophon_acoustic_session import AcousticTurnSession, INPUT_FRAME_BYTES
from training_suite.sophon_acoustic_websocket import AcousticWebSocketSession, INPUT_HEADER, PATH, serve_acoustic_websocket
from training_suite.sophon_duplex_policy import DuplexTurnGate
from training_suite.sophon_model_floor import RemoteTurnPolicy, probabilities, question
from training_suite.sophon_vad import SophonVoiceBoundaries


def test_short_pauses_do_not_restart_preview_on_every_frame():
    gate = DuplexTurnGate(RemoteTurnPolicy(), native_timing=True)
    boundaries = SophonVoiceBoundaries.native_timing(gate)
    speech = bytes([0, 64]) * 320
    silence = bytes(INPUT_FRAME_BYTES)
    frames = [speech] * 55 + ([silence] * 3 + [speech] * 4) * 6 + [speech] * 60
    events = [event for index, frame in enumerate(frames) for event in boundaries.feed(index, frame)]
    previews = [event.through_seq for event in events if event.kind == "preview"]
    assert len(previews) == 2
    assert previews[1] - previews[0] >= 50
    assert any(event.kind == "speech_resumed" for event in events)
    assert not any(event.kind == "commit" for event in events)


def test_native_floor_uses_the_original_option_order():
    text, order = question("Previously spoken.")
    assert "Previously spoken." in text
    scores = {letter: float(i) for i, letter in enumerate("ABCD")}
    result = probabilities(scores, order)
    assert result["finished"] > result["backchannel"]
    assert sum(result.values()) == pytest.approx(1)
    with pytest.raises(ValueError):
        probabilities({}, order)


def test_remote_assessment_is_fenced_when_the_speaker_resumes():
    policy = RemoteTurnPolicy()
    gate = DuplexTurnGate(policy, native_timing=True)
    for index in range(40):
        gate.append(index, bytes(INPUT_FRAME_BYTES))
    gate.begin(5)
    gate.observe(39, 200, 500)
    assert policy.take_request()["through_seq"] == 39
    gate.resume()
    policy.receive({"through_seq": 39, "probabilities": {"finished": 1, "backchannel": 0,
                                                           "continuing": 0, "waiting": 0}})
    gate.observe(40, 0, 520)
    assert not gate.ready(39)
    assert not gate.inflight


@pytest.mark.parametrize("backchannel", [True, False])
def test_native_playback_only_resumes_on_a_current_backchannel(backchannel):
    policy = RemoteTurnPolicy()
    gate = DuplexTurnGate(policy, native_timing=True)
    boundaries = SophonVoiceBoundaries.native_timing(gate)
    boundaries.set_playback_active(True)
    frames = [b"\0\x20" * 320] * 16 + [bytes(INPUT_FRAME_BYTES)] * 12
    events = []
    for seq, pcm in enumerate(frames):
        events.extend(boundaries.feed(seq, pcm))
        if request := policy.take_request():
            policy.receive({"through_seq": request["through_seq"], "probabilities": {
                "finished": 0.01 if backchannel else 0.97, "continuing": 0.01, "waiting": 0.01,
                "backchannel": 0.97 if backchannel else 0.01}})
    assert [e.kind for e in events] == (["interruption_pending", "backchannel"] if backchannel
                                        else ["interruption_pending", "speech_started", "draft", "commit"])
    assert events[-1].through_seq == 15
    assert not boundaries.interruption_pending
    assert not boundaries.has_pending_speech


def test_native_assessment_runs_while_the_same_socket_receives_and_stages_audio():
    from websockets.asyncio.client import connect

    entered, release = Event(), Event()
    received = []

    def assess(pcm, *, previous_reply):
        received.append((pcm, previous_reply))
        entered.set()
        assert release.wait(2)
        return {"finished": 0.96, "backchannel": 0.01, "continuing": 0.02, "waiting": 0.01}

    @contextmanager
    def factory():
        with AcousticTurnSession(lambda *args, **kwargs: iter(()), lambda pcm, _: pcm) as session:
            yield AcousticWebSocketSession(session, [{"role": "user", "content": ""}], assess_turn=assess)

    async def exercise():
        async with serve_acoustic_websocket(factory, port=0) as server:
            url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}{PATH}"
            async with connect(url, proxy=None) as socket:
                ready = json.loads(await socket.recv())
                assert ready["input"]["native_floor"]
                assert ready["input"]["native_preview"]
                for index in range(3):
                    await socket.send(INPUT_HEADER.pack(index) + bytes([index]) * INPUT_FRAME_BYTES)
                await socket.send(json.dumps({"type": "input.preview", "through_seq": 2}))
                assert json.loads(await asyncio.wait_for(socket.recv(), 1))["type"] == "input.previewed"
                await socket.send(json.dumps({"type": "input.assess", "before_seq": 1, "through_seq": 2,
                                              "previous_reply": "Hello."}))
                assert await asyncio.to_thread(entered.wait, 1)
                await socket.send(INPUT_HEADER.pack(3) + bytes(INPUT_FRAME_BYTES))
                await socket.send(json.dumps({"type": "input.speech_stopped", "through_seq": 3}))
                assert json.loads(await asyncio.wait_for(socket.recv(), 1))["type"] == "input.staged"
                release.set()
                outcome = json.loads(await asyncio.wait_for(socket.recv(), 1))
                assert outcome["type"] == "input.assessed"
                assert outcome["probabilities"]["finished"] == 0.96

    asyncio.run(exercise())
    assert received == [(bytes([1]) * INPUT_FRAME_BYTES + bytes([2]) * INPUT_FRAME_BYTES, "Hello.")]
