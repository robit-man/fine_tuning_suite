import asyncio
import importlib
import wave
from contextlib import contextmanager
from pathlib import Path

import pytest

pytest.importorskip("websockets.asyncio")

from training_suite.sophon_acoustic_session import INPUT_FRAME_BYTES, AcousticTurnSession
from training_suite.sophon_acoustic_websocket import AcousticWebSocketSession, serve_acoustic_websocket
from training_suite.sophon_runtime import NativeSpeechFrame
from training_suite.sophon_vad import SpeechBoundary


def test_native_duplex_replay_truncates_the_old_playback_and_acks_the_new_turn(tmp_path, monkeypatch):
    probes = Path(__file__).resolve().parents[1] / "experiments/sophon-omni-native"
    monkeypatch.syspath_prepend(str(probes))
    replay = importlib.import_module("replay_native_duplex")
    source = tmp_path / "source.wav"
    with wave.open(str(source), "wb") as stream:
        stream.setparams((1, 2, 16_000, 0, "NONE", ""))
        stream.writeframes(bytes(16 * INPUT_FRAME_BYTES))

    class Boundaries:
        def __init__(self, _):
            pass

        def feed(self, seq, _):
            return {
                0: [SpeechBoundary("speech_started", 0)],
                1: [SpeechBoundary("draft", 1, 1)],
                3: [SpeechBoundary("commit", 3, 1)],
                10: [SpeechBoundary("speech_started", 10)],
                11: [SpeechBoundary("draft", 11, 11)],
                13: [SpeechBoundary("commit", 13, 11)],
            }.get(seq, [])

    monkeypatch.setattr(replay, "SileroSpeechProbability", lambda _: None)
    monkeypatch.setattr(replay, "SophonVoiceBoundaries", Boundaries)
    calls = []

    def responses(_messages, *, media, cancelled, await_commit):
        if await_commit():
            calls.append(media)
            if len(calls) == 1:
                yield NativeSpeechFrame(b"\x01\x00" * 12_000)
            else:
                yield NativeSpeechFrame(b"\x02\x00" * 480)

    @contextmanager
    def factory():
        with AcousticTurnSession(responses, lambda pcm, _: len(pcm)) as session:
            yield AcousticWebSocketSession(session, [{"role": "user", "content": ""}])

    async def check():
        async with serve_acoustic_websocket(factory, port=0) as server:
            port = server.sockets[0].getsockname()[1]
            return await replay.replay_native(f"ws://127.0.0.1:{port}/acoustic", source, 0.3, tmp_path)

    pcm, rate, events = asyncio.run(check())
    assert rate == 24_000
    assert calls == [2 * INPUT_FRAME_BYTES, 10 * INPUT_FRAME_BYTES]
    assert pcm.count(b"\x01\x00") < 12_000
    assert pcm.endswith(b"\x02\x00" * 480)
    assert [event["generation"] for event in events if event["type"] == "response.cancelled"] == [1]
    assert [event["generation"] for event in events if event["type"] == "playback.acknowledged"] == [2]
