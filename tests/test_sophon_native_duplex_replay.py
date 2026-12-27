import asyncio
import importlib
import json
import wave
from contextlib import contextmanager
from pathlib import Path

import pytest

pytest.importorskip("websockets.asyncio")

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosedError

from training_suite.sophon_acoustic_session import INPUT_FRAME_BYTES, AcousticTurnSession
from training_suite.sophon_acoustic_websocket import PROTOCOL, AcousticWebSocketSession, serve_acoustic_websocket
from training_suite.sophon_runtime import NativeSpeechFrame
from training_suite.sophon_vad import SpeechBoundary


def test_prism_replay_only_waits_for_committed_playback(monkeypatch):
    probes = Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"
    monkeypatch.syspath_prepend(str(probes))
    replay = importlib.import_module("replay_prism_native_overlap")
    rows = [{"event": event, "generation": generation, "observed_ns": 0} for event, generation in [
        ("input.staged", 1), ("client.speech_detected", None), ("input.staged", 2),
        ("input.committed", 2), ("client.first_pcm_received", 2), ("response.done", 2),
        ("client.playback_drained", 2),
    ]]
    rows[5]["status"] = "ok"
    assert replay.settled(rows[:-1]) is None
    assert replay.settled(rows) is rows[-1]


@pytest.mark.parametrize("first_turn_fails", [False, True])
def test_native_duplex_replay_truncates_the_old_playback_and_acks_the_new_turn(tmp_path, monkeypatch, first_turn_fails):
    probes = Path(__file__).resolve().parents[1] / "experiments/sophon-omni-native"
    monkeypatch.syspath_prepend(str(probes))
    replay = importlib.import_module("replay_native_duplex")
    source = tmp_path / "source.wav"
    with wave.open(str(source), "wb") as stream:
        stream.setparams((1, 2, 16_000, 0, "NONE", ""))
        stream.writeframes(bytes(16 * INPUT_FRAME_BYTES))

    class Boundaries:
        def __init__(self, _, *, commit_silence_ms):
            assert commit_silence_ms == 512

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
                if first_turn_fails:
                    raise ValueError("fixture generation failed after partial audio")
            else:
                yield NativeSpeechFrame(b"\x02\x00" * 480)

    @contextmanager
    def factory():
        with AcousticTurnSession(responses, lambda pcm, _: len(pcm)) as session:
            yield AcousticWebSocketSession(session, [{"role": "user", "content": ""}])

    async def check():
        async with serve_acoustic_websocket(factory, port=0) as server:
            port = server.sockets[0].getsockname()[1]
            return await replay.replay_native(
                f"ws://127.0.0.1:{port}/acoustic", source, 0.3, tmp_path, record_generation_errors=first_turn_fails,
            )

    pcm, rate, events = asyncio.run(check())
    assert rate == 24_000
    assert calls == [2 * INPUT_FRAME_BYTES, 10 * INPUT_FRAME_BYTES]
    assert pcm.count(b"\x01\x00") < 12_000
    assert pcm.endswith(b"\x02\x00" * 480)
    assert [event["generation"] for event in events if event["type"] == "response.cancelled"] == [1]
    assert [event["generation"] for event in events if event["type"] == "playback.acknowledged"] == [2]
    assert [event["status"] for event in events if event["type"] == "response.done"] == [
        "error" if first_turn_fails else "ok", "ok",
    ]


def test_native_duplex_replay_retries_only_the_pre_session_capacity_close(monkeypatch):
    probes = Path(__file__).resolve().parents[1] / "experiments/sophon-omni-native"
    monkeypatch.syspath_prepend(str(probes))
    replay = importlib.import_module("replay_native_duplex")
    connections = []

    async def handler(socket):
        connections.append(socket)
        if len(connections) == 1:
            await socket.close(1013, "acoustic session capacity")
        else:
            await socket.send(json.dumps({"type": "session.ready", "protocol": PROTOCOL}))
            await socket.close(1013, "acoustic session capacity")

    async def check():
        async with serve(handler, "127.0.0.1", 0) as server:
            url = f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}"
            with pytest.raises(ConnectionClosedError):
                async with replay.open_native_session(url) as (socket, _):
                    await socket.recv()

    asyncio.run(check())
    assert len(connections) == 2


def test_native_duplex_replay_records_buffer_overflow_only_when_requested(tmp_path, monkeypatch):
    probes = Path(__file__).resolve().parents[1] / "experiments/sophon-omni-native"
    monkeypatch.syspath_prepend(str(probes))
    replay = importlib.import_module("replay_native_duplex")
    monkeypatch.setattr(replay, "SileroSpeechProbability", lambda _: lambda _pcm: [])
    source = tmp_path / "source.wav"
    with wave.open(str(source), "wb") as stream:
        stream.setparams((1, 2, 16_000, 0, "NONE", ""))
        stream.writeframes(bytes(4 * INPUT_FRAME_BYTES))

    @contextmanager
    def factory():
        with AcousticTurnSession(lambda *_args, **_kwargs: (), lambda *_: None, max_input_frames=1) as session:
            yield AcousticWebSocketSession(session, [{"role": "user", "content": ""}])

    async def check():
        async with serve_acoustic_websocket(factory, port=0) as server:
            port = server.sockets[0].getsockname()[1]
            url = f"ws://127.0.0.1:{port}/acoustic"
            with pytest.raises(RuntimeError, match="audio_buffer_full"):
                await replay.replay_native(url, source, 0.3, tmp_path)
            return await replay.replay_native(url, source, 0.3, tmp_path, record_transport_errors=True)

    pcm, rate, events = asyncio.run(check())
    assert pcm == b"" and rate == 24_000
    assert [(event["type"], event["code"]) for event in events] == [("error", "audio_buffer_full")]
