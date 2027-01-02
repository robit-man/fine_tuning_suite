import asyncio
from contextlib import contextmanager
from hashlib import sha256
import json

import pytest

pytest.importorskip("websockets")

from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall
from training_suite.sophon_acoustic_session import AcousticTurnSession, INPUT_FRAME_BYTES
from training_suite.sophon_acoustic_websocket import (
    AcousticWebSocketSession, INPUT_HEADER, OUTPUT_HEADER, serve_acoustic_websocket,
)
from training_suite.sophon_live_client import _Duplex, read_turn_media, run_live
from training_suite.sophon_runtime import NativeSpeechFrame, NativeToolResult
from training_suite.sophon_vad import SpeechBoundary


def test_model_backchannel_pauses_output_but_preserves_socket_generation():
    from training_suite.sophon_duplex_policy import DuplexTurnGate
    from training_suite.sophon_model_floor import RemoteTurnPolicy
    from training_suite.sophon_vad import SophonVoiceBoundaries

    async def exercise():
        remote = RemoteTurnPolicy()
        boundaries = SophonVoiceBoundaries.native_timing(DuplexTurnGate(remote, native_timing=True))
        first, second, stopped = asyncio.Event(), asyncio.Event(), asyncio.Event()
        controls = []

        class Socket:
            async def send(self, message):
                if isinstance(message, bytes):
                    return
                event = json.loads(message)
                controls.append(event["type"])
                if event["type"] == "input.assess":
                    remote.receive({"through_seq": event["through_seq"], "probabilities": {
                        "finished": .01, "continuing": .01, "backchannel": .97, "waiting": .01}})

        class Player:
            returncode = None

            def __init__(self):
                self.stdin = self

            def write(self, data):
                (first if data == b"\1\0" else second).set()

            async def drain(self):
                pass

            def kill(self):
                self.returncode = -9
                stopped.set()

            async def wait(self):
                await stopped.wait()
                return self.returncode

        async def player():
            return Player()

        duplex = _Duplex(Socket(), boundaries, player, lambda _: None, lambda _: None)
        duplex.committed = duplex.requested = 1
        duplex.pcm(OUTPUT_HEADER.pack(1, 0) + b"\1\0")
        await asyncio.wait_for(first.wait(), 1)

        async def microphone():
            for i in range(28):
                if i == 6:
                    duplex.pcm(OUTPUT_HEADER.pack(1, 1) + b"\2\0")
                    await asyncio.sleep(0)
                    assert not second.is_set()
                yield b"\0\x20" * 320 if i < 16 else bytes(INPUT_FRAME_BYTES)

        try:
            await duplex.feed(microphone())
            await asyncio.wait_for(second.wait(), 1)
            assert controls == ["input.assess", "input.discard_before"]
            assert duplex.fence == 0 and duplex.playback[0] == 1
        finally:
            await duplex.abort_playback(1)

    asyncio.run(exercise())


def test_native_floor_scores_available_preroll_after_an_input_trim():
    from training_suite.sophon_model_floor import RemoteTurnPolicy

    async def exercise():
        remote = RemoteTurnPolicy()
        assessed = asyncio.Event()
        results, samples = [], []
        distribution = {"finished": 1, "continuing": 0, "backchannel": 0, "waiting": 0}

        class Boundaries:
            remote_turn_policy = remote
            preroll_frames = 5
            has_pending_speech = False

            def feed(self, seq, _pcm):
                if seq == 52:
                    self.has_pending_speech = True
                    return [SpeechBoundary("speech_started", seq)]
                if seq == 56:
                    remote.submit(45, seq, "", results.append)
                return []

        def assess(pcm, *, previous_reply):
            samples.append(pcm)
            return distribution

        @contextmanager
        def factory():
            with AcousticTurnSession(lambda *_args, **_kwargs: iter(()), lambda pcm, _: pcm) as session:
                yield AcousticWebSocketSession(session, [{"role": "user", "content": ""}], assess_turn=assess)

        async def microphone():
            for seq in range(57):
                yield bytes([seq]) * INPUT_FRAME_BYTES
            await assessed.wait()

        def log(event):
            if event["type"] == "input.assessed":
                assessed.set()

        async with serve_acoustic_websocket(factory, port=0) as server:
            port = server.sockets[0].getsockname()[1]
            await asyncio.wait_for(run_live(f"ws://127.0.0.1:{port}/acoustic", microphone(), Boundaries(),
                                            None, None, log), timeout=3)
        assert results == [distribution]
        assert samples == [b"".join(bytes([seq]) * INPUT_FRAME_BYTES for seq in range(48, 57))]

    asyncio.run(exercise())


@pytest.mark.parametrize("blocked_message", ["pcm", "speech_started"])
def test_speech_detection_stops_the_local_player_while_websocket_send_is_blocked(blocked_message):
    async def exercise():
        writing = asyncio.Event()
        stopped = asyncio.Event()
        transport_blocked = asyncio.Event()
        release_transport = asyncio.Event()
        sent = []
        events = []

        class Boundaries:
            has_pending_speech = True

            def feed(self, seq, _pcm):
                return [SpeechBoundary("speech_started", seq)]

        class Socket:
            async def send(self, data):
                kind = "pcm" if isinstance(data, bytes) else json.loads(data)["type"].removeprefix("input.")
                if kind == blocked_message:
                    transport_blocked.set()
                    await release_transport.wait()
                sent.append(data)

        class Player:
            def __init__(self):
                self.stdin = self
                self.returncode = None

            def write(self, _data):
                writing.set()

            async def drain(self):
                pass

            def kill(self):
                self.returncode = -9
                stopped.set()

            async def wait(self):
                await stopped.wait()
                return self.returncode

        async def open_player():
            return Player()

        async def microphone():
            yield bytes(INPUT_FRAME_BYTES)

        duplex = _Duplex(Socket(), Boundaries(), open_player, lambda _: None, events.append)
        duplex.committed = duplex.requested = 1
        duplex.pcm(OUTPUT_HEADER.pack(1, 0) + bytes((1, 0)))
        await asyncio.wait_for(writing.wait(), timeout=1)
        sender = asyncio.create_task(duplex.feed(microphone()))
        try:
            await asyncio.wait_for(transport_blocked.wait(), timeout=1)
            await asyncio.wait_for(stopped.wait(), timeout=1)
            assert duplex.fence == 1 and duplex.playback is None
            assert not sender.done()
        finally:
            release_transport.set()
            await asyncio.wait_for(sender, timeout=1)
        frame, control = sent
        assert frame == INPUT_HEADER.pack(0) + bytes(INPUT_FRAME_BYTES)
        assert json.loads(control) == {"type": "input.speech_started"}
        assert events[-1] == {"type": "client.playback_aborted", "generation": 1}

    asyncio.run(exercise())


@pytest.mark.parametrize("staged_at_limit", [False, True])
def test_live_client_discards_expired_input_and_commits_only_the_next_utterance(staged_at_limit):
    async def exercise():
        played = asyncio.Event()
        committed = []
        events = []
        spoken = []

        class Boundaries:
            has_pending_speech = False

            def feed(self, seq, _pcm):
                self.has_pending_speech = seq not in (22, 26)
                schedule = {
                    0: SpeechBoundary("speech_started", 0),
                    5: SpeechBoundary("draft", 5, 4),
                    15: SpeechBoundary("speech_resumed", 15),
                    18: SpeechBoundary("draft", 18, 17),
                    22: SpeechBoundary("commit", 22, 17),
                    23: SpeechBoundary("speech_started", 23),
                    25: SpeechBoundary("draft", 25, 24),
                    26: SpeechBoundary("commit", 26, 24),
                }
                if not staged_at_limit:
                    schedule[7] = SpeechBoundary("speech_resumed", 7)
                return [schedule[seq]] if seq in schedule else []

        def runtime(_messages, *, media, await_commit, cancelled):
            if await_commit() and not cancelled.is_set():
                committed.append(media)
                yield NativeAssistantTurn("Fresh answer", ())

        @contextmanager
        def factory():
            with AcousticTurnSession(runtime, lambda pcm, _cancelled: pcm, max_input_frames=8) as session:
                yield AcousticWebSocketSession(session, [{"role": "user", "content": ""}])

        async def frames():
            for seq in range(27):
                yield bytes([seq]) * INPUT_FRAME_BYTES
            await played.wait()

        async def open_player():
            pytest.fail("the fixture emits no speech frames")

        def log(event):
            events.append(event)
            if event["type"] == "playback.acknowledged":
                played.set()

        async with serve_acoustic_websocket(factory, port=0) as server:
            port = server.sockets[0].getsockname()[1]
            await asyncio.wait_for(run_live(f"ws://127.0.0.1:{port}/acoustic", frames(), Boundaries(),
                                            open_player, spoken.append, log), timeout=5)

        assert committed == [bytes([23]) * INPUT_FRAME_BYTES + bytes([24]) * INPUT_FRAME_BYTES]
        assert spoken == ["Fresh answer"]
        assert [event["seq"] for event in events if event["type"] == "client.input_expired"] == [8]
        assert [event["generation"] for event in events if event["type"] == "input.committed"] == [2]
        assert not any(event["type"] == "error" for event in events)

    asyncio.run(exercise())


def test_committed_turn_media_survives_a_replaced_draft_and_advances_on_ack(tmp_path):
    from PIL import Image

    def still(name, color):
        path = tmp_path / name
        Image.new("RGB", (24, 24), color).save(path)
        return {"path": name, "sha256": sha256(path.read_bytes()).hexdigest()}

    scene = {"video": {"fps": 2, "frames": [still("red.png", "red"), still("blue.png", "blue")]}}
    picture = {"image": still("green.png", "lime")}
    manifest = tmp_path / "media.json"
    manifest.write_text(json.dumps([scene, picture, None]))
    media = read_turn_media(manifest)

    async def exercise():
        acknowledged = [asyncio.Event() for _ in range(3)]
        committed, events = [], []

        class Boundaries:
            has_pending_speech = False

            def feed(self, seq, _pcm):
                schedule = {
                    0: ("speech_started", None), 1: ("draft", 0),
                    2: ("speech_resumed", None), 3: ("draft", 2), 4: ("commit", 2),
                    5: ("speech_started", None), 6: ("draft", 5), 7: ("commit", 5),
                    8: ("speech_started", None), 9: ("draft", 8), 10: ("commit", 8),
                }
                kind, edge = schedule[seq]
                return [SpeechBoundary(kind, seq, edge)]

        def run_turn(messages, *, media, await_commit, cancelled):
            if not await_commit():
                return
            current = messages[-1]["content"]
            if isinstance(current, list) and current[-1]["type"] == "video":
                committed.append([image.getpixel((0, 0)) for image in current[-1]["frames"]])
            elif isinstance(current, list):
                committed.append(current[-1]["image"].getpixel((0, 0)))
            else:
                committed.append(current)
            yield NativeAssistantTurn("Completed.\nNext line.", ())

        @contextmanager
        def factory():
            with AcousticTurnSession(run_turn, lambda *_: object()) as session:
                yield AcousticWebSocketSession(session, [{"role": "user", "content": ""}],
                                               accepts_current_image=True, accepts_current_video=True)

        async def frames():
            for seq in range(11):
                if seq in (5, 8):
                    await acknowledged[(seq - 5) // 3].wait()
                yield b"\0" * INPUT_FRAME_BYTES
            await acknowledged[2].wait()

        async def open_player():
            pytest.fail("this attachment scheduling test needs no speech")

        def log(event):
            events.append(event)
            if event["type"] == "playback.acknowledged":
                acknowledged[event["generation"] - 2].set()

        async with serve_acoustic_websocket(factory, port=0, accepts_current_image=True, accepts_current_video=True) as server:
            port = server.sockets[0].getsockname()[1]
            await asyncio.wait_for(run_live(f"ws://127.0.0.1:{port}/acoustic", frames(), Boundaries(),
                                            open_player, lambda _text: None, log, trace_final_text=True, turn_media=media), timeout=5)
        assert committed == [[(255, 0, 0), (0, 0, 255)], (0, 255, 0), ""]
        assert [(row["generation"], row["kind"]) for row in events if row["type"] == "client.media_committed"] == [
            (2, "video"), (3, "image"),
        ]
        assert [row["text"] for row in events if row["type"] == "response.text.final"] == ["Completed.\nNext line."] * 3

    asyncio.run(exercise())
    (tmp_path / "green.png").write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA-256 differs"):
        read_turn_media(manifest)


@pytest.mark.parametrize("trace_tools, observe_voice", [(False, False), (True, True)])
def test_live_client_cancels_uncommitted_draft_and_stops_speaker_for_barge_in(trace_tools, observe_voice):
    async def exercise():
        first_written = asyncio.Event()
        final_ack = asyncio.Event()
        saw_discard = asyncio.Event()
        committed = []
        players = []
        events = []
        spoken = []

        class Playback:
            def __init__(self):
                self.stdin = self
                self.returncode = None
                self.done = asyncio.Event()
                self.chunks = []

            def write(self, data):
                self.chunks.append(data)
                first_written.set()

            async def drain(self):
                await asyncio.sleep(0)

            def close(self):
                self.returncode = 0
                self.done.set()

            def kill(self):
                self.returncode = -9
                self.done.set()

            async def wait(self):
                await self.done.wait()
                return self.returncode

        class Boundaries:
            has_pending_speech = False

            def feed(self, seq, _pcm):
                return {
                    0: [SpeechBoundary("speech_started", 0)],
                    1: [SpeechBoundary("draft", 1, 0)],
                    2: [SpeechBoundary("speech_resumed", 2)],
                    3: [SpeechBoundary("draft", 3, 2)],
                    4: [SpeechBoundary("commit", 4, 2)],
                    5: [SpeechBoundary("speech_started", 5)],
                    6: [SpeechBoundary("draft", 6, 5)],
                    7: [SpeechBoundary("commit", 7, 5)],
                }.get(seq, [])

        def runtime(_messages, *, media, await_commit, cancelled):
            if not await_commit():
                return
            committed.append(media)
            if len(committed) == 1:
                yield NativeAssistantTurn("Interrupted answer", ())
                while not cancelled.is_set():
                    yield NativeSpeechFrame(b"\x01\x00" * 480)
                    cancelled.wait(0.015)
            else:
                call = NativeToolCall("lookup-1", "lookup", {"name": "frozen fixture"})
                yield NativeAssistantTurn("", (call,))
                yield NativeToolResult(call, "ok", {"opening_time": "9:15 AM"})
                yield NativeAssistantTurn("New answer", ())
                yield NativeSpeechFrame(b"\x02\x00" * 480)

        @contextmanager
        def factory():
            messages = [{"role": "user", "content": ""}]
            with AcousticTurnSession(runtime, lambda pcm, _cancelled: pcm, max_input_frames=80) as session:
                yield AcousticWebSocketSession(session, messages)

        async def frames():
            for index in range(53):
                if index == 5:
                    await first_written.wait()
                if index == 8:
                    await final_ack.wait()
                yield bytes([index]) * INPUT_FRAME_BYTES
            await saw_discard.wait()

        async def open_player():
            player = Playback()
            players.append(player)
            return player

        def log(event):
            events.append(event)
            if event["type"] == "playback.acknowledged" and event["generation"] == 3:
                final_ack.set()
            if event["type"] == "input.discarded":
                saw_discard.set()

        async with serve_acoustic_websocket(factory, port=0) as server:
            port = server.sockets[0].getsockname()[1]
            await asyncio.wait_for(run_live(f"ws://127.0.0.1:{port}/acoustic", frames(), Boundaries(),
                                            open_player, spoken.append, log, trace_tools=trace_tools,
                                            observe_voice=observe_voice), timeout=5)

        assert committed == [bytes(index for index in (0, 1, 2) for _ in range(INPUT_FRAME_BYTES)),
                             bytes(index for index in (3, 4, 5) for _ in range(INPUT_FRAME_BYTES))]
        assert spoken == ["Interrupted answer", "New answer"]
        assert all("text" not in row for row in events if row["type"] == "response.text.final")
        assert len(players) == 2 and players[0].returncode == -9 and players[1].returncode == 0
        assert set(players[0].chunks) == {b"\x01\x00" * 480}
        assert players[1].chunks == [b"\x02\x00" * 480]
        played = [event for event in events if event["type"] == "client.voice_played"]
        assert played == ([{"type": "client.voice_played", "generation": 3, "text": "New answer"}]
                          if observe_voice else [])
        assert {event["generation"] for event in events if event["type"] == "playback.acknowledged"} == {3}
        assert any(event["type"] == "response.cancel" and event["generation"] == 2 for event in events)
        request = next(event for event in events if event["type"] == "response.tool.call")
        result = next(event for event in events if event["type"] == "tool.result")
        if trace_tools:
            assert request["id"] == result["id"] == "lookup-1"
            assert request["arguments"] == {"name": "frozen fixture"}
            assert result["data"] == {"opening_time": "9:15 AM"}
        else:
            for event in (request, result):
                assert not {"id", "name", "data", "arguments"} & event.keys()

    asyncio.run(exercise())
