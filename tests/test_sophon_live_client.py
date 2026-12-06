import asyncio
from contextlib import contextmanager

import pytest

pytest.importorskip("websockets")

from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall
from training_suite.sophon_acoustic_session import AcousticTurnSession, INPUT_FRAME_BYTES
from training_suite.sophon_acoustic_websocket import AcousticWebSocketSession, serve_acoustic_websocket
from training_suite.sophon_live_client import run_live
from training_suite.sophon_runtime import NativeSpeechFrame, NativeToolResult
from training_suite.sophon_vad import SpeechBoundary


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


@pytest.mark.parametrize("trace_tools", [False, True])
def test_live_client_cancels_uncommitted_draft_and_stops_speaker_for_barge_in(trace_tools):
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
                                            open_player, spoken.append, log, trace_tools=trace_tools), timeout=5)

        assert committed == [bytes(index for index in (0, 1, 2) for _ in range(INPUT_FRAME_BYTES)),
                             bytes(index for index in (3, 4, 5) for _ in range(INPUT_FRAME_BYTES))]
        assert spoken == ["Interrupted answer", "New answer"]
        assert len(players) == 2 and players[0].returncode == -9 and players[1].returncode == 0
        assert set(players[0].chunks) == {b"\x01\x00" * 480}
        assert players[1].chunks == [b"\x02\x00" * 480]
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
