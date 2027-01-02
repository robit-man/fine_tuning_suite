from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
from contextlib import contextmanager
from functools import partial
from hashlib import sha256
from pathlib import Path
from threading import Event, get_ident
from types import SimpleNamespace

import pytest

pytest.importorskip("websockets")
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosedError, InvalidStatus

from test_native_turn_runtime import ScriptedBackplane
from training_suite.sophon_acoustic_session import INPUT_FRAME_BYTES, AcousticTurnSession
from training_suite.sophon_acoustic_websocket import (
    INPUT_HEADER,
    OUTPUT_HEADER,
    PATH,
    PROTOCOL,
    AcousticWebSocketSession,
    serve_acoustic_websocket,
)
from training_suite.sophon_harness_session import PhosphorConversation
from training_suite.sophon_runtime import NativeSpeechFrame, NativeToolResult, NativeTurnRuntime

pytest_plugins = ("test_sophon_mcp",)

_MESSAGES = [{"role": "system", "content": "Use the configured fixture."}, {"role": "user", "content": ""}]
_ALLOWED_ORIGIN = "http://localhost:7860"


def _url(server, path=PATH):
    return f"ws://127.0.0.1:{server.sockets[0].getsockname()[1]}{path}"


def _input(seq):
    return INPUT_HEADER.pack(seq) + bytes(INPUT_FRAME_BYTES)


async def _control(socket, kind, **fields):
    await socket.send(json.dumps({"type": kind, **fields}))


async def _read(socket):
    message = await asyncio.wait_for(socket.recv(), 3)
    return json.loads(message) if isinstance(message, str) else message


async def _stage(socket, sequence):
    await socket.send(_input(sequence))
    await _control(socket, "input.speech_stopped", through_seq=sequence)
    event = await _read(socket)
    assert event["type"] == "input.staged" and event["through_seq"] == sequence
    return event["generation"]


def test_native_socket_records_only_the_committed_pcm_with_its_trace_identity(tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="training_suite.sophon_acoustic_session.input_digest")
    trace_dir = tmp_path / "pcm"
    frames = []

    def embed(pcm, _cancelled):
        frames.append(pcm)
        return object()

    @contextmanager
    def factory():
        with AcousticTurnSession(lambda *_args, **_options: iter(()), embed, trace_input_pcm_dir=trace_dir) as session:
            yield AcousticWebSocketSession(session, _MESSAGES)

    async def check():
        async with serve_acoustic_websocket(factory, port=0) as server:
            async with connect(_url(server), proxy=None) as socket:
                ready = await _read(socket)
                trace_id = ready["turn_timing_trace_id"]
                draft = await _stage(socket, 0)
                await _control(socket, "input.speech_started")
                await socket.send(INPUT_HEADER.pack(1) + bytes([8]) * INPUT_FRAME_BYTES)
                await _control(socket, "input.speech_stopped", through_seq=0)
                accepted = await _read(socket)
                assert accepted["type"] == "input.staged" and accepted["generation"] > draft
                assert not list(trace_dir.iterdir())
                await _control(socket, "input.commit", generation=accepted["generation"])
                assert (await _read(socket))["type"] == "input.committed"
                pcm, = trace_dir.iterdir()
                assert pcm.name == f"{trace_id}-{accepted['generation']}.pcm"
                assert pcm.stat().st_mode & 0o777 == 0o600
                assert pcm.read_bytes() == bytes(INPUT_FRAME_BYTES)
                record, = [json.loads(row.message) for row in caplog.records if row.name.endswith(".input_digest")]
                assert record == {"type": "trace.input.committed", "session": trace_id,
                                  "generation": accepted["generation"], "frames": 1,
                                  "pcm_sha256": sha256(pcm.read_bytes()).hexdigest(), "pcm_file": pcm.name}

    asyncio.run(check())
    assert frames and all(frame == bytes(INPUT_FRAME_BYTES) for frame in frames)


def test_fixed_pcm_replay_commits_the_complete_fixture_without_a_playback_ack(tmp_path, monkeypatch):
    experiments = Path(__file__).resolve().parents[1] / "experiments"
    for directory in ("phosphor-prism", "sophon-omni-native"):
        monkeypatch.syspath_prepend(str(experiments / directory))
    from replay_prism_exact_pcm import capture, fixed_fixture

    raw = b"\x2c\x01" * (INPUT_FRAME_BYTES // 2 + 9)
    (tmp_path / "fixture.pcm").write_bytes(raw)
    fixture = fixed_fixture(tmp_path / "inventory.json", {"prompt_sha256": "fixture", "pcm_sha256": sha256(raw).hexdigest()})
    expected = raw + bytes(-len(raw) % INPUT_FRAME_BYTES)
    out = tmp_path / "captures"
    out.mkdir()
    observed = tmp_path / "pcm"
    token = "test-token-for-an-operator-session"

    def run_turn(*_args, await_commit, **_options):
        if await_commit():
            yield NativeSpeechFrame(b"\x17\x01" * 240)

    @contextmanager
    def factory():
        with AcousticTurnSession(run_turn, lambda *_: object(), trace_input_pcm_dir=observed) as session:
            yield AcousticWebSocketSession(session, _MESSAGES)

    @contextmanager
    def use_workspace(_path, _append):
        yield SimpleNamespace(snapshot=dict)

    async def check():
        async with serve_acoustic_websocket(factory, token=token, port=0, max_sessions=1) as server:
            case = {"id": "fixture", "initial_files": {}, "turns": [{}]}
            args = SimpleNamespace(out=out, url=_url(server), timeout=3, capacity_timeout=3)
            async with connect(args.url, additional_headers={"Authorization": f"Bearer {token}"}, proxy=None) as held:
                assert (await _read(held))["type"] == "session.ready"
                pending = asyncio.create_task(capture(args, case, fixture, token, use_workspace))
                await asyncio.sleep(.25)
                assert not list(observed.glob("*.pcm"))
            result = await pending
            assert result["error"] is None and result["terminal_status"] == "ok"
            assert result["precommit_capacity_refusals"] >= 1
            assert result["fixture"]["committed_pcm_sha256"] == sha256(expected).hexdigest()
            assert result["commit_sent_to_first_nonzero_pcm_ms"] >= 0
            assert [event["type"] for event in result["events"]] == ["input.committed", "response.done"]
            pcm, = observed.iterdir()
            assert pcm.read_bytes() == expected

    asyncio.run(check())


def test_tool_enabled_loopback_requires_the_operator_token():
    token = "test-token-for-an-operator-session"
    model = ScriptedBackplane("Test.<|im_end|>")

    @contextmanager
    def factory():
        with AcousticTurnSession(NativeTurnRuntime(model).run_committed_turn, lambda *_: object()) as session:
            yield AcousticWebSocketSession(session, _MESSAGES)

    async def check():
        async with serve_acoustic_websocket(factory, port=0, token=token) as server:
            with pytest.raises(InvalidStatus) as failure:
                async with connect(_url(server), proxy=None):
                    pytest.fail("unauthenticated websocket opened")
            assert failure.value.response.status_code == 401
            async with connect(_url(server), proxy=None, additional_headers={"Authorization": f"Bearer {token}"}) as socket:
                assert (await _read(socket))["type"] == "session.ready"

    asyncio.run(check())


def test_only_opted_in_native_operator_receives_committed_transcript():
    token = "test-token-for-operator-observatory"
    words = "This is the recognized turn."

    def run_turn(_messages, *, media, await_commit, **_options):
        if await_commit():
            media.reference_transcript = words
        yield from ()

    @contextmanager
    def factory():
        with AcousticTurnSession(run_turn, lambda *_: SimpleNamespace()) as session:
            yield AcousticWebSocketSession(session, _MESSAGES)

    async def check():
        auth = {"Authorization": f"Bearer {token}"}
        async with serve_acoustic_websocket(factory, port=0, token=token, allowed_origins=(_ALLOWED_ORIGIN,)) as server:
            for origin, option in ((None, False), (None, True), (_ALLOWED_ORIGIN, True)):
                async with connect(_url(server), additional_headers=auth, origin=origin, proxy=None) as socket:
                    assert (await _read(socket))["input"].get("observe_transcript", False) is (origin is None)
                    generation = await _stage(socket, 0)
                    await _control(socket, "input.commit", generation=generation,
                                   **({"observe_transcript": True} if option else {}))
                    if origin is not None:
                        assert await _read(socket) == {"type": "error", "code": "unsupported_control"}
                        continue
                    assert (await _read(socket))["type"] == "input.committed"
                    assert (await _read(socket)).get("transcript") == (words if option else None)

    asyncio.run(check())


def test_speech_variants_share_token_and_single_native_model_slot():
    token = "test-token-for-registered-speech-variants"
    headers = {"Authorization": f"Bearer {token}"}
    model = ScriptedBackplane("A spoken test.<|im_end|>")

    class Speech:
        def __init__(self, sample):
            self.sample = sample

        def frames(self, text, language, *, cancelled):
            assert text == "A spoken test." and language == "en" and not cancelled.is_set()
            yield self.sample * 24

    @contextmanager
    def factory(sample):
        runtime = NativeTurnRuntime(model, Speech(sample))
        with AcousticTurnSession(runtime.run_committed_turn, lambda *_: object()) as session:
            yield AcousticWebSocketSession(session, _MESSAGES)

    async def speak(socket, sample):
        generation = await _stage(socket, 0)
        await _control(socket, "input.commit", generation=generation)
        for _ in range(5):
            event = await _read(socket)
            if isinstance(event, bytes):
                assert event[OUTPUT_HEADER.size:] == sample * 24
                return
        pytest.fail("the selected speech worker did not stream PCM")

    async def check():
        async with serve_acoustic_websocket(
            partial(factory, b"\x01\x00"), port=0, max_sessions=1, token=token,
            speech_variants={"guard": partial(factory, b"\x02\x00")},
        ) as server:
            named = _url(server, "/acoustic/guard")
            with pytest.raises(InvalidStatus) as unauthorized:
                async with connect(named, proxy=None):
                    pytest.fail("unauthenticated speech variant opened")
            assert unauthorized.value.response.status_code == 401
            with pytest.raises(InvalidStatus) as unknown:
                async with connect(_url(server, "/acoustic/unknown"), proxy=None, additional_headers=headers):
                    pytest.fail("unregistered speech variant opened")
            assert unknown.value.response.status_code == 404

            async with connect(named, proxy=None, additional_headers=headers) as trial:
                assert (await _read(trial))["speech_variant"] == "guard"
                async with connect(_url(server), proxy=None, additional_headers=headers) as busy:
                    with pytest.raises(ConnectionClosedError) as capacity:
                        await _read(busy)
                    assert capacity.value.rcvd.code == 1013
                await speak(trial, b"\x02\x00")

    asyncio.run(check())


def test_loopback_commits_then_streams_typed_mcp_and_binary_pcm(mcp_tools):
    model = ScriptedBackplane(
        'Checking. <tool_call>{"name":"read_fixture","arguments":{"filter":{"motor":"test-motor"}}}</tool_call>'
        '<|im_end|>',
        "The motor runs at 120 rpm.<|im_end|>",
    )
    encodes, stopped = [], Event()

    def embed(pcm, cancelled):
        assert not cancelled.is_set()
        encodes.append(pcm)
        return object()

    class Speech:
        def frames(self, text, language, *, cancelled):
            assert language == "en" and not cancelled.is_set()
            yield b"\x01\x00" * 960 if text == "Checking." else b"\x02\x00"

    @contextmanager
    def factory():
        entry_thread = get_ident()
        runtime = NativeTurnRuntime(model, Speech())
        with AcousticTurnSession(partial(mcp_tools.run_committed_turn, runtime), embed) as session:
            yield AcousticWebSocketSession(session, _MESSAGES)
        assert get_ident() == entry_thread
        stopped.set()

    async def check():
        async with serve_acoustic_websocket(factory, port=0, allowed_origins=[_ALLOWED_ORIGIN]) as server:
            async with connect(_url(server), origin=_ALLOWED_ORIGIN, proxy=None) as socket:
                ready = await _read(socket)
                assert ready["type"] == "session.ready" and ready["protocol"] == PROTOCOL
                assert ready["input"]["sample_rate_hz"] == 16_000
                assert ready["output"]["sample_rate_hz"] == 24_000
                generation = await _stage(socket, 0)
                with pytest.raises(TimeoutError):
                    await asyncio.wait_for(socket.recv(), 0.05)
                await _control(socket, "input.commit", generation=generation)
                assert await _read(socket) == {"type": "input.committed", "generation": generation}
                events, pcm = [], []
                while not events or events[-1]["type"] != "response.done":
                    item = await _read(socket)
                    if isinstance(item, bytes):
                        assert OUTPUT_HEADER.unpack_from(item) == (generation, len(pcm))
                        pcm.append(item[OUTPUT_HEADER.size:])
                    else:
                        assert item["generation"] == generation
                        events.append(item)
                assert [event["type"] for event in events] == [
                    "response.text.final", "response.tool.call", "tool.result", "response.text.final", "response.done",
                ]
                call, result = events[1:3]
                assert call["name"] == result["name"] == "read_fixture"
                assert call["id"] == result["id"] == model.prompts[-1][0][-1]["tool_call_id"]
                assert result["data"]["structuredContent"] == {"rpm": 120}
                assert events[-1]["status"] == "ok"
                assert pcm == [b"\x01\x00" * 480] * 2 + [b"\x02\x00"]
                assert encodes == [bytes(INPUT_FRAME_BYTES)]
                await _control(socket, "playback.finished", generation=generation)
                assert await _read(socket) == {"type": "playback.acknowledged", "generation": generation}
            assert await asyncio.to_thread(stopped.wait, 3)

    asyncio.run(check())


def test_tool_budget_error_keeps_completed_effects_for_the_next_committed_turn():
    torch = pytest.importorskip("torch")
    call = '<tool_call>{"name":"save_note","arguments":{}}</tool_call><|im_end|>'
    model = ScriptedBackplane(call, call, "The note was saved.<|im_end|>")
    definitions = [{"type": "function", "function": {"name": "save_note", "parameters": {"type": "object"}}}]
    dispatched = []

    def dispatch(request, _cancelled):
        dispatched.append(request.id)
        return NativeToolResult(request, "ok", {"saved": True})

    def embed(_pcm, _cancelled):
        return SimpleNamespace(embeddings=torch.ones(1, 2, 2), attention_mask=torch.tensor([[True, True]]))

    @contextmanager
    def factory():
        runtime = NativeTurnRuntime(model)
        conversation = PhosphorConversation(partial(runtime.run_committed_turn, tools=definitions, dispatch=dispatch,
                                                      speak=False, max_tool_rounds=1))
        with AcousticTurnSession(conversation, embed) as session:
            yield AcousticWebSocketSession(session, _MESSAGES)

    async def check():
        async with serve_acoustic_websocket(factory, port=0) as server:
            async with connect(_url(server), proxy=None) as socket:
                assert (await _read(socket))["type"] == "session.ready"
                first = await _stage(socket, 0)
                await _control(socket, "input.commit", generation=first)
                assert (await _read(socket))["type"] == "input.committed"
                call_event, result_event, terminal = [await _read(socket) for _ in range(3)]
                assert call_event["type"] == "response.tool.call" and call_event["name"] == "save_note"
                assert result_event["type"] == "tool.result" and result_event["data"] == {"saved": True}
                assert terminal == {"type": "response.done", "generation": first, "status": "error",
                                    "error_code": "tool_budget_exhausted"}
                await _control(socket, "playback.finished", generation=first)
                assert (await _read(socket))["type"] == "playback.acknowledged"
                second = await _stage(socket, 1)
                await _control(socket, "input.commit", generation=second)
                assert (await _read(socket))["type"] == "input.committed"
                assert (await _read(socket))["text"] == "The note was saved."
                assert (await _read(socket))["status"] == "ok"
                assert dispatched == [result_event["id"]]

    asyncio.run(check())
    history = model.prompts[-1][0]
    assert "ended before its final reply" in history[1]["content"]
    assert history[2]["tool_calls"][0]["id"] == history[3]["tool_call_id"] == dispatched[0]
    assert json.loads(history[3]["content"])["data"] == {"saved": True}


@pytest.mark.parametrize("kind", ["image", "video"])
def test_current_media_is_bound_to_one_audio_draft(kind):
    Image = pytest.importorskip("PIL.Image")
    observed = []

    def picture(color):
        pixels = io.BytesIO()
        Image.new("RGB", (30, 20), color).save(pixels, format="PNG")
        return {"mime_type": "image/png", "base64": base64.b64encode(pixels.getvalue()).decode()}

    frame = picture((0, 255, 0))
    if kind == "video":
        supplied = {"fps": 2, "frames": [frame, picture((255, 0, 0))]}
        invalid = {**supplied, "fps": 0}
    else:
        supplied = frame
        invalid = {**frame, "mime_type": "image/jpeg"}
    support = {f"accepts_current_{kind}": True}

    def responses(messages, *, media, cancelled, await_commit):
        if await_commit():
            observed.append(messages[-1]["content"])
            yield NativeSpeechFrame(b"\x01\x00")

    @contextmanager
    def factory():
        with AcousticTurnSession(responses, lambda pcm, _: len(pcm)) as session:
            yield AcousticWebSocketSession(session, _MESSAGES, **support)

    async def check():
        async with serve_acoustic_websocket(factory, port=0, **support) as server:
            async with connect(_url(server), proxy=None) as socket:
                ready = await _read(socket)
                assert ready["input"][f"current_{kind}"]["mime_types"] == ["image/jpeg", "image/png"]
                for seq, media in enumerate([{kind: supplied}, {}]):
                    await socket.send(_input(seq))
                    await _control(socket, "input.speech_stopped", through_seq=seq, **media)
                    staged = await _read(socket)
                    generation = staged["generation"]
                    await _control(socket, "input.commit", generation=generation)
                    assert (await _read(socket))["type"] == "input.committed"
                    assert (await _read(socket))[OUTPUT_HEADER.size:] == b"\x01\x00"
                    assert await _read(socket) == {"type": "response.done", "generation": generation, "status": "ok"}
                    await _control(socket, "playback.finished", generation=generation)
                    assert (await _read(socket))["type"] == "playback.acknowledged"
                await _control(socket, "input.speech_stopped", through_seq=2, **{kind: invalid})
                assert await _read(socket) == {"type": "error", "code": f"invalid_current_{kind}"}

    asyncio.run(check())
    assert len(observed) == 2
    media = observed[0][1]
    assert media["type"] == kind
    if kind == "video":
        assert media["fps"] == 2
        assert [frame.getpixel((0, 0)) for frame in media["frames"]] == [(0, 255, 0), (255, 0, 0)]
    else:
        assert media["image"].size == (30, 20)
        assert media["image"].getpixel((0, 0)) == (0, 255, 0)
    assert observed[1] == ""


def test_loopback_barge_in_fences_dequeued_audio_and_disconnect_cancels_generation():
    pytest.importorskip("torch")
    dequeued, release_dequeued, interrupted = Event(), Event(), Event()
    second_speech_cancelled, stopped = Event(), Event()
    model = ScriptedBackplane("First reply.<|im_end|>", "Second reply.<|im_end|>")

    class Speech:
        def frames(self, text, _language, *, cancelled):
            if text == "First reply.":
                yield b"\x01\x00"
                yield b"\xff\x00"
            else:
                yield b"\x02\x00"
                assert cancelled.wait(3)
                second_speech_cancelled.set()

    class ObservedSession(AcousticTurnSession):
        def receive(self, timeout=None):
            item = super().receive(timeout)
            if item is not None and isinstance(item.event, NativeSpeechFrame) and item.event.pcm == b"\xff\x00":
                dequeued.set()
                assert release_dequeued.wait(3)
            return item

        def speech_started(self):
            generation = super().speech_started()
            if generation is not None:
                interrupted.set()
            return generation

    @contextmanager
    def factory():
        with ObservedSession(NativeTurnRuntime(model, Speech()).run_committed_turn, lambda *_: object()) as session:
            yield AcousticWebSocketSession(session, _MESSAGES)
        stopped.set()

    async def check():
        async with serve_acoustic_websocket(factory, port=0) as server:
            try:
                async with connect(_url(server), proxy=None) as socket:
                    assert (await _read(socket))["type"] == "session.ready"
                    first = await _stage(socket, 0)
                    await _control(socket, "input.commit", generation=first)
                    assert (await _read(socket))["type"] == "input.committed"
                    assert (await _read(socket))["text"] == "First reply."
                    assert await _read(socket) == OUTPUT_HEADER.pack(first, 0) + b"\x01\x00"
                    assert await asyncio.to_thread(dequeued.wait, 2)
                    await _control(socket, "input.speech_started")
                    assert await asyncio.to_thread(interrupted.wait, 2)
                    release_dequeued.set()
                    assert await _read(socket) == {"type": "response.cancel", "generation": first, "reason": "barge_in"}
                    assert await _read(socket) == {"type": "response.done", "generation": first, "status": "cancelled"}
                    second = await _stage(socket, 1)
                    await _control(socket, "input.commit", generation=first)
                    assert (await _read(socket))["reason"] == "stale_generation"
                    await _control(socket, "input.commit", generation=second)
                    assert (await _read(socket))["generation"] == second
                    assert (await _read(socket))["text"] == "Second reply."
                    assert await _read(socket) == OUTPUT_HEADER.pack(second, 0) + b"\x02\x00"
                assert await asyncio.to_thread(second_speech_cancelled.wait, 2)
                assert await asyncio.to_thread(stopped.wait, 2)
            finally:
                release_dequeued.set()

    asyncio.run(check())


def test_origin_host_and_wire_validation_precede_application_execution():
    opened = []

    @contextmanager
    def factory():
        opened.append(True)
        with AcousticTurnSession(
            lambda *_args, **_options: pytest.fail("unexpected native turn"), lambda *_: object(), max_input_frames=1,
        ) as session:
            yield AcousticWebSocketSession(session, _MESSAGES)

    async def check():
        async with serve_acoustic_websocket(
            factory, port=0, allowed_origins=[_ALLOWED_ORIGIN], max_sessions=8,
        ) as server:
            for options, status, path in [
                ({"origin": "https://remote.invalid"}, 403, PATH),
                ({"origin": "null"}, 403, PATH),
                ({"additional_headers": {"Host": "remote.invalid"}}, 403, PATH),
                ({}, 404, "/other"),
            ]:
                with pytest.raises(InvalidStatus) as caught:
                    await connect(_url(server, path), proxy=None, **options)
                assert caught.value.response.status_code == status
            assert not opened
            for payload, code in [
                (json.dumps({"type": "input.speech_stopped", "through_seq": 0, "tools": []}),
                 "invalid_control_fields"),
                ('{"type":"input.speech_started","type":"input.speech_started"}', "invalid_control"),
                (_input(1), "audio_sequence_gap"),
                (b"odd", "invalid_audio_frame"),
            ]:
                async with connect(_url(server), origin=_ALLOWED_ORIGIN, proxy=None) as socket:
                    assert (await _read(socket))["type"] == "session.ready"
                    await socket.send(payload)
                    assert await _read(socket) == {"type": "error", "code": code}
                    with pytest.raises(ConnectionClosedError) as caught:
                        await _read(socket)
                    assert caught.value.rcvd.code == 1008
            async with connect(_url(server), origin=_ALLOWED_ORIGIN, proxy=None) as socket:
                assert (await _read(socket))["type"] == "session.ready"
                await socket.send(_input(0))
                await socket.send(_input(1))
                assert await _read(socket) == {"type": "error", "code": "audio_buffer_full"}
            async with connect(_url(server), origin=_ALLOWED_ORIGIN, proxy=None) as socket:
                assert (await _read(socket))["type"] == "session.ready"
                await socket.send(bytes(1025))
                with pytest.raises(ConnectionClosedError) as caught:
                    await _read(socket)
                assert caught.value.rcvd.code == 1009

        with pytest.raises(ValueError, match="loopback"):
            async with serve_acoustic_websocket(factory, host="0.0.0.0", port=0):
                pytest.fail("public listener")
        with pytest.raises(ValueError, match="browser origins"):
            async with serve_acoustic_websocket(factory, port=0, allowed_origins=["https://remote.invalid"]):
                pytest.fail("remote browser origin enabled")

    asyncio.run(check())


def test_caller_can_release_old_frames_during_continuous_listening():
    encoded = []

    def embed(pcm, _cancelled):
        encoded.append(pcm)
        return object()

    def reply(_messages, *, media, cancelled, await_commit):
        if await_commit():
            assert media is not None and not cancelled.is_set()
        yield from ()

    @contextmanager
    def factory():
        with AcousticTurnSession(reply, embed, max_input_frames=3) as session:
            yield AcousticWebSocketSession(session, _MESSAGES)

    async def check():
        async with serve_acoustic_websocket(factory, port=0) as server:
            async with connect(_url(server), proxy=None) as socket:
                assert (await _read(socket))["input"]["discard_before"]
                await _control(socket, "input.discard_before", before_seq=1)
                assert (await _read(socket))["reason"] == "invalid_discard_boundary"
                for seq in range(12):
                    await socket.send(INPUT_HEADER.pack(seq) + bytes([seq]) * INPUT_FRAME_BYTES)
                    await _control(socket, "input.discard_before", before_seq=seq)
                    assert await _read(socket) == {"type": "input.discarded", "before_seq": seq}
                first = await _stage(socket, 12)
                await _control(socket, "input.discard_before", before_seq=13)
                assert (await _read(socket))["reason"] == "invalid_discard_boundary"
                await _control(socket, "input.commit", generation=first)
                assert (await _read(socket))["type"] == "input.committed"
                assert (await _read(socket))["status"] == "ok"

    asyncio.run(check())
    assert encoded == [bytes([11]) * INPUT_FRAME_BYTES + bytes(INPUT_FRAME_BYTES)]
