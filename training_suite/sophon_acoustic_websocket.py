"""Loopback WebSocket transport for an application-owned acoustic session.

Connect to /acoustic and wait for session.ready. An operator may also register
named speech variants at /acoustic/<name>. Each client binary message
starts with a network-order uint32 sequence (starting at zero) followed by one
20 ms frame of mono PCM16LE at 16 kHz. Each server binary message starts with
a network-order uint64 generation and uint32 per-generation sequence, followed
by mono PCM16LE at 24 kHz. Client controls and non-audio events are JSON text.

Send input.speech_stopped with through_seq (inclusive) to request a private
draft. When session.ready advertises current_image or current_video, the same control can
attach a single image or an ordered clip of JPEG or PNG frames. input.staged returns its generation. Send input.commit with generation
to release it, input.speech_started to interrupt, and playback.finished with
generation once a completed response has played. The playback client discards
queued audio for generations at or below a response.cancel fence.
When session.ready advertises native_floor, input.assess requests a private
turn decision for a buffered inclusive span. input.assessed returns its four
probabilities and through_seq. It cannot commit a turn or trigger speech.
When a caller no longer needs buffered input, input.discard_before with
before_seq releases frames strictly before that sequence without resetting
the stream. An uncommitted draft keeps its input until commit or interruption.

Supply --factory module:name, an application-owned context manager factory
yielding AcousticWebSocketSession. It can bind NativeTurnRuntime directly or
bind an allowlisted local MCP wrapper for the lifetime of the connection.
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import binascii
import hmac
import importlib
import io
import ipaddress
import json
import math
import re
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, ExitStack, asynccontextmanager
from dataclasses import dataclass
from http import HTTPStatus
from urllib.parse import urlsplit

from websockets.asyncio.server import Server, ServerConnection, serve
from websockets.http11 import Request, Response
from websockets.exceptions import ConnectionClosed

from training_suite.models.acoustic_input import AUDIO_SAMPLE_RATE
from training_suite.models.native_turn import NativeAssistantTurn
from training_suite.sophon_acoustic_protocol import INPUT_FRAME_BYTES, INPUT_HEADER, OUTPUT_HEADER, PATH, PROTOCOL, read_acoustic_token
from training_suite.sophon_acoustic_session import (
    AcousticTurnCancelled,
    AcousticTurnDone,
    AcousticTurnEvent,
    AcousticTurnSession,
)
from training_suite.sophon_runtime import NativeSpeechFailure, NativeSpeechFrame, NativeSpeechSegmentDone, NativeToolResult
from training_suite.sophon_speech import SAMPLE_RATE

_SPEECH_VARIANT_NAME = re.compile(r"[a-z][a-z0-9-]{0,31}")
_OUTPUT_PCM_BYTES = SAMPLE_RATE * 20 // 1_000 * 2
_MAX_CONTROL_BYTES = 1024
_MAX_IMAGE_BYTES = 512 * 1024
_MAX_IMAGE_PIXELS = 2_097_152
_MAX_IMAGE_CONTROL_BYTES = 4 * ((_MAX_IMAGE_BYTES + 2) // 3) + _MAX_CONTROL_BYTES
_MAX_VIDEO_FRAMES = 12
_MAX_VIDEO_PIXELS = 8_388_608
_MAX_VIDEO_ENCODED_BYTES = 4 * ((2 * 1024 * 1024 + 2) // 3)
_MAX_VIDEO_CONTROL_BYTES = _MAX_VIDEO_ENCODED_BYTES + 2 * _MAX_CONTROL_BYTES
_IMAGE_FORMATS = {"image/jpeg": "JPEG", "image/png": "PNG"}
_MAX_JSON_EVENT_BYTES = 65_536
_SEND_TIMEOUT_S = 3.0
_OUTPUT_POLL_S = 0.025
# Optional per-turn thinking level on input.speech_stopped; "auto" keeps the server profile's level.
_TURN_REASONING = ("auto", "off", "low", "high", "xhigh")

_CONTROLS = {
    "input.speech_started": None,
    "input.assess": "through_seq",
    "input.preview": "through_seq",
    "input.speech_stopped": "through_seq",
    "input.discard_before": "before_seq",
    "input.commit": "generation",
    "playback.finished": "generation",
}


@dataclass(frozen=True)
class AcousticWebSocketSession:
    """Session and prompt supplied by the application for one connection."""

    session: AcousticTurnSession
    messages: Sequence[dict]
    accepts_current_image: bool = False
    accepts_current_video: bool = False
    assess_turn: Callable | None = None


SessionFactory = Callable[[], AbstractContextManager[AcousticWebSocketSession]]


class _ProtocolError(ValueError):
    pass


def speech_variant_path(name: str) -> str:
    if not isinstance(name, str) or not _SPEECH_VARIANT_NAME.fullmatch(name):
        raise ValueError("speech variant names require a lowercase ASCII label")
    return f"{PATH}/{name}"


def acoustic_path_variant(path: str) -> str | None:
    if path == PATH:
        return None
    prefix = f"{PATH}/"
    if not path.startswith(prefix):
        raise ValueError("expected an acoustic WebSocket path")
    name = path.removeprefix(prefix)
    speech_variant_path(name)
    return name


def _unique_keys(pairs: list[tuple]) -> dict:
    values = dict(pairs)
    if len(values) != len(pairs):
        raise ValueError("duplicate JSON key")
    return values


def _control(message: str, *, accepts_current_image: bool, accepts_current_video: bool = False) -> tuple[str, int | None, dict | None]:
    size = len(message.encode("utf-8"))
    cap = _MAX_VIDEO_CONTROL_BYTES if accepts_current_video else (
        _MAX_IMAGE_CONTROL_BYTES if accepts_current_image else _MAX_CONTROL_BYTES
    )
    if size > cap:
        raise _ProtocolError("control_too_large")
    try:
        body = json.loads(message, object_pairs_hook=_unique_keys)
    except (ValueError, RecursionError):
        raise _ProtocolError("invalid_control") from None
    kind = body.get("type") if isinstance(body, dict) else None
    if not isinstance(kind, str) or kind not in _CONTROLS:
        raise _ProtocolError("unsupported_control")
    field = _CONTROLS[kind]
    expected = {"type"} if field is None else {"type", field}
    with_image = kind == "input.speech_stopped" and accepts_current_image and "image" in body
    with_video = kind == "input.speech_stopped" and accepts_current_video and "video" in body
    if kind == "input.assess":
        expected.update(("before_seq", "previous_reply"))
        before = body.get("before_seq")
        previous = body.get("previous_reply")
        if type(before) is not int or not 0 <= before < 2**32 or not isinstance(previous, str) or len(previous) > 300:
            raise _ProtocolError("invalid_control_value")
    if kind == "input.speech_stopped" and "reasoning" in body:
        if body["reasoning"] not in _TURN_REASONING:
            raise _ProtocolError("invalid_control_value")
        expected.add("reasoning")
    observe_transcript = kind == "input.commit" and "observe_transcript" in body
    if observe_transcript:
        if type(body["observe_transcript"]) is not bool:
            raise _ProtocolError("invalid_control_value")
        expected.add("observe_transcript")
    if with_image and with_video:
        raise _ProtocolError("invalid_control_fields")
    if with_video:
        expected.add("video")
    elif with_image:
        if size > _MAX_IMAGE_CONTROL_BYTES:
            raise _ProtocolError("control_too_large")
        expected.add("image")
    elif size > _MAX_CONTROL_BYTES:
        raise _ProtocolError("control_too_large")
    if body.keys() != expected:
        raise _ProtocolError("invalid_control_fields")
    if field is None:
        return kind, None, None
    value = body[field]
    lower, upper = (1, 2**64) if field == "generation" else (0, 2**32)
    if type(value) is not int or not lower <= value < upper:
        raise _ProtocolError("invalid_control_value")
    if kind == "input.assess":
        return kind, value, {"before_seq": before, "previous_reply": previous}
    if observe_transcript:
        return kind, value, {"observe_transcript": body["observe_transcript"]}
    if with_video:
        return kind, value, _decode_current_video(body["video"])
    return kind, value, _decode_current_image(body["image"]) if with_image else None


def _decode_current_image(payload) -> dict:
    from PIL import Image

    if not isinstance(payload, dict) or payload.keys() != {"mime_type", "base64"}:
        raise _ProtocolError("invalid_current_image")
    mime_type, data = payload["mime_type"], payload["base64"]
    if not isinstance(mime_type, str) or mime_type not in _IMAGE_FORMATS or not isinstance(data, str):
        raise _ProtocolError("invalid_current_image")
    try:
        raw = base64.b64decode(data, validate=True)
        if not 0 < len(raw) <= _MAX_IMAGE_BYTES:
            raise ValueError("image byte count")
        with Image.open(io.BytesIO(raw), formats=[_IMAGE_FORMATS[mime_type]]) as decoded:
            if not 0 < decoded.width * decoded.height <= _MAX_IMAGE_PIXELS or getattr(decoded, "n_frames", 1) != 1:
                raise ValueError("image size or frame count")
            return {"type": "image", "image": decoded.convert("RGB")}
    except (OSError, ValueError, binascii.Error, Image.DecompressionBombError):
        raise _ProtocolError("invalid_current_image") from None


def _decode_current_video(payload) -> dict:
    if not isinstance(payload, dict) or payload.keys() != {"fps", "frames"}:
        raise _ProtocolError("invalid_current_video")
    fps, frames = payload["fps"], payload["frames"]
    if (type(fps) not in {int, float} or not 0.1 <= fps <= 30 or not math.isfinite(fps)
            or not isinstance(frames, list) or not 2 <= len(frames) <= _MAX_VIDEO_FRAMES):
        raise _ProtocolError("invalid_current_video")
    if (any(not isinstance(frame, dict) or not isinstance(frame.get("base64"), str) for frame in frames)
            or sum(len(frame["base64"]) for frame in frames) > _MAX_VIDEO_ENCODED_BYTES):
        raise _ProtocolError("invalid_current_video")
    decoded = []
    pixels = 0
    for frame in frames:
        try:
            image = _decode_current_image(frame)["image"]
        except _ProtocolError:
            raise _ProtocolError("invalid_current_video") from None
        pixels += image.width * image.height
        if pixels > _MAX_VIDEO_PIXELS or (decoded and image.size != decoded[0].size):
            raise _ProtocolError("invalid_current_video")
        decoded.append(image)
    return {"type": "video", "frames": decoded, "fps": fps}


def _with_current_media(messages: Sequence[dict], media: dict | None) -> Sequence[dict]:
    if media is None:
        return messages
    current = messages[-1]
    content = current["content"]
    parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
    return [*messages[:-1], {**current, "content": [*parts, media]}]


def _is_loopback(name: str | None) -> bool:
    if name == "localhost":
        return True
    if name is None:
        return False
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


def _validate_local_url(url: str, schemes: set[str]) -> bool:
    try:
        parsed = urlsplit(url)
        return (
            parsed.scheme in schemes and _is_loopback(parsed.hostname)
            and parsed.username is None and parsed.password is None
            and not parsed.path and not parsed.query and not parsed.fragment
            and (parsed.port is None or parsed.port > 0)
            and not any(char.isspace() or ord(char) < 32 for char in url)
        )
    except ValueError:
        return False


def _handshake(socket: ServerConnection, request: Request, paths: Mapping[str, SessionFactory],
               token: str | None = None) -> Response | None:
    if request.path not in paths:
        return socket.respond(HTTPStatus.NOT_FOUND, "Unknown acoustic route\n")
    hosts = request.headers.get_all("Host")
    if len(hosts) != 1 or not _validate_local_url(f"//{hosts[0]}", {""}):
        return socket.respond(HTTPStatus.FORBIDDEN, "A loopback Host is required\n")
    headers = request.headers.get_all("Authorization")
    if token is not None and (len(headers) != 1 or not hmac.compare_digest(
        headers[0].encode("utf-8"), f"Bearer {token}".encode("ascii"),
    )):
        return socket.respond(HTTPStatus.UNAUTHORIZED, "The acoustic session requires authorization\n")
    return None


async def _send(socket: ServerConnection, payload: dict | bytes) -> None:
    if isinstance(payload, dict):
        payload = json.dumps(payload, ensure_ascii=False, allow_nan=False)
        if len(payload.encode("utf-8")) > _MAX_JSON_EVENT_BYTES:
            raise ValueError("native acoustic event exceeds the wire budget")
    async with asyncio.timeout(_SEND_TIMEOUT_S):
        await socket.send(payload)


class _Connection:
    def __init__(self, socket: ServerConnection, owned: AcousticWebSocketSession, executor: ThreadPoolExecutor,
                 *, private_details=False):
        self.socket = socket
        self.session = owned.session
        self.messages = owned.messages
        self.accepts_current_image = owned.accepts_current_image
        self.accepts_current_video = owned.accepts_current_video
        self.executor = executor
        self.private_details = private_details
        self.replies: asyncio.Queue[dict] = asyncio.Queue(maxsize=16)
        self.next_input_seq = 0
        self.audio_generation = 0
        self.next_output_seq = 0
        self.terminal_generation = None
        self.assess_turn = owned.assess_turn
        self.assessment = None

    def _reply(self, event: dict) -> None:
        try:
            self.replies.put_nowait(event)
        except asyncio.QueueFull:
            raise _ProtocolError("control_backlog") from None

    async def _assess(self, pcm, through_seq, previous_reply):
        # A private native prefill with its own cache can run while the
        # session continues receiving frames and generating a reply.
        reply = {"type": "input.assessed", "through_seq": through_seq}
        try:
            reply["probabilities"] = await asyncio.to_thread(self.assess_turn, pcm, previous_reply=previous_reply)
        except (RuntimeError, ValueError, OSError) as error:
            reply.update(probabilities=None, reason="assessment_failed", error_type=type(error).__name__)
        self._reply(reply)

    async def read(self) -> None:
        async for message in self.socket:
            if isinstance(message, bytes):
                if len(message) != INPUT_HEADER.size + INPUT_FRAME_BYTES:
                    raise _ProtocolError("invalid_audio_frame")
                seq, = INPUT_HEADER.unpack_from(message)
                if seq != self.next_input_seq:
                    raise _ProtocolError("audio_sequence_gap")
                try:
                    self.session.append_audio(seq, message[INPUT_HEADER.size:])
                except BufferError:
                    raise _ProtocolError("audio_buffer_full") from None
                self.next_input_seq += 1
                continue

            kind, value, media = _control(message, accepts_current_image=self.accepts_current_image,
                                          accepts_current_video=self.accepts_current_video)
            if kind == "input.assess":
                if self.assess_turn is None or self.assessment is not None and not self.assessment.done():
                    raise _ProtocolError("invalid_turn_assessment")
                try:
                    pcm = self.session.input_span(media["before_seq"], value)
                except ValueError:
                    self._reply({"type": "input.assessed", "through_seq": value, "probabilities": None,
                                 "reason": "audio_span_unavailable"})
                else:
                    self.assessment = asyncio.create_task(self._assess(pcm, value, media["previous_reply"]))
            elif kind == "input.speech_started":
                self.session.speech_started()
            elif kind == "input.preview":
                if self.assess_turn is None:
                    raise _ProtocolError("unsupported_control")
                try:
                    generation = self.session.speech_stopped(self.messages, through_seq=value, preparing=True)
                except (RuntimeError, ValueError):
                    raise _ProtocolError("invalid_speech_boundary") from None
                self._reply({"type": "input.previewed", "generation": generation, "through_seq": value})
            elif kind == "input.speech_stopped":
                try:
                    generation = self.session.speech_stopped(_with_current_media(self.messages, media), through_seq=value,
                                                             reasoning=json.loads(message).get("reasoning"))
                except (RuntimeError, ValueError):
                    self._reply({"type": "input.rejected", "reason": "invalid_speech_boundary"})
                else:
                    self._reply({"type": "input.staged", "generation": generation, "through_seq": value})
            elif kind == "input.commit":
                observe = bool(media and media["observe_transcript"])
                if observe and not self.private_details:
                    raise _ProtocolError("unsupported_control")
                if self.session.commit(value, observe_transcript=observe):
                    self._reply({"type": "input.committed", "generation": value})
                else:
                    self._reply({"type": "input.rejected", "reason": "stale_generation", "generation": value})
            elif kind == "input.discard_before":
                if self.session.discard_before(value):
                    self._reply({"type": "input.discarded", "before_seq": value})
                else:
                    self._reply({"type": "input.rejected", "reason": "invalid_discard_boundary", "before_seq": value})
            elif value == self.terminal_generation and self.session.playback_finished(value):
                self._reply({"type": "playback.acknowledged", "generation": value})
            else:
                self._reply({"type": "input.rejected", "reason": "playback_pending", "generation": value})

    async def _flush_replies(self) -> None:
        while not self.replies.empty():
            await _send(self.socket, self.replies.get_nowait())

    async def _send_current(self, generation: int, payload: dict | bytes) -> bool:
        # Give ingress a chance to invalidate even a dequeued event when fast
        # socket writes would otherwise complete without yielding.
        await asyncio.sleep(0)
        await self._flush_replies()
        if not self.session.is_current(generation):
            return False
        if isinstance(payload, dict) and payload["type"] == "response.done":
            self.terminal_generation = generation
        await _send(self.socket, payload)
        return True

    async def _audio(self, generation: int, frame: NativeSpeechFrame) -> None:
        if frame.sample_rate_hz != SAMPLE_RATE or not frame.pcm or len(frame.pcm) % 2:
            raise ValueError("invalid native speech frame")
        if self.audio_generation != generation:
            self.audio_generation, self.next_output_seq = generation, 0
        for offset in range(0, len(frame.pcm), _OUTPUT_PCM_BYTES):
            data = OUTPUT_HEADER.pack(generation, self.next_output_seq) + frame.pcm[offset:offset + _OUTPUT_PCM_BYTES]
            if not await self._send_current(generation, data):
                return
            self.next_output_seq += 1

    async def _event(self, envelope: AcousticTurnEvent) -> None:
        generation, event = envelope.generation, envelope.event
        if isinstance(event, AcousticTurnCancelled):
            await _send(self.socket, {"type": "response.cancel", "generation": generation, "reason": "barge_in"})
            if generation != self.terminal_generation:
                await _send(self.socket, {"type": "response.done", "generation": generation, "status": "cancelled"})
            return
        if isinstance(event, NativeSpeechFrame):
            await self._audio(generation, event)
            return
        if isinstance(event, NativeAssistantTurn):
            if event.text:
                await self._send_current(generation, {
                    "type": "response.text.final", "generation": generation, "text": event.text,
                    **({"phase": "progress"} if event.calls or event.disposition == "progress" else {}),
                })
            for call in event.calls:
                if not await self._send_current(generation, {
                    "type": "response.tool.call", "generation": generation,
                    "id": call.id, "name": call.name, "arguments": call.arguments,
                }):
                    break
        elif isinstance(event, NativeToolResult):
            await self._send_current(generation, {
                "type": "tool.result", "generation": generation, "id": event.call.id, "name": event.call.name,
                "status": event.status, "data": event.data,
            })
        elif isinstance(event, NativeSpeechFailure):
            await self._send_current(generation, {"type": "response.speech_error", "generation": generation})
        elif isinstance(event, NativeSpeechSegmentDone):
            await self._send_current(generation, {"type": "response.speech.segment_done", "generation": generation,
                                                  "phase": "progress"})
        elif isinstance(event, AcousticTurnDone):
            payload = {
                "type": "response.done", "generation": generation, "status": event.status,
            }
            if event.error_code:
                payload["error_code"] = event.error_code
            if event.disposition == "ignored":
                payload["reason"] = "conversation_ignored"
            if self.private_details and event.transcript is not None:
                payload["transcript"] = event.transcript
            await self._send_current(generation, payload)
        else:
            raise TypeError("unrecognized native acoustic event")

    async def write(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            await self._flush_replies()
            item = await loop.run_in_executor(self.executor, self.session.receive, _OUTPUT_POLL_S)
            if item is None:
                continue
            await self._flush_replies()
            await self._event(item)


async def _handle(socket: ServerConnection, factory: SessionFactory, speech_variant: str | None = None,
                  *, private_details=False) -> None:
    loop = asyncio.get_running_loop()
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="native-acoustic-websocket")
    stack = ExitStack()
    tasks = []
    cleanup = None
    connection = None

    def open_session():
        return stack.enter_context(factory())

    async def stop_tasks() -> None:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def close_application():
        nonlocal cleanup
        if cleanup is None:
            cleanup = loop.run_in_executor(executor, stack.close)
        return cleanup

    try:
        application = await loop.run_in_executor(executor, open_session)
        ready = {
            "type": "session.ready", "protocol": PROTOCOL,
            "input": {"encoding": "pcm_s16le", "sample_rate_hz": AUDIO_SAMPLE_RATE, "channels": 1,
                      "frame_samples": INPUT_FRAME_BYTES // 2, "header": "uint32-be sequence", "discard_before": True,
                      "max_buffered_frames": application.session.max_input_frames},
            "output": {"encoding": "pcm_s16le", "sample_rate_hz": SAMPLE_RATE, "channels": 1,
                       "max_frame_samples": _OUTPUT_PCM_BYTES // 2, "header": "uint64-be generation, uint32-be sequence"},
        }
        trace_id = application.session.turn_timing_trace_id or application.session.input_trace_id
        if trace_id is not None:
            ready["turn_timing_trace_id"] = trace_id
        if speech_variant is not None:
            ready["speech_variant"] = speech_variant
        if application.assess_turn is not None:
            ready["input"]["native_floor"] = True
            ready["input"]["native_preview"] = True
        if private_details:
            ready["input"]["observe_transcript"] = True
        if application.accepts_current_image:
            ready["input"]["current_image"] = {
                "mime_types": list(_IMAGE_FORMATS), "max_bytes": _MAX_IMAGE_BYTES, "max_pixels": _MAX_IMAGE_PIXELS,
            }
        if application.accepts_current_video:
            ready["input"]["current_video"] = {
                "mime_types": list(_IMAGE_FORMATS), "max_frames": _MAX_VIDEO_FRAMES,
                "max_encoded_bytes": _MAX_VIDEO_ENCODED_BYTES, "max_pixels": _MAX_VIDEO_PIXELS,
                "min_fps": 0.1, "max_fps": 30,
            }
        await _send(socket, ready)
        connection = _Connection(socket, application, executor, private_details=private_details)
        tasks = [asyncio.create_task(connection.read()), asyncio.create_task(connection.write())]
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in tasks:
            if task in done:
                task.result()
    except _ProtocolError as exc:
        await stop_tasks()
        close_application()
        try:
            await _send(socket, {"type": "error", "code": str(exc)})
            await socket.close(1008, str(exc))
        except (ConnectionClosed, TimeoutError):
            pass
    except ConnectionClosed:
        pass
    except TimeoutError:
        await stop_tasks()
        close_application()
        await socket.close(1011, "outbound timeout")
    finally:
        await stop_tasks()
        if connection is not None and connection.assessment is not None:
            await asyncio.gather(connection.assessment, return_exceptions=True)
        try:
            await asyncio.shield(close_application())
        finally:
            executor.shutdown(wait=False)


@asynccontextmanager
async def serve_acoustic_websocket(
    factory: SessionFactory, *, host: str = "127.0.0.1", port: int = 8765,
    allowed_origins: Sequence[str] = (), max_sessions: int = 4, accepts_current_image: bool = False,
    accepts_current_video: bool = False, token: str | None = None,
    speech_variants: Mapping[str, SessionFactory] | None = None,
) -> AsyncIterator[Server]:
    """Bind the transport to a loopback address and yield the running server."""
    if not ipaddress.ip_address(host).is_loopback:
        raise ValueError("the acoustic WebSocket requires a loopback IP address")
    if type(port) is not int or not 0 <= port <= 65_535:
        raise ValueError("port must be a valid TCP port")
    if type(max_sessions) is not int or max_sessions <= 0:
        raise ValueError("max_sessions must be a positive integer")
    if any(not _validate_local_url(origin, {"http", "https"}) for origin in allowed_origins):
        raise ValueError("browser origins must be explicit loopback HTTP(S) origins")

    paths = {PATH: factory, **{speech_variant_path(name): session_factory
                               for name, session_factory in (speech_variants or {}).items()}}
    active_sessions = 0

    async def handler(socket):
        nonlocal active_sessions
        if active_sessions >= max_sessions:
            await socket.close(1013, "acoustic session capacity")
            return
        active_sessions += 1
        try:
            path = socket.request.path
            await _handle(socket, paths[path], acoustic_path_variant(path),
                          private_details=token is not None and "Origin" not in socket.request.headers)
        finally:
            active_sessions -= 1

    async with serve(
        handler, host, port, origins=(None, *allowed_origins),
        process_request=lambda socket, request: _handshake(socket, request, paths, token),
        compression=None, max_size=_MAX_VIDEO_CONTROL_BYTES if accepts_current_video else (
            _MAX_IMAGE_CONTROL_BYTES if accepts_current_image else _MAX_CONTROL_BYTES),
        max_queue=8, write_limit=16_384, close_timeout=1,
    ) as server:
        yield server


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--factory", required=True, help="Application acoustic session factory, as module:name")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--origin", action="append", default=[], help="An allowed local browser Origin")
    parser.add_argument("--max-sessions", type=int, default=4)
    parser.add_argument("--current-image", action="store_true", help="Allow bounded image controls for supporting factories")
    args = parser.parse_args(argv)
    module, sep, name = args.factory.partition(":")
    if not (module and sep and name):
        parser.error("--factory requires module:name")
    factory = getattr(importlib.import_module(module), name)
    if not callable(factory):
        parser.error("--factory must reference a callable")

    async def run():
        async with serve_acoustic_websocket(
            factory, host=args.host, port=args.port, allowed_origins=args.origin, max_sessions=args.max_sessions,
            accepts_current_image=args.current_image,
        ) as server:
            await server.serve_forever()

    try:
        asyncio.run(run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
