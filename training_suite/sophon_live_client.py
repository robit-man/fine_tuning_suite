"""Use a local microphone and PulseAudio-compatible speaker with native Sophon duplex."""

from __future__ import annotations

import asyncio
from base64 import b64encode
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing, suppress
from time import monotonic_ns
from urllib.parse import urlsplit

from websockets.asyncio.client import connect

from training_suite.sophon_acoustic_session import INPUT_FRAME_BYTES
from training_suite.sophon_acoustic_websocket import (
    INPUT_HEADER, OUTPUT_HEADER, PROTOCOL, _IMAGE_FORMATS, _MAX_IMAGE_BYTES, _MAX_VIDEO_FRAMES, _control,
    acoustic_path_variant, read_acoustic_token,
)
from training_suite.sophon_speech import SAMPLE_RATE
from training_suite.sophon_vad import SileroSpeechProbability, SophonVoiceBoundaries


async def stop_process(process: asyncio.subprocess.Process) -> None:
    if process.returncode is None:
        with suppress(ProcessLookupError):
            process.kill()
    await process.wait()


def read_turn_media(path: Path) -> list[dict]:
    """Load local media in committed-turn order for the native microphone client."""
    turns = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(turns, list):
        raise ValueError("turn media must be a JSON array")

    def still(reference):
        if (not isinstance(reference, dict) or not {"path"} <= reference.keys() <= {"path", "sha256"}
                or not isinstance(reference["path"], str)):
            raise ValueError("a still requires a filename and can include its SHA-256")
        source = path.parent / reference["path"]
        by_extension = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png"}
        mime = by_extension.get(source.suffix.lower().removeprefix("."))
        if mime not in _IMAGE_FORMATS:
            raise ValueError(f"unsupported still image format for {source.name}")
        with source.open("rb") as stream:
            data = stream.read(_MAX_IMAGE_BYTES + 1)
        if not data or len(data) > _MAX_IMAGE_BYTES:
            raise ValueError(f"still image exceeds the native byte limit or is empty: {source.name}")
        if "sha256" in reference and sha256(data).hexdigest() != reference["sha256"]:
            raise ValueError(f"turn media SHA-256 differs for {source.name}")
        return {"mime_type": mime, "base64": b64encode(data).decode("ascii")}

    result = []
    for index, item in enumerate(turns):
        if item is None:
            result.append({})
            continue
        if not isinstance(item, dict) or item.keys() not in ({"video"}, {"image"}):
            raise ValueError(f"turn {index + 1} requires one image, one video, or null")
        kind, reference = next(iter(item.items()))
        if kind == "image":
            media = {kind: still(reference)}
        else:
            if (not isinstance(reference, dict) or reference.keys() != {"fps", "frames"}
                    or not isinstance(reference["frames"], list)
                    or not 2 <= len(reference["frames"]) <= _MAX_VIDEO_FRAMES):
                raise ValueError(f"turn {index + 1} video requires frames and fps")
            media = {kind: {"fps": reference["fps"], "frames": [still(frame) for frame in reference["frames"]]}}
        try:
            _control(json.dumps({"type": "input.speech_stopped", "through_seq": 0, **media}),
                     accepts_current_image=True, accepts_current_video=True)
        except ValueError as error:
            raise ValueError(f"turn {index + 1} media violates the native acoustic contract: {error}") from error
        result.append(media)
    return result


class _Duplex:
    def __init__(self, socket, boundaries, open_player, report, log, *, trace_tools=False, trace_final_text=False, prebuffer_ms=0,
                 max_buffered_frames=None, turn_media=(), reasoning=None, observe_voice=False, observe_transcript=False):
        self.socket = socket
        self.reasoning = reasoning
        self.boundaries = boundaries
        self.remote_turn = getattr(boundaries, "remote_turn_policy", None)
        self.open_player = open_player
        self.report = report
        self.log = log
        self.trace_tools = trace_tools
        self.trace_final_text = trace_final_text
        self.observe_voice = observe_voice
        self.observe_transcript = observe_transcript
        self.observed_text = ""
        self.observed_audio = False
        self.observed_failure = False
        self.spoken_segments = []
        self.prebuffer_ms = prebuffer_ms
        self.max_buffered_frames = max_buffered_frames
        self.failure = asyncio.get_running_loop().create_future()
        self.staged = asyncio.Queue(maxsize=1)
        self.native_preview = False
        self.send_lock = asyncio.Lock()
        self.requested = self.committed = self.fence = 0
        self.pcm_sequence = 0
        self.playback = None
        self.playback_permitted = asyncio.Event()
        self.playback_permitted.set()
        self.pending_reply = ""
        self.turn_media = iter(turn_media)
        self.attachment = next(self.turn_media, {})

    async def control(self, kind, **fields):
        async with self.send_lock:
            await self.socket.send(json.dumps({"type": kind, **fields}))

    async def finish(self, generation):
        async with self.send_lock:
            if generation == self.committed and generation > self.fence:
                await self.socket.send(json.dumps({"type": "playback.finished", "generation": generation}))

    def playback_failure(self, task):
        if not task.cancelled() and (error := task.exception()) is not None and not self.failure.done():
            self.failure.set_exception(error)

    def finish_observed_segment(self):
        if self.observed_text and self.observed_audio and not self.observed_failure:
            if len(self.spoken_segments) < 16:
                self.spoken_segments.append(self.observed_text[:4096])
        self.observed_text = ""
        self.observed_audio = self.observed_failure = False

    async def play(self, generation, frames):
        initial = bytearray()
        output_ended = False
        if self.prebuffer_ms:
            try:
                async with asyncio.timeout(self.prebuffer_ms / 1_000):
                    while len(initial) < self.prebuffer_ms * SAMPLE_RATE * 2 // 1_000:
                        frame = await frames.get()
                        if frame is None:
                            output_ended = True
                            break
                        initial.extend(frame)
            except TimeoutError:
                pass
        process = await self.open_player()
        self.log({"type": "client.playback_opened", "generation": generation})
        try:
            if initial:
                await self.playback_permitted.wait()
                process.stdin.write(initial)
                await process.stdin.drain()
            while not output_ended:
                frame = await frames.get()
                if frame is None:
                    output_ended = True
                else:
                    await self.playback_permitted.wait()
                    process.stdin.write(frame)
                    await process.stdin.drain()
            process.stdin.close()
            if await process.wait():
                raise RuntimeError("the audio playback process failed")
            if generation > self.fence and hasattr(self.boundaries, "record_playback"):
                self.boundaries.record_playback(self.pending_reply)
            if self.observe_voice and generation == self.committed and generation > self.fence:
                for text in self.spoken_segments:
                    self.log({"type": "client.voice_played", "generation": generation, "text": text})
            self.log({"type": "client.playback_drained", "generation": generation})
            await self.finish(generation)
            if self.playback is not None and self.playback[0] == generation:
                self.playback = None
        finally:
            if process.returncode is None:
                await stop_process(process)
                self.log({"type": "client.playback_aborted", "generation": generation})

    def cancel_playback(self, through_generation):
        if self.playback is None or self.playback[0] > through_generation:
            return None
        _, _, task = self.playback
        self.playback = None
        task.cancel()
        return task

    async def abort_playback(self, through_generation):
        if (task := self.cancel_playback(through_generation)) is not None:
            await asyncio.gather(task, return_exceptions=True)

    async def send_pcm(self, seq, pcm, *, speech_started):
        stopping = None
        if speech_started:
            self.fence = max(self.fence, self.committed, self.requested)
            self.log({"type": "client.speech_detected", "seq": seq})
            # Stop the local player even if the transport is blocked sending this frame.
            stopping = self.cancel_playback(self.fence)
        try:
            await self.socket.send(INPUT_HEADER.pack(seq) + pcm)
            if speech_started:
                await self.control("input.speech_started")
        finally:
            if stopping is not None:
                await asyncio.gather(stopping, return_exceptions=True)

    def pcm(self, data):
        if len(data) <= OUTPUT_HEADER.size or (len(data) - OUTPUT_HEADER.size) % 2:
            raise RuntimeError("invalid PCM frame from the native server")
        generation, sequence = OUTPUT_HEADER.unpack_from(data)
        if generation <= self.fence:
            self.log({"type": "client.playback_frame_dropped", "generation": generation, "seq": sequence})
            return
        if generation != self.committed or sequence != self.pcm_sequence:
            raise RuntimeError("unexpected generation or sequence in the native playback stream")
        self.pcm_sequence += 1
        if self.playback is None:
            if sequence != 0:
                raise RuntimeError("native PCM continued after playback drained")
            self.log({"type": "client.first_pcm_received", "generation": generation})
            frames = asyncio.Queue(maxsize=3000)
            task = asyncio.create_task(self.play(generation, frames))
            task.add_done_callback(self.playback_failure)
            self.playback = generation, frames, task
        if self.playback[0] != generation:
            raise RuntimeError("two playback generations overlapped")
        pcm = data[OUTPUT_HEADER.size:]
        if self.observe_voice and not self.observed_audio:
            self.observed_audio = any(pcm)
        self.playback[1].put_nowait(pcm)

    async def receive(self):
        async for message in self.socket:
            if isinstance(message, bytes):
                self.pcm(message)
                continue
            event = json.loads(message)
            kind = event["type"]
            generation = event.get("generation")
            fields = ("type", "generation", "status", "through_seq", "before_seq", "reason", "code", "phase", "error_type")
            if self.trace_tools and kind in {"response.tool.call", "tool.result"}:
                fields += ("id", "name", "arguments", "data")
            if self.trace_final_text and kind == "response.text.final" and generation > self.fence:
                fields += ("text",)
            self.log({key: event[key] for key in fields if key in event})
            if kind == "input.assessed" and self.remote_turn is not None:
                self.remote_turn.receive(event)
            elif kind == "input.staged":
                self.staged.put_nowait(event)
            elif kind == "input.committed":
                if generation != self.requested or generation <= self.committed:
                    raise RuntimeError("unexpected native commit acknowledgement")
                self.committed = generation
                self.pending_reply = ""
                self.spoken_segments.clear()
                self.observed_text = ""
                self.observed_audio = self.observed_failure = False
                self.pcm_sequence = 0
                if self.attachment:
                    self.log({"type": "client.media_committed", "generation": generation, "kind": next(iter(self.attachment))})
                self.attachment = next(self.turn_media, {})
            elif kind == "response.cancel":
                self.fence = max(self.fence, generation)
                await self.abort_playback(self.fence)
            elif kind == "response.done" and generation > self.fence:
                if generation != self.committed:
                    raise RuntimeError("native completion named an uncommitted generation")
                if self.observe_transcript and isinstance(event.get("transcript"), str):
                    self.log({"type": "input.transcript", "generation": generation, "text": event["transcript"][:4096]})
                if self.observe_voice:
                    self.finish_observed_segment()
                if event["status"] == "ok" and self.playback is not None:
                    self.playback[1].put_nowait(None)
                else:
                    await self.abort_playback(generation)
                    await self.finish(generation)
            elif kind == "response.text.final" and generation > self.fence:
                if self.observe_voice:
                    if self.observed_text:
                        self.finish_observed_segment()
                    self.observed_text = event["text"]
                self.pending_reply = event["text"]
                self.report(event["text"])
            elif self.observe_voice and generation == self.committed and generation > self.fence:
                if kind == "response.speech_error":
                    self.observed_failure = True
                elif kind == "response.speech.segment_done":
                    self.finish_observed_segment()
            if kind in {"input.rejected", "error"}:
                raise RuntimeError(f"native acoustic server rejected the stream: {event.get('reason') or event.get('code')}")

    async def feed(self, frames):
        generation = None
        previewing = False
        through_seq = None
        retained_from = 0
        expired = False
        limit = self.max_buffered_frames
        discard_interval = 50 if limit is None else min(50, max(1, limit // 2))
        preroll = getattr(self.boundaries, "preroll_frames", 24)
        if limit is not None:
            preroll = min(preroll, limit // 4)
        seq = 0
        async for pcm in frames:
            if limit is not None and seq - retained_from >= limit:
                if generation is not None or previewing:
                    await self.control("input.speech_started")
                    generation = through_seq = None
                    previewing = False
                await self.control("input.discard_before", before_seq=seq)
                if not expired:
                    self.log({"type": "client.input_expired", "seq": seq, "max_buffered_frames": limit})
                expired = True
                retained_from = seq
            update_playback = getattr(self.boundaries, "set_playback_active", None)
            if callable(update_playback):
                update_playback(self.playback is not None and not expired)
            was_paused = not self.playback_permitted.is_set()
            boundaries = self.boundaries.feed(seq, pcm)
            pending = any(event.kind == "interruption_pending" for event in boundaries)
            if pending:
                self.playback_permitted.clear()
                self.log({"type": "client.interruption_pending", "seq": seq})
            started = not expired and any(boundary.kind in {"speech_started", "speech_resumed"}
                                          for boundary in boundaries)
            if started:
                generation = through_seq = None
                previewing = False
            await self.send_pcm(seq, pcm, speech_started=started)
            if started or expired:
                self.playback_permitted.set()
            if pending or (started and not was_paused and any(boundary.kind == "speech_started" for boundary in boundaries)):
                # Between periodic idle discards the server can hold more
                # than one pre-roll. Keep the start of the current utterance
                # aligned with the acoustic question without trimming resumes.
                before = seq + 1 - preroll
                if before > retained_from:
                    await self.control("input.discard_before", before_seq=before)
                    retained_from = before
            if self.remote_turn is not None and (request := self.remote_turn.take_request()) is not None:
                # A new utterance can request pre-roll that was released at
                # the last commit or idle trim. Keep the requested endpoint
                # and score the same retained input available to the draft.
                request["before_seq"] = max(retained_from, request["before_seq"])
                if expired or request["before_seq"] > request["through_seq"]:
                    self.remote_turn.receive({"through_seq": request["through_seq"]})
                else:
                    await self.control("input.assess", **request)
            if expired:
                # Discard the entire interrupted input until the detector closes it.
                # A trailing fragment cannot commit as a separate request.
                ended = any(boundary.kind == "commit" for boundary in boundaries)
                if ended or not self.boundaries.has_pending_speech or (seq + 1) % discard_interval == 0:
                    await self.control("input.discard_before", before_seq=seq + 1)
                    retained_from = seq + 1
                if ended or not self.boundaries.has_pending_speech:
                    expired = False
                seq += 1
                continue
            for boundary in boundaries:
                if boundary.kind == "backchannel":
                    await self.control("input.discard_before", before_seq=seq + 1)
                    retained_from = seq + 1
                    self.playback_permitted.set()
                    self.log({"type": "client.backchannel", "seq": seq})
                elif boundary.kind == "preview" and self.native_preview and not self.attachment:
                    await self.control("input.preview", through_seq=boundary.through_seq)
                    previewing = True
                elif boundary.kind == "draft":
                    previewing = False
                    level = self.reasoning() if self.reasoning is not None else None
                    choice = {"reasoning": level} if level not in (None, "auto") else {}
                    await self.control("input.speech_stopped", through_seq=boundary.through_seq, **choice,
                                       **self.attachment)
                    staged = await asyncio.wait_for(self.staged.get(), timeout=3)
                    if staged["through_seq"] != boundary.through_seq:
                        raise RuntimeError("native server staged the wrong input boundary")
                    generation, through_seq = staged["generation"], staged["through_seq"]
                elif boundary.kind == "commit" and generation is not None:
                    self.requested = generation
                    observation = {"observe_transcript": True} if self.observe_transcript else {}
                    await self.control("input.commit", generation=generation, **observation)
                    retained_from = through_seq + 1
                    generation = through_seq = None
            if seq >= discard_interval and seq % discard_interval == 0 and not self.boundaries.has_pending_speech:
                before = seq - preroll
                if before > retained_from:
                    await self.control("input.discard_before", before_seq=before)
                    retained_from = before
            seq += 1


async def run_live(
    url: str,
    frames: AsyncIterator[bytes],
    boundaries: SophonVoiceBoundaries,
    open_player: Callable[[], Awaitable[asyncio.subprocess.Process]],
    report: Callable[[str], None],
    log: Callable[[dict], None],
    *,
    trace_tools: bool = False,
    trace_final_text: bool = False,
    observe_voice: bool = False,
    token: str | None = None,
    prebuffer_ms: int = 0,
    turn_media: tuple[dict, ...] | list[dict] = (),
    reasoning: Callable[[], str | None] | None = None,
) -> None:
    """`reasoning` is read at each speech stop; a level other than None or "auto" overrides the server's."""
    endpoint = urlsplit(url)
    if (endpoint.scheme != "ws" or endpoint.hostname not in {"127.0.0.1", "::1", "localhost"}
            or endpoint.username is not None or endpoint.password is not None
            or endpoint.query or endpoint.fragment):
        raise ValueError("native audio requires a loopback ws:// URL")
    speech_variant = acoustic_path_variant(endpoint.path)
    if type(prebuffer_ms) is not int or not 0 <= prebuffer_ms <= 2_000:
        raise ValueError("playback prebuffer must be between 0 and 2000 milliseconds")
    headers = {"Authorization": f"Bearer {token}"} if token is not None else None
    async with connect(url, proxy=None, max_size=65_536, close_timeout=2, additional_headers=headers) as socket:
        reply = json.loads(await asyncio.wait_for(socket.recv(), timeout=10))
        if (reply.get("type") != "session.ready" or reply.get("protocol") != PROTOCOL
                or reply.get("speech_variant") != speech_variant
                or reply["input"].get("frame_samples") != INPUT_FRAME_BYTES // 2
                or reply["input"].get("sample_rate_hz") != 16_000
                or reply["output"].get("sample_rate_hz") != SAMPLE_RATE
                or any(reply[key].get("encoding") != "pcm_s16le" or reply[key].get("channels") != 1
                       for key in ("input", "output"))):
            raise RuntimeError("unexpected native acoustic wire format")
        if getattr(boundaries, "remote_turn_policy", None) is not None and reply["input"].get("native_floor") is not True:
            raise RuntimeError("Prism did not advertise its native turn question")
        if trace_id := reply.get("turn_timing_trace_id"):
            log({"type": "client.trace_session", "session": trace_id})
        if speech_variant is not None:
            log({"type": "client.speech_variant", "name": speech_variant})
        limit = reply["input"].get("max_buffered_frames")
        if limit is not None and (type(limit) is not int or limit < 1 or reply["input"].get("discard_before") is not True):
            raise RuntimeError("invalid acoustic buffer contract")
        for attachment in turn_media:
            if any(f"current_{kind}" not in reply["input"] for kind in attachment):
                raise ValueError("the acoustic server does not advertise the requested turn media")
        log({"type": "client.session_ready"})
        duplex = _Duplex(socket, boundaries, open_player, report, log, trace_tools=trace_tools, trace_final_text=trace_final_text,
                         prebuffer_ms=prebuffer_ms, max_buffered_frames=limit, turn_media=turn_media,
                         reasoning=reasoning, observe_voice=observe_voice,
                         observe_transcript=observe_voice and reply["input"].get("observe_transcript") is True)
        duplex.native_preview = reply["input"].get("native_preview") is True
        tasks = (asyncio.create_task(duplex.feed(frames)), asyncio.create_task(duplex.receive()), duplex.failure)
        try:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            await duplex.abort_playback(duplex.committed)


async def microphone(args, log):
    detector = SileroSpeechProbability(args.vad_model)
    echo = None
    profile = getattr(args, "echo_profile", None)
    profile_sha256 = getattr(args, "echo_profile_sha256", None)
    if bool(profile) != bool(profile_sha256):
        raise ValueError("Pass both --echo-profile and --echo-profile-sha256 for the synchronized input")
    if profile is not None:
        from training_suite.sophon_echo import PlaybackAwareInput

        if args.source != "@DEFAULT_SOURCE@":
            raise ValueError("The echo profile supplies the hardware source. Omit --source.")
        echo = PlaybackAwareInput(profile, profile_sha256, detector)
    boundaries = SophonVoiceBoundaries(
        echo if echo is not None else detector, commit_silence_ms=args.commit_silence_ms,
        on_speech_state=echo.set_speech_active if echo is not None else None,
    )

    async def effective_device(value, kind):
        if value != f"@DEFAULT_{kind.upper()}@":
            return value
        process = await asyncio.create_subprocess_exec("pactl", f"get-default-{kind}", stdout=asyncio.subprocess.PIPE)
        output, _ = await process.communicate()
        device = output.decode().strip()
        if process.returncode or not device:
            raise RuntimeError(f"cannot resolve the default audio {kind}")
        return device

    if echo is None:
        source, sink = await asyncio.gather(effective_device(args.source, "source"), effective_device(args.sink, "sink"))
        capture_args = ("parec", "--raw", "--rate=16000", "--format=s16le", "--channels=1", "--latency-msec=40",
                        "--client-name=Phosphor microphone", f"--device={source}")
        frame_bytes = INPUT_FRAME_BYTES
    else:
        sink = await effective_device(args.sink, "sink")
        if sink != echo.sink:
            raise ValueError("The selected speaker does not match the synchronized echo profile")
        source = echo.device
        capture_args = ("arecord", "--quiet", "--file-type=raw", "--rate=16000", "--format=S16_LE",
                        f"--channels={echo.channels}", f"--device={source}")
        frame_bytes = echo.frame_bytes
    route = {"type": "client.audio_route", "source": source, "sink": sink}
    if echo is not None:
        route["echo_profile_sha256"] = profile_sha256
    log(route)

    async def capture():
        recorder = await asyncio.create_subprocess_exec(*capture_args, stdout=asyncio.subprocess.PIPE)
        try:
            while True:
                frame = await recorder.stdout.readexactly(frame_bytes)
                yield echo.filter(frame) if echo is not None else frame
        except asyncio.IncompleteReadError:
            raise RuntimeError("the microphone capture stream ended") from None
        finally:
            await stop_process(recorder)

    async def open_player():
        return await asyncio.create_subprocess_exec(
            "pacat", "--playback", "--raw", f"--rate={SAMPLE_RATE}", "--format=s16le", "--channels=1",
            "--latency-msec=40", "--client-name=Phosphor speech", f"--device={sink}",
            stdin=asyncio.subprocess.PIPE,
        )

    manifest = getattr(args, "turn_media", None)
    async with aclosing(capture()) as frames:
        await run_live(args.url, frames, boundaries, open_player, lambda text: print(text, flush=True), log,
                       trace_tools=args.trace_tools, token=read_acoustic_token(args.token_file) if args.token_file else None,
                       trace_final_text=getattr(args, "trace_final_text", False),
                       prebuffer_ms=args.playback_prebuffer_ms,
                       turn_media=read_turn_media(manifest) if manifest else ())


def run_cli(args):
    trace_final_text = getattr(args, "trace_final_text", False)

    async def run(log):
        loop = asyncio.get_running_loop()
        task = asyncio.create_task(microphone(args, log))
        terminated = False

        def stop():
            nonlocal terminated
            terminated = True
            task.cancel()

        loop.add_signal_handler(signal.SIGTERM, stop)
        try:
            await task
        except asyncio.CancelledError:
            if not terminated:
                raise
        finally:
            loop.remove_signal_handler(signal.SIGTERM)

    if not args.events:
        if args.trace_tools:
            raise SystemExit("--trace-tools requires --events")
        if trace_final_text:
            raise SystemExit("--trace-final-text requires --events")
        asyncio.run(run(lambda _event: None))
        return
    clock = monotonic_ns()
    opener = (lambda path, flags: os.open(path, flags, 0o600)) if args.trace_tools or trace_final_text else None
    with open(args.events, "x", encoding="utf-8", opener=opener) as output:
        def log(event):
            now = monotonic_ns()
            output.write(json.dumps({"elapsed_ms": (now - clock) / 1e6, "monotonic_ns": now, **event}) + "\n")
            output.flush()

        asyncio.run(run(log))
