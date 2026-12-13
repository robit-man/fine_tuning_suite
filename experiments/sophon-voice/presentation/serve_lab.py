"""Serve a voice evaluation report and its loopback, tool-free live lab."""

from argparse import ArgumentParser
import asyncio
from base64 import b64decode
from collections import deque
from contextlib import aclosing, suppress
from dataclasses import asdict
from hashlib import sha256
import io
import json
from math import isfinite
import os
from pathlib import Path
import re
from secrets import compare_digest, token_hex, token_urlsafe
from struct import Struct
from threading import Event, Lock
from time import monotonic
from urllib.parse import urlsplit
import wave

from aiohttp import ClientError, ClientSession, ClientTimeout, WSMsgType, web
import numpy as np

from training_suite.sophon_segment_pacing import STOCK_GAP_S, STYLES, SegmentPacing
from training_suite.sophon_speech import (MAX_TEXT_CHARS, POINT_TAGS, SAMPLE_RATE, SPAN_TAGS,
                                         SophonSpeech, SophonSpeechError,
                                         apply_pronunciations, speakable_sentence, validate_speech_text)
from training_suite.sophon_vad import SileroSpeechProbability, SophonVoiceBoundaries
from build_report import OBSERVATORY_ASSETS, OBSERVATORY_STATIC, training_page
from training_mirror import TrainingMirror


ROOT = Path(__file__).parent.resolve()
MIC_FRAME = 640
MAX_QUEUE = 8
MAX_INPUT = 16_000 * 2 * 25
COOKIE = "voice_lab_session"
SHARE_COOKIE = "voice_lab_preview"
SESSION = web.AppKey("sessions", dict)
LAB = web.AppKey("lab", object)
HEADER = Struct("!II")
STOCK_BOUNDARY_PCM = bytes(round(STOCK_GAP_S * SAMPLE_RATE) * 2)
OLLAMA_DURATIONS = ("total_duration", "load_duration", "prompt_eval_duration", "eval_duration")
OLLAMA_TOKEN_COUNTS = ("prompt_eval_count", "prompt_eval_cached_count", "eval_count")
SYSTEM = (
    "You are a voice assistant in a speech evaluation. Reply conversationally and concisely. "
    "The Talker reads your reply aloud. Use plain spoken text and preserve any words the user asks you to read. "
    "Mark emphasis with <strong> and </strong> around the intended words. "
    "Use <laughter> and </laughter> for words spoken while laughing. "
    f"For standalone vocal cues the Talker supports {', '.join(sorted(POINT_TAGS))}. "
    "Use cues where they fit the requested delivery."
)
SHARE_PAGES = {"/", "/index.html", "/lab.html", "/training.html"}
REPORT_ID = r"[a-z0-9][a-z0-9-]{0,79}"
ARCHIVED_PAGE = re.compile(rf"/reports/{REPORT_ID}/(?:index|lab|training)\.html")
PREVIEW_FORM = """<!doctype html><html lang="en" data-theme="dark"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>Phosphor voice lab</title>
<link rel="stylesheet" href="observatory.css"><link rel="stylesheet" href="report.css">
<header class="bar"><div class="brand"><span class="mark" aria-hidden="true"></span>Voice evaluation</div></header>
<main class="card curriculum preview-card"><h1 class="cur-title">Phosphor voice lab</h1>
<form method="post" action="/preview"><label for="preview-key">Preview access key</label>
<input id="preview-key" name="key" type="password" required>
<input type="hidden" name="next"><div class="actions"><button class="primary">Open preview</button></div></form></main>
<script>
{
  const url = new URL(location.href);
  const form = document.querySelector('form');
  const fragment = new URLSearchParams(url.hash.slice(1));
  const legacy = url.pathname === '/preview';
  const key = legacy ? url.hash.slice(1) : fragment.get('preview-key');
  if (legacy) {
    form.action = url.pathname + url.search;
  } else {
    if (key) url.hash = fragment.get('anchor') || '';
    form.elements.next.value = url.pathname + url.search + url.hash;
  }
  if (key) {
    form.elements.key.value = key;
    history.replaceState(null, '', url.pathname + url.search + (legacy ? '' : url.hash));
    form.requestSubmit();
  }
}
</script></html>"""


def shareable_page(path):
    return path in SHARE_PAGES or ARCHIVED_PAGE.fullmatch(path) is not None


def preview_destination(destination, view):
    if not destination:
        return "/training.html" if view == "training" else "/lab.html"
    if len(destination) > 4096 or not destination.startswith("/") or destination.startswith("//") \
            or re.search(r"[\x00-\x20\x7f]", destination):
        raise web.HTTPBadRequest(text="Invalid evaluation page")
    target = urlsplit(destination)
    if not shareable_page(target.path):
        raise web.HTTPBadRequest(text="Choose a page in the evaluation lab")
    return destination


def local_endpoint(url, scheme, path):
    parsed = urlsplit(url)
    if (parsed.scheme != scheme or parsed.hostname not in ("127.0.0.1", "::1", "localhost")
            or not parsed.port or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.path != path):
        raise ValueError(f"Require a fixed loopback {scheme} endpoint with path {path or '/'}")
    return url


def speech_text(value):
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= MAX_TEXT_CHARS:
        raise ValueError(f"Supply between 1 and {MAX_TEXT_CHARS} characters")
    return value.strip()


def scope(request):
    sessions = request.app[SESSION]
    token = request.cookies.get(COOKIE, "")
    owner = sessions.get(token)
    if owner is None or owner["expires"] < monotonic():
        raise web.HTTPForbidden(text="Open the live lab before starting a run")
    return owner


def voice_for(owner, voice):
    if voice is None or voice == "stock":
        return None
    if not isinstance(voice, str) or voice not in owner["voices"]:
        raise ValueError("Select a voice enrolled in this browser session")
    return voice


def pacing_for(config, value):
    if value is None:
        return None
    if not getattr(config, "segment_pacing", False):
        raise ValueError("This Talker does not offer segment pacing")
    if not isinstance(value, dict) or set(value) != {"style", "strength"}:
        raise ValueError("Segment pacing requires a style and strength")
    return SegmentPacing(**value)


async def pcm_stream(url, text, voice, pacing=None):
    cancelled = Event()
    worker = SophonSpeech(url, voice=voice, timeout_s=55, refresh_on_pcm=True, segment_pacing=pacing)
    stream = worker.frames(text, "en", cancelled=cancelled)
    advance = None
    try:
        while True:
            advance = asyncio.create_task(asyncio.to_thread(next, stream, None))
            frame = await asyncio.shield(advance)
            advance = None
            if frame is None:
                break
            yield frame
    finally:
        cancelled.set()
        if advance is not None:
            with suppress(Exception):
                await advance
        stream.close()


class Lab:
    def __init__(self, config):
        self.config = config
        self.cases = {str(item["id"]) for item in json.loads((config.report / "results.json").read_text())["examples"]}
        self.whisper = None
        self.asr_lock = Lock()
        self.enrollment_guard = asyncio.Lock()
        self.speech_lanes = asyncio.Semaphore(2)
        self.conversation_lanes = asyncio.Semaphore(4)

    def recognize(self, raw):
        from faster_whisper import WhisperModel

        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
        with self.asr_lock:
            if self.whisper is None:
                self.whisper = WhisperModel(str(self.config.asr), device="cpu", compute_type="int8",
                                            cpu_threads=3, local_files_only=True)
            segments, _ = self.whisper.transcribe(samples, language="en", beam_size=1,
                                                    condition_on_previous_text=False)
            return " ".join(segment.text.strip() for segment in segments).strip()

    async def answer(self, session, messages, *, on_timing=None):
        body = {"model": self.config.model, "messages": messages, "stream": True, "think": False,
                "options": {"num_predict": 100, "num_ctx": 4096}}
        started = monotonic()
        first_text = None
        async with session.post(self.config.ollama + "/api/chat", json=body) as response:
            response.raise_for_status()
            received_headers = monotonic()
            queue_ms = None
            if header := response.headers.get("X-Ollama-Unify-Queue-Ms"):
                with suppress(ValueError):
                    candidate = float(header)
                    if isfinite(candidate) and candidate >= 0:
                        queue_ms = round(candidate, 3)
            async for line in response.content:
                if not line.strip():
                    continue
                event = json.loads(line)
                if event.get("error"):
                    raise RuntimeError("The local model returned an error")
                received = monotonic()
                if text := event.get("message", {}).get("content"):
                    if first_text is None:
                        first_text = received
                    yield text
                if event.get("done") is True and on_timing is not None:
                    timing = {
                        "request_to_headers_ms": round((received_headers - started) * 1000, 3),
                        "request_to_done_ms": round((received - started) * 1000, 3),
                    }
                    if first_text is not None:
                        timing["request_to_first_text_ms"] = round((first_text - started) * 1000, 3)
                    if queue_ms is not None:
                        timing["broker_queue_ms"] = queue_ms
                    for field in OLLAMA_DURATIONS:
                        if type(value := event.get(field)) is int and value >= 0:
                            timing[f"ollama_{field}_ms"] = round(value / 1_000_000, 3)
                    for field in OLLAMA_TOKEN_COUNTS:
                        if type(value := event.get(field)) is int and value >= 0:
                            timing[f"ollama_{field}"] = value
                    await on_timing(timing)


class Conversation:
    def __init__(self, lab, socket, http, owner):
        self.lab, self.socket, self.http, self.owner = lab, socket, http, owner
        self.turn = self.start = self.seq = 0
        self.frames = deque(maxlen=MAX_INPUT // MIC_FRAME)
        self.pending = deque()
        self.history = deque(maxlen=12)
        self.detector = SileroSpeechProbability(lab.config.vad)
        self.boundaries = SophonVoiceBoundaries(self.detector)
        self.task = None
        self.voice = None
        self.pacing = None
        self.closed = False
        self.timed = monotonic()
        self.trace = lab.config.state / "sessions" / f"{token_hex(12)}.jsonl"
        self.trace.touch(mode=0o600)

    async def event(self, kind, **fields):
        payload = {"type": kind, "elapsed_ms": round(1000 * (monotonic() - self.timed), 1), **fields}
        with self.trace.open("a", encoding="utf-8") as file:
            file.write(json.dumps({key: value for key, value in payload.items() if key != "text"}) + "\n")
        if not self.closed:
            await self.socket.send_json(payload)

    async def cancel(self):
        if self.task is not None:
            task, self.task = self.task, None
            task.cancel()
            await self.event("response.cancel", generation=self.turn)
            await asyncio.gather(task, return_exceptions=True)

    async def queue(self, source, payload, case=None):
        if len(self.pending) >= MAX_QUEUE:
            raise ValueError("The evaluation queue is full")
        if case is not None and (not isinstance(case, str) or case not in self.lab.cases):
            raise ValueError("Unknown registered example")
        self.pending.append((source, payload, self.voice, case, self.pacing))
        await self.event("queue.updated", count=len(self.pending), source=source, case=case)
        await self.pump()

    async def pump(self):
        if self.closed or self.task is not None or self.boundaries.has_pending_speech or not self.pending:
            return
        source, payload, voice, case, pacing = self.pending.popleft()
        self.turn += 1
        self.task = asyncio.create_task(self.reply(self.turn, source, payload, voice, case, pacing))

    async def mic(self, frame):
        if len(frame) != MIC_FRAME:
            raise ValueError("Send exactly one 20 ms microphone frame")
        self.frames.append((self.seq, frame))
        for boundary in self.boundaries.feed(self.seq, frame):
            if boundary.kind == "speech_started":
                self.start = max(0, self.seq - 17)
                await self.cancel()
                await self.event("input.speech_started", frame=self.seq)
            elif boundary.kind == "commit":
                raw = b"".join(chunk for seq, chunk in self.frames if self.start <= seq <= boundary.through_seq)
                if self.frames[0][0] <= self.start and raw:
                    self.pending.appendleft(("microphone", raw, self.voice, None, self.pacing))
                else:
                    await self.event("input.rejected", reason="Microphone turn exceeded the input window")
        self.seq += 1
        await self.pump()

    async def decode_reply(self, generation, messages, prefix):
        async def record_timing(fields):
            await self.event("response.model_timing", generation=generation, **fields)

        tokens = []
        async with aclosing(self.lab.answer(self.http, messages, on_timing=record_timing)) as parts:
            async for part in parts:
                tokens.append(part)
                await self.event("response.delta", generation=generation, text=part)
                if prefix is not None and not prefix.done():
                    if sentence := speakable_sentence("".join(tokens)):
                        prefix.set_result(sentence)
        reply = "".join(tokens).strip()
        if not reply:
            raise ValueError("The model returned no speech")
        await self.event("response.text", generation=generation, text=reply)
        return reply

    async def speak_reply_segment(self, generation, text, voice, pacing, seq=0):
        start_seq = seq
        stream = pcm_stream(self.lab.config.talker, text, voice, pacing)
        async with self.lab.speech_lanes, aclosing(stream) as frames:
            async for chunk in frames:
                if not seq:
                    await self.event("response.first_pcm", generation=generation, sample_rate_hz=SAMPLE_RATE)
                elif seq == start_seq:
                    await self.socket.send_bytes(HEADER.pack(generation, seq) + STOCK_BOUNDARY_PCM)
                    seq += 1
                await self.socket.send_bytes(HEADER.pack(generation, seq) + chunk)
                seq += 1
        if seq == start_seq:
            raise ValueError("The Talker returned no audio")
        return seq

    async def reply(self, generation, source, payload, voice, case, pacing):
        task = asyncio.current_task()
        decoded = None
        try:
            await self.event("input.committed", generation=generation, source=source, case=case,
                             queued=len(self.pending), voice=voice or "stock",
                             segment_pacing=asdict(pacing) if pacing else None)
            if isinstance(payload, bytes):
                await self.event("input.pcm", generation=generation, samples=len(payload) // 2, sha256=sha256(payload).hexdigest())
                text = await asyncio.to_thread(self.lab.recognize, payload)
            else:
                text = payload
            if not text:
                await self.event("input.rejected", generation=generation, reason="No speech recognized")
                return
            await self.event("input.text", generation=generation, text=text)
            messages = [{"role": "system", "content": SYSTEM}, *self.history, {"role": "user", "content": text}]
            # A paced boundary is computed by the Talker across segments within one request.
            progressive = pacing is None and getattr(self.lab.config, "progressive_speech", False)
            prefix = asyncio.get_running_loop().create_future() if progressive else None
            decoded = asyncio.create_task(self.decode_reply(generation, messages, prefix))
            if prefix is not None:
                await asyncio.wait((prefix, decoded), return_when=asyncio.FIRST_COMPLETED)
            if decoded.done() or prefix is None:
                reply = await decoded
                seq = await self.speak_reply_segment(generation, reply, voice, pacing)
            else:
                first = prefix.result()
                await self.event("response.speech_prefix", generation=generation, characters=len(first))
                seq = await self.speak_reply_segment(generation, first, voice, pacing)
                reply = await decoded
                validate_speech_text(reply)
                if reply != first:
                    if not reply.startswith(first) or not reply[len(first):len(first) + 1].isspace():
                        raise ValueError("The final reply differs from the spoken sentence")
                    tail = reply[len(first):].lstrip()
                    seq = await self.speak_reply_segment(generation, tail, voice, pacing, seq)
            self.history.extend(({"role": "user", "content": text}, {"role": "assistant", "content": reply}))
            await self.event("response.done", generation=generation, frames=seq)
        except asyncio.CancelledError:
            raise
        except (ClientError, OSError, RuntimeError, ValueError, asyncio.TimeoutError) as error:
            await self.event("response.error", generation=generation, reason=str(error))
        finally:
            if decoded is not None:
                if not decoded.done():
                    decoded.cancel()
                await asyncio.gather(decoded, return_exceptions=True)
            if self.task is task:
                self.task = None
                await self.pump()

    async def command(self, body):
        action = body.get("type")
        if action == "voice.select":
            self.voice = voice_for(self.owner, body.get("voice"))
            await self.event("voice.selected", voice=self.voice or "stock")
        elif action == "pacing.select":
            self.pacing = pacing_for(self.lab.config, body.get("segment_pacing"))
            await self.event("pacing.selected", segment_pacing=asdict(self.pacing) if self.pacing else None)
        elif action == "queue.text":
            await self.queue("queued_text", speech_text(body.get("text")), body.get("case"))
        elif action == "queue.audio":
            value = body.get("pcm")
            if not isinstance(value, str) or len(value) > 4 * (MAX_INPUT + 2) // 3:
                raise ValueError("Queue a 16 kHz PCM clip under 25 seconds")
            raw = b64decode(value, validate=True)
            if not 2 <= len(raw) <= MAX_INPUT or len(raw) % 2:
                raise ValueError("The queued clip must contain mono PCM16")
            await self.queue("queued_audio", raw, body.get("case"))
        elif action == "response.stop":
            self.pending.clear()
            await self.cancel()
            await self.event("queue.updated", count=0)
        elif action == "mic.stopped":
            self.detector.reset()
            self.boundaries = SophonVoiceBoundaries(self.detector)
            self.frames.clear()
            self.start = self.seq = 0
            await self.event("input.reset")
            await self.pump()
        else:
            raise ValueError("Unknown live evaluation control")


async def status(request):
    lab = request.app[LAB]
    sessions = request.app[SESSION]
    now = monotonic()
    for key in [key for key, value in sessions.items() if value["expires"] < now]:
        for voice in sessions.pop(key)["voices"]:
            (lab.config.state / "profiles" / f"{voice}.safetensors").unlink(missing_ok=True)
    token = request.cookies.get(COOKIE)
    if token not in sessions:
        if len(sessions) >= 64:
            raise web.HTTPServiceUnavailable(text="The lab has reached its browser session limit")
        token = token_urlsafe(24)
        sessions[token] = {"voices": [], "expires": now + 6 * 3600}
    result = web.json_response({"model": lab.config.model, "route": "Whisper → Ollama → original Sophon Talker",
                                "voices": sessions[token]["voices"], "sample_rate_hz": 24000,
                                "microphone_rate_hz": 16000,
                                "reply_prompt_sha256": sha256(SYSTEM.encode()).hexdigest(),
                                "speech_cues": {"point": sorted(POINT_TAGS), "span": sorted(SPAN_TAGS)},
                                "progressive_speech": getattr(lab.config, "progressive_speech", False),
                                "segment_pacing_styles": STYLES if getattr(lab.config, "segment_pacing", False) else []})
    public = lab.config.share_origin and request.host == urlsplit(lab.config.share_origin).netloc
    result.set_cookie(COOKIE, token, httponly=True, secure=request.scheme == "https" or bool(public),
                      samesite="Strict", max_age=21600)
    return result


async def speak(request):
    lab, owner = request.app[LAB], scope(request)
    try:
        raw = await request.json()
        text, voice = speech_text(raw.get("text")), voice_for(owner, raw.get("voice"))
        validate_speech_text(text)
        text = apply_pronunciations(text, raw.get("pronunciations"))
        pacing = pacing_for(lab.config, raw.get("segment_pacing"))
    except (ValueError, AttributeError) as error:
        raise web.HTTPBadRequest(text=str(error)) from None
    response = web.StreamResponse(headers={"Content-Type": "application/octet-stream", "X-Sample-Rate": "24000"})
    async with lab.speech_lanes:
        generator = pcm_stream(lab.config.talker, text, voice, pacing)
        try:
            try:
                first = await anext(generator, None)
            except SophonSpeechError as error:
                raise web.HTTPBadGateway(text=str(error)) from None
            if first is None:
                raise web.HTTPBadGateway(text="The Talker returned no audio")
            await response.prepare(request)
            await response.write(first)
            async for chunk in generator:
                await response.write(chunk)
            await response.write_eof()
        finally:
            await generator.aclose()
    return response


def check_reference(raw):
    with wave.open(io.BytesIO(raw), "rb") as audio:
        rate = audio.getframerate()
        if not (16000 <= rate <= 48000 and audio.getnchannels() == 1 and audio.getsampwidth() == 2
                and 6 <= audio.getnframes() / rate <= 24):
            raise ValueError("Use 6–24 seconds of mono PCM16 WAV at 16–48 kHz")
        if len(audio.readframes(audio.getnframes())) != audio.getnframes() * 2:
            raise ValueError("Incomplete WAV reference")


async def enroll(request):
    lab, owner = request.app[LAB], scope(request)
    config = lab.config
    if len(owner["voices"]) >= 4:
        raise web.HTTPTooManyRequests(text="This session already has four voice references")
    raw = await request.read()
    try:
        check_reference(raw)
    except (ValueError, wave.Error, EOFError) as error:
        raise web.HTTPBadRequest(text=str(error)) from None
    voice_id = "v" + token_hex(12)
    reference = config.state / "profiles" / f"{voice_id}.wav"
    output = reference.with_suffix(".safetensors")
    async with lab.enrollment_guard:
        if len(owner["voices"]) >= 4:
            raise web.HTTPTooManyRequests(text="This session already has four voice references")
        reference.write_bytes(raw)
        reference.chmod(0o600)
        try:
            process = await asyncio.create_subprocess_exec(
                str(config.enroll_python), str(ROOT / "enroll.py"), "--reference", str(reference), "--upstream",
                str(config.upstream), "--model", str(config.speech_model), "--frontend", str(config.frontend),
                "--output", str(output), stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE,
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
            try:
                _, error = await asyncio.wait_for(process.communicate(), timeout=90)
                if process.returncode or not output.is_file():
                    (config.state / "enrollment.log").write_bytes(error)
                    raise web.HTTPBadRequest(text="Enrollment failed. Check the lab log and try a clean spoken reference.")
            finally:
                if process.returncode is None:
                    process.kill()
                    await process.wait()
        finally:
            reference.unlink(missing_ok=True)
            output.with_suffix(".tmp").unlink(missing_ok=True)
        owner["voices"].append(voice_id)
    return web.json_response({"voice": voice_id, "profile_sha256": sha256(output.read_bytes()).hexdigest()})


async def converse(request):
    lab, owner = request.app[LAB], scope(request)
    if lab.conversation_lanes.locked():
        raise web.HTTPServiceUnavailable(text="All live conversation lanes are in use")
    async with lab.conversation_lanes, ClientSession(timeout=ClientTimeout(total=90)) as http:
        socket = web.WebSocketResponse(max_msg_size=1_100_000, heartbeat=30)
        conversation = Conversation(lab, socket, http, owner)
        await socket.prepare(request)
        await conversation.event("session.ready", model=lab.config.model, microphone_rate_hz=16000,
                                 playback_rate_hz=24000, frame_samples=320)
        try:
            async for message in socket:
                try:
                    if message.type == WSMsgType.BINARY:
                        await conversation.mic(message.data)
                    elif message.type == WSMsgType.TEXT:
                        await conversation.command(json.loads(message.data))
                except (ValueError, AttributeError) as error:
                    await conversation.event("input.rejected", reason=str(error))
        finally:
            conversation.closed = True
            await conversation.cancel()
    return socket


def app(config):
    local_endpoint(config.talker, "ws", "/tts")
    local_endpoint(config.ollama, "http", "")
    local = {f"http://127.0.0.1:{config.port}", f"http://localhost:{config.port}"}
    if config.share_origin:
        public = urlsplit(config.share_origin)
        if (public.scheme != "https" or not public.hostname or public.path or public.username
                or public.password or public.query or public.fragment):
            raise ValueError("Use one authenticated HTTPS origin without a path")
        local.add(config.share_origin)
    hosts = {urlsplit(origin).netloc for origin in local}
    public_host = urlsplit(config.share_origin).netloc if config.share_origin else None
    preview_key = None
    if key_file := getattr(config, "share_key_file", None):
        if not public_host or key_file.stat().st_mode & 0o077:
            raise ValueError("Preview keys require an HTTPS share origin and a private key file")
        preview_key = key_file.read_bytes().strip()
        if not re.fullmatch(rb"[A-Za-z0-9_-]{32,128}", preview_key):
            raise ValueError("Generate a random URL-safe preview key with at least 32 characters")
    preview_digest = sha256(preview_key).digest().hex() if preview_key else None

    @web.middleware
    async def same_origin(request, handler):
        if request.host not in hosts:
            raise web.HTTPForbidden(text="Unexpected evaluation server host")
        if request.method == "POST" or request.headers.get("Upgrade", "").lower() == "websocket":
            expected = {config.share_origin} if request.host == public_host else local - {config.share_origin}
            if request.headers.get("Origin") not in expected:
                raise web.HTTPForbidden(text="Open the evaluation lab from the configured origin")
        preview_asset = request.method in ("GET", "HEAD") and request.path in ("/observatory.css", "/report.css")
        if preview_digest and request.host == public_host and request.path != "/preview" and not preview_asset:
            supplied = request.cookies.get(SHARE_COOKIE, "").encode("utf-8")
            if not compare_digest(supplied, preview_digest.encode("ascii")):
                if request.method == "GET" and shareable_page(request.path):
                    return web.Response(text=PREVIEW_FORM, content_type="text/html",
                                        headers={"X-Content-Type-Options": "nosniff"})
                raise web.HTTPUnauthorized(text="Open the evaluation preview link to sign in")
        response = await handler(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        return response

    config.report = config.report.resolve(strict=True)
    if not (config.report / "index.html").is_file() or not (config.report / "results.json").is_file():
        raise ValueError("Serve a generated evaluation report")
    for name in ("profiles", "sessions"):
        path = config.state / name
        path.mkdir(mode=0o700, parents=True, exist_ok=True)
        if path.stat().st_mode & 0o077 or path.resolve().is_relative_to(config.report):
            raise ValueError("Live receipts and clone profiles require a private directory outside the report")
    server = web.Application(client_max_size=2_400_000, middlewares=[same_origin])
    server[LAB], server[SESSION] = Lab(config), {}
    if preview_key:
        async def preview(request):
            if request.host != public_host:
                raise web.HTTPNotFound()
            if request.method == "GET":
                return web.Response(text=PREVIEW_FORM, content_type="text/html")
            if not 0 < (request.content_length or 0) <= 16_384:
                raise web.HTTPBadRequest(text="Supply a preview key")
            form = await request.post()
            key = form.get("key", "")
            if not isinstance(key, str) or not compare_digest(key.encode("utf-8"), preview_key):
                raise web.HTTPUnauthorized(text="Preview key declined")
            destination = form.get("next", "")
            if not isinstance(destination, str):
                raise web.HTTPBadRequest(text="Invalid evaluation page")
            destination = preview_destination(destination, request.query.get("view"))
            response = web.Response(status=303, headers={"Location": destination})
            response.set_cookie(SHARE_COOKIE, preview_digest, httponly=True, secure=True, samesite="Strict")
            return response

        async def protect_preview(request, response):
            if request.host == public_host:
                response.headers["Cache-Control"] = "private, no-store"
                response.headers["Referrer-Policy"] = "same-origin"

        async def preview_share(request):
            data = {"available": True}
            if request.method == "POST":
                view = "?view=training" if request.query.get("view") == "training" else ""
                data["url"] = f"{config.share_origin}/preview{view}#{preview_key.decode('ascii')}"
            return web.json_response(data, headers={"Cache-Control": "private, no-store"})

        server.on_response_prepare.append(protect_preview)
        server.router.add_get("/preview", preview)
        server.router.add_post("/preview", preview)
        server.router.add_get("/api/preview-share", preview_share)
        server.router.add_post("/api/preview-share", preview_share)
    server.router.add_get("/api/status", status)
    server.router.add_get("/api/training-state", TrainingMirror().state)
    server.router.add_post("/api/speech", speak)
    server.router.add_post("/api/enroll", enroll)
    server.router.add_get("/api/conversation", converse)
    async def index(request):
        return web.FileResponse(config.report / "index.html")

    async def training(request):
        return web.Response(text=training_page(), content_type="text/html", headers={"Cache-Control": "no-store"})

    async def live_asset(request):
        return web.FileResponse(ROOT / request.match_info["asset"], headers={"Cache-Control": "no-store"})

    async def observatory_asset(request):
        source = OBSERVATORY_ASSETS[request.match_info["asset"]]
        return web.FileResponse(OBSERVATORY_STATIC / source, headers={"Cache-Control": "no-store"})

    server.router.add_get("/", index)
    server.router.add_get("/training.html", training)
    live_assets = ("dashboard.js", "lab.html", "lab.js", "capture-worklet.js")
    server.router.add_get("/{asset:" + "|".join(map(re.escape, live_assets)) + "}", live_asset)
    server.router.add_get("/{asset:" + "|".join(map(re.escape, OBSERVATORY_ASSETS)) + "}", observatory_asset)
    archive = "/reports/{report:" + REPORT_ID + "}"
    server.router.add_get(archive + "/training.html", training)
    server.router.add_get(archive + "/{asset:" + "|".join(map(re.escape, ("dashboard.js", "lab.js", "capture-worklet.js"))) + "}", live_asset)
    server.router.add_get(archive + "/{asset:" + "|".join(map(re.escape, OBSERVATORY_ASSETS)) + "}", observatory_asset)
    server.router.add_static("/", config.report, follow_symlinks=False)
    return server


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("report", "state", "asr", "vad", "upstream", "speech-model", "frontend", "enroll-python"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("talker", "ollama", "model"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--port", default=20870, type=int)
    parser.add_argument("--share-origin")
    parser.add_argument("--share-key-file", type=Path)
    parser.add_argument("--segment-pacing", action="store_true", help="Expose the pacing controls of the configured Talker")
    parser.add_argument("--progressive-speech", action="store_true",
                        help="Evaluate overlapping model replies and stock Talker synthesis")
    config = parser.parse_args()
    web.run_app(app(config), host="127.0.0.1", port=config.port, access_log=None)
