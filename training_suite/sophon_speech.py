"""Local HTTP speech adapter for the original Sophon E2E streaming worker."""

from __future__ import annotations

import io
import json
import math
import re
import struct
import subprocess
import time
import wave
from collections.abc import Iterator
from concurrent.futures import Future
from contextlib import closing, contextmanager
from queue import Empty, SimpleQueue
from threading import Event
from typing import Any
from urllib.parse import urlsplit

from flask import Flask, Response, jsonify, request

from training_suite.models.audio import DEFAULT_AUDIO_CONTRACT
from training_suite.models.native_turn import MAX_ASSISTANT_TEXT_CHARS
from training_suite.sophon_affect import split_affect
from training_suite.sophon_acoustic_protocol import OUTPUT_SAMPLE_RATE as SAMPLE_RATE
from training_suite.sophon_segment_pacing import SegmentPacing
from training_suite.sophon_spoken_numeric import (
    spell_english_ipv4, spell_english_large_cardinals, spell_english_money_and_dates,
)

MAX_TEXT_CHARS = 512
MAX_AUDIO_BYTES = SAMPLE_RATE * 2 * 60
PCM_TYPE = "audio/pcm;rate=24000;channels=1;format=s16le"
LANGUAGES = frozenset({"en", "zh", "ja"})
POINT_TAGS = frozenset(
    {"[breath]", "[laughter]", "[cough]", "[sigh]", "[cry]", "[clear]", "[gasp]"}
)
SPAN_TAGS = frozenset({"strong", "laughter"})
_TALKER_SENTENCE_BOUNDARY = re.compile(r"[。！？!?\n]|[.](?=\s)")
_TALKER_ENGLISH_MIN_CHARS = 25
MARKUP = re.compile(r"\[[^\[\]]*\]|</?[a-z_]+>|[\[\]<>\{\}`|]")
TRANSCRIPT_ENVELOPE = re.compile(
    r"\s*<speech_transcript>([^<>]*)</speech_transcript>"
    r"(?:\s*<audio_observation>[^<>]*</audio_observation>)?\s*"
)
TEMPERATURE = re.compile(
    r"(?<![\w.])(?P<sign>[-−+])?(?P<whole>[0-9]{1,9})(?:\.(?P<fraction>[0-9]{1,6}))?"
    r"(?:[ \t]*°[ \t]*(?P<unit_symbol>[CF])|[ \t]+degrees?[ \t]+(?P<unit_word>Celsius|Fahrenheit))(?!\w)",
    re.IGNORECASE,
)
CLOCK_TIME = re.compile(
    r"(?<![\w:])(?P<hour>0?[1-9]|1[0-2]):(?P<minute>[0-5][0-9])(?::(?P<second>[0-5][0-9]))?[ \t]*"
    r"(?P<meridiem>[ap])(?P<abbr_dot>\.)?[ \t]*m(?!\w)"
    r"(?(abbr_dot)(?:\.(?=[ \t]*(?:[,;!?]|(?-i:[a-z]))))?)",
    re.IGNORECASE,
)
_SPOKEN_INTEGER = r"[+−-]?(?:[1-9][0-9]{0,2}(?:,[0-9]{3}){1,4}|[0-9]{1,15})"
MULTIPLICATION_EQUALITY = re.compile(
    rf"(?<![\w.,+−-])({_SPOKEN_INTEGER})[ \t]*[xX×][ \t]*({_SPOKEN_INTEGER})"
    rf"[ \t]*=[ \t]*({_SPOKEN_INTEGER})(?!\w|[.,][0-9])"
)
LEGACY_DEFAULTS = {
    "max_frames": 512, "temperature": 0.7, "top_k": 40, "top_p": 0.9,
    "seed": 42,
}


class SophonSpeechError(RuntimeError):
    """The configured speech worker failed or returned an invalid stream."""


class SophonSpeechDeadlineExceeded(SophonSpeechError):
    """The worker did not complete synthesis before the request deadline."""


def _spell_english_temperatures(text: str) -> str:
    """Expand explicit English temperatures without changing model-visible text."""
    if not TEMPERATURE.search(text):
        return text
    from num2words import num2words

    def expand(match: re.Match) -> str:
        sign = {"-": "minus ", "−": "minus ", "+": "plus ", None: ""}[match["sign"]]
        whole = int(match["whole"])
        number = num2words(whole, lang="en")
        fraction = match["fraction"]
        if fraction:
            number += " point " + " ".join(num2words(int(digit), lang="en") for digit in fraction)
        unit_code = (match["unit_symbol"] or match["unit_word"][0]).upper()
        unit = {"C": "Celsius", "F": "Fahrenheit"}[unit_code]
        degree = "degree" if whole == 1 and (fraction is None or int(fraction) == 0) else "degrees"
        return f"{sign}{number} {degree} {unit}"

    return TEMPERATURE.sub(expand, text)


def _spell_english_clock_times(text: str) -> str:
    """Expand explicit twelve-hour times for the frozen English Talker."""
    if not CLOCK_TIME.search(text):
        return text
    from num2words import num2words

    def expand(match: re.Match) -> str:
        hour, minute = int(match["hour"]), int(match["minute"])
        seconds = int(match["second"]) if match["second"] is not None else None
        morning = match["meridiem"].lower() == "a"
        if hour == 12 and minute == 0 and seconds is None:
            return "midnight" if morning else "noon"
        spoken = num2words(hour, lang="en")
        if minute:
            minute_word = num2words(minute, lang="en")
            spoken += f" oh {minute_word}" if minute < 10 else f" {minute_word}"
        if seconds is not None:
            if minute == 0:
                spoken += " o'clock"
            unit = "second" if seconds == 1 else "seconds"
            spoken += f" and {num2words(seconds, lang='en')} {unit}"
        if morning:
            return f"{spoken} in the morning"
        if hour == 12 or hour < 6:
            return f"{spoken} in the afternoon"
        return f"{spoken} in the evening"

    return CLOCK_TIME.sub(expand, text)


def _spell_english_multiplication(text: str) -> str:
    if not MULTIPLICATION_EQUALITY.search(text):
        return text
    from num2words import num2words

    def expand(match: re.Match) -> str:
        values = match.groups()
        integers = [int(value.replace("−", "-").replace(",", "")) for value in values]
        words = []
        for value, integer in zip(values, integers):
            number = num2words(integer, lang="en").replace(",", "").replace(" and ", " ")
            words.append(f"plus {number}" if value.startswith("+") else number)
        operands = f"{words[0]} times {words[1]}"
        # Keep the longer result in its own Talker sentence.
        expression = (f"{operands}. The result is {words[2]}" if abs(integers[2]) >= 1000
                      else f"{operands} equals {words[2]}")
        prefix = text[:match.start()].rstrip()
        if not prefix or prefix.endswith((".", "!", "?")):
            return expression[0].upper() + expression[1:]
        return expression

    return MULTIPLICATION_EQUALITY.sub(expand, text)


def validate_speech_text(text: str) -> None:
    """Accept finalized spoken text and the pinned upstream expressive markup."""
    _, text = split_affect(text)
    stack: list[str] = []
    for match in MARKUP.finditer(text):
        value = match.group()
        if value in POINT_TAGS:
            continue
        if value.startswith("</") and stack and stack[-1] == value[2:-1]:
            stack.pop()
        elif value.startswith("<") and value[1:-1] in SPAN_TAGS:
            stack.append(value[1:-1])
        else:
            raise ValueError("unsupported markup or structured content in speech text")
    if stack:
        raise ValueError("unclosed expressive tag")


def speakable_sentence(text: str) -> str | None:
    """Return one complete public sentence at a boundary the native Talker supports."""
    text = text.lstrip()
    for boundary in _TALKER_SENTENCE_BOUNDARY.finditer(text):
        sentence = text[:boundary.end()].rstrip()
        if len(sentence) < _TALKER_ENGLISH_MIN_CHARS:
            continue
        if (boundary.group() == "\n" or not text[boundary.end():boundary.end() + 1].isspace()
                or len(MARKUP.sub("", sentence).strip()) < _TALKER_ENGLISH_MIN_CHARS):
            return None
        try:
            validate_speech_text(sentence)
        except ValueError:
            return None
        return sentence
    return None


def speakable_prefix(text: str) -> str | None:
    """Return stable complete words for the original streaming Talker."""
    text = text.lstrip()
    boundary = max((match.start() for match in re.finditer(r"\s+", text)), default=0)
    prefix = text[:boundary].rstrip()
    if len(MARKUP.sub("", prefix).strip()) < 5:
        return None
    # The full utterance normalizer needs context around written numerals.
    # Keep those spans until a complete sentence or final text is known.
    if any(char.isdigit() for char in prefix):
        return speakable_sentence(text)
    try:
        validate_speech_text(prefix)
    except ValueError:
        return speakable_sentence(text)
    return prefix


def apply_pronunciations(text: str, overrides: Any, *, max_text_chars: int = MAX_TEXT_CHARS) -> str:
    """Apply explicitly selected written-to-spoken forms at whole-word boundaries."""
    if overrides is None:
        return text
    if not isinstance(overrides, list) or len(overrides) > len(text):
        raise ValueError("pronunciations must be a list of word or phrase overrides")
    markup = tuple(match.span() for match in MARKUP.finditer(text))
    edits: list[tuple[int, int, str]] = []
    for rule in overrides:
        if (not isinstance(rule, dict) or not {"text", "spoken_as"} <= rule.keys()
                or rule.keys() - {"text", "spoken_as", "occurrence"}):
            raise ValueError("each pronunciation needs text and spoken_as, with an optional occurrence")
        written, spoken = rule["text"], rule["spoken_as"]
        if any(not isinstance(value, str) or not value.strip() or value != value.strip()
               or not value.isprintable() or len(value) > max_text_chars or MARKUP.search(value)
               for value in (written, spoken)):
            raise ValueError("pronunciation text and spoken_as must be nonempty plain text")
        if not any(character.isalnum() for character in spoken):
            raise ValueError("spoken_as must contain a spoken word or number")
        pattern = r"(?<!\w)(?<!\w['’])" + re.escape(written) + r"(?!\w)(?!['’]\w)"
        matches = [match.span() for match in re.finditer(pattern, text)
                   if all(match.end() <= first or match.start() >= last for first, last in markup)]
        occurrence = rule.get("occurrence", 1 if len(matches) == 1 else None)
        if type(occurrence) is not int or not 1 <= occurrence <= len(matches):
            raise ValueError("select an occurrence of the exact word or phrase in the text")
        start, end = matches[occurrence - 1]
        edits.append((start, end, spoken))
    pieces, cursor = [], 0
    for start, end, replacement in sorted(edits):
        if start < cursor:
            raise ValueError("pronunciation overrides overlap")
        pieces.extend((text[cursor:start], replacement))
        cursor = end
    pieces.append(text[cursor:])
    answer = "".join(pieces)
    if len(answer) > max_text_chars:
        raise ValueError(f"pronounced text exceeds {max_text_chars} characters")
    return answer


def _language(value: Any) -> str:
    if isinstance(value, str) and re.fullmatch(r"[a-zA-Z]{2}(?:-[a-zA-Z0-9]{2,8})*", value):
        language = value.lower().split("-")[0]
        if language in LANGUAGES:
            return language
    raise ValueError("language must be en, zh, or ja")


def _speech_request(body: Any, *, max_text_chars: int = MAX_TEXT_CHARS) -> tuple[str, str]:
    if not isinstance(body, dict):
        raise ValueError("request body must be a JSON object")
    fields = {"text", "model", "language", "lang", "locale", "voice", "output", "stream_frames", "pronunciations", *LEGACY_DEFAULTS}
    if any(key not in fields for key in body):
        raise ValueError("unsupported speech option")
    for key, default in LEGACY_DEFAULTS.items():
        if key in body and body[key] != default:
            raise ValueError(f"Sophon does not implement the legacy {key} override")
    if body.get("stream_frames", 8) not in (2, 8):
        raise ValueError("Sophon uses its own PCM frame cadence")
    if "output" in body and body["output"] != DEFAULT_AUDIO_CONTRACT.output.to_dict():
        raise ValueError("unsupported speech output format")
    text = body.get("text")
    if not isinstance(text, str) or not text.strip() or len(text) > max_text_chars:
        raise ValueError(f"text must contain between 1 and {max_text_chars} characters")
    transcript = TRANSCRIPT_ENVELOPE.fullmatch(text)
    if transcript:
        text = transcript.group(1).strip()
        if not text:
            raise ValueError("speech transcript has no speakable text")
    languages = {_language(body[key]) for key in ("language", "lang", "locale") if key in body}
    if len(languages) > 1:
        raise ValueError("conflicting speech languages")
    language = next(iter(languages), "en")
    if body.get("voice", "chelsie") not in ("chelsie", f"brand_{language}"):
        raise ValueError("only the bundled Chelsie voice is available")
    validate_speech_text(text)
    pronunciations = body.get("pronunciations")
    if pronunciations and language != "en":
        raise ValueError("pronunciation spelling is supported for English speech")
    return apply_pronunciations(text, pronunciations, max_text_chars=max_text_chars), language


def fade_pcm16_endpoint(pcm: bytes) -> bytes:
    """Taper a held final PCM segment without changing its sample count."""
    count = len(pcm) // 2
    if count < 2:
        return bytes(len(pcm))
    fmt = f"<{count}h"
    samples = struct.unpack(fmt, pcm)
    return struct.pack(fmt, *(round(sample * 0.5 * (1 + math.cos(math.pi * i / (count - 1))))
                              for i, sample in enumerate(samples)))


# The stock Talker routes sentences into successive generation sessions. Its
# native text-limit check begins at 300 characters, and its minimum sentence
# length allows a short prior sentence to join the next one. Leave room for that
# short prefix when introducing a fallback boundary in a very long sentence.
_NATIVE_SENTENCE = re.compile(r"[。！？!?]|[.](?=\s)|\n")
_NATIVE_CLAUSE = re.compile(r"[,;:](?=\s)|[，、；：]")


def _live_text_boundaries(text: str, language: str) -> str:
    """Keep native generation sessions bounded without bounding the utterance."""
    limit = 300 - (25 if language == "en" else 10)
    pieces = []
    start = 0
    for boundary in [*(_NATIVE_SENTENCE.finditer(text)), None]:
        end = boundary.end() if boundary is not None else len(text)
        while end - start > limit:
            window = text[start:start + limit]
            clause = None
            for match in _NATIVE_CLAUSE.finditer(window):
                clause = match
            cut = clause.end() if clause is not None else max(
                (index + 1 for index, char in enumerate(window) if char.isspace()), default=limit,
            )
            # With no whitespace (for example an uninterrupted CJK sentence),
            # fall back at a character boundary. Every original character is
            # retained, including any whitespace around the new session fence.
            pieces.append(text[start:start + cut] + "\n")
            start += cut
        pieces.append(text[start:end])
        start = end
    return "".join(pieces)


class SophonSpeech:
    """Keep each utterance on a separate connection to the resident engine."""

    def __init__(self, url: str, *, timeout_s: float = 45.0, voice: str | None = None,
                 allow_expression: bool = True, refresh_on_pcm: bool = False, end_fade_ms: int = 0,
                 exclude_consumer_wait: bool = False, segment_pacing: SegmentPacing | None = None,
                 allow_affect: bool = False, max_audio_seconds: float | None = 60.0):
        endpoint = urlsplit(url)
        if (
            endpoint.scheme != "ws"
            or endpoint.hostname not in {"127.0.0.1", "::1", "localhost"}
            or endpoint.username or endpoint.password
            or endpoint.path != "/tts" or endpoint.query or endpoint.fragment
        ):
            raise ValueError("Sophon worker must be a loopback ws:// URL ending in /tts")
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout must be positive")
        if max_audio_seconds is not None and (not math.isfinite(max_audio_seconds)
                                              or not math.isfinite(max_audio_seconds * SAMPLE_RATE)
                                              or max_audio_seconds * SAMPLE_RATE < 1):
            raise ValueError("Sophon utterance duration must allow at least one PCM sample")
        if voice is not None and (not isinstance(voice, str) or not re.fullmatch(r"[a-z][a-z0-9_-]{0,31}", voice)):
            raise ValueError("invalid configured Sophon voice name")
        if type(end_fade_ms) is not int or not 0 <= end_fade_ms <= 20:
            raise ValueError("Sophon PCM end fade must be an integer from 0 to 20 ms")
        self.url = url
        self.timeout_s = timeout_s
        self.voice = voice
        self.allow_expression = allow_expression
        self.allow_affect = allow_affect
        self.refresh_on_pcm = refresh_on_pcm
        self.end_fade_bytes = end_fade_ms * SAMPLE_RATE // 1_000 * 2
        self.exclude_consumer_wait = exclude_consumer_wait
        self.segment_pacing = segment_pacing
        self.max_audio_bytes = None if max_audio_seconds is None else int(max_audio_seconds * SAMPLE_RATE) * 2

    @contextmanager
    def connect(self):
        """Open an upstream text/PCM stream, with one sender and one reader."""
        from websockets.exceptions import WebSocketException
        from websockets.sync.client import connect

        try:
            with connect(
                self.url, proxy=None, open_timeout=min(5, self.timeout_s),
                close_timeout=1, max_size=MAX_AUDIO_BYTES,
                # The local worker can keep emitting PCM under CPU pressure
                # while its control loop falls behind. PCM has its own deadline.
                ping_interval=None,
            ) as socket:
                yield socket
        except (OSError, WebSocketException) as exc:
            raise SophonSpeechError("Sophon worker disconnected or timed out") from exc

    def frames(self, text: str, language: str, *, cancelled: Event | None = None) -> Iterator[bytes]:
        """Submit a validated finalized utterance and yield original PCM frames."""
        if cancelled is not None and cancelled.is_set():
            return
        text, language = self._prepare_text(text, language)
        with closing(self._stream_frames(text, language, cancelled)) as frames:
            for frame in frames:
                assert frame is not None
                yield frame

    def continuing_frames(
        self, sentence: str, final_text: Future[str], language: str, *, cancelled: Event,
        updates: SimpleQueue[str] | None = None,
    ) -> Iterator[bytes | None]:
        """Send a committed sentence and continue the same connection with the final reply.

        A polling tick lets the caller dispatch validated tools even while the
        Talker is waiting, or while playback of the first sentence is underway.
        """
        if cancelled.is_set():
            return
        sentence, language = self._prepare_text(sentence, language)
        options = {"updates": updates} if updates is not None else {}
        yield from self._stream_frames(sentence, language, cancelled, final_text=final_text, **options)

    def format_verified_integers(self, text: str, language: str, values: set[int]) -> str:
        """Pronounce successful integer results in the final utterance."""
        if language != "en" or not values:
            return text
        from num2words import num2words

        spellings = {str(value): num2words(value, lang="en").replace(",", "").replace(" and ", " ") for value in values}
        words = _spell_english_multiplication(text).split(" ")
        for index, word in enumerate(words):
            token = word.lstrip("([\t\r\n\"“‘").rstrip(")]\t\r\n\"”’.,!?:;")
            if expanded := spellings.get(token.replace("−", "-")):
                start = word.index(token)
                words[index] = f"{word[:start]}{expanded}{word[start + len(token):]}"
        return " ".join(words)

    def _prepare_text(self, text: str, language: str) -> tuple[str, str]:
        text, language = _speech_request({"text": text, "language": language}, max_text_chars=MAX_ASSISTANT_TEXT_CHARS)
        if not self.allow_expression:
            # Validation above limits the removed markup to the original renderer's cue grammar.
            text = MARKUP.sub("", text).strip()
            if not text:
                raise ValueError("plain speech requires speakable text")
        elif split_affect(text)[0] is not None and (not self.allow_affect or language != "en"):
            raise ValueError("Learned affect controls require an enabled English Sophon worker")
        if language == "en":
            text = _spell_english_multiplication(_spell_english_clock_times(_spell_english_temperatures(text)))
            text = spell_english_large_cardinals(spell_english_money_and_dates(spell_english_ipv4(text)))
        return text, language

    def _stream_frames(
        self, text: str, language: str, cancelled: Event | None, *, final_text: Future[str] | None = None,
        updates: SimpleQueue[str] | None = None,
    ) -> Iterator[bytes | None]:
        affect, text = split_affect(text)
        deadline = time.monotonic() + self.timeout_s
        utterance_deadline = (math.inf if self.max_audio_bytes is None
                              else deadline + self.max_audio_bytes / (2 * SAMPLE_RATE))
        total = 0
        finished = False
        ended = False
        tail = b""
        sent_text = text
        with self.connect() as socket:
            start = {"type": "start", "lang": language, "voice": self.voice or f"brand_{language}"}
            pacing = self.segment_pacing
            if pacing is not None:
                start["segment_pacing"] = {"style": pacing.style, "strength": pacing.strength}
            if affect is not None:
                start["affect"] = affect.as_dict()
            socket.send(json.dumps(start))

            def send_text(value: str) -> None:
                if self.max_audio_bytes is None:
                    value = _live_text_boundaries(value, language)
                socket.send(json.dumps({"type": "text", "t": value}, ensure_ascii=False))

            def finish_input() -> None:
                nonlocal ended
                socket.send('{"type":"end"}')
                ended = True

            def submit_text() -> None:
                # Stock MultiSession treats a period followed by space as a sentence boundary.
                send_text(text + " " if final_text is not None else text)
                if final_text is None:
                    finish_input()

            try:
                acknowledgements = {}
                if pacing is not None:
                    acknowledgements["segment_pacing.ready"] = {"type": "segment_pacing.ready", **start["segment_pacing"]}
                if self.voice is not None:
                    acknowledgements["voice.ready"] = {"type": "voice.ready", "voice": self.voice, "language": language}
                if affect is not None:
                    acknowledgements["affect.ready"] = {"type": "affect.ready", **affect.as_dict()}
                control_deadline = deadline if pacing is None and affect is None else min(deadline, time.monotonic() + 5)
                ready = not acknowledgements
                if ready:
                    submit_text()
                while True:
                    if cancelled is not None and cancelled.is_set():
                        return
                    if ready and not ended and final_text is not None and final_text.done():
                        complete, _ = self._prepare_text(final_text.result(), language)
                        final_affect, complete = split_affect(complete)
                        if final_affect != affect:
                            raise SophonSpeechError("final affect differs from the committed speech")
                        if complete != sent_text:
                            if not complete.startswith(sent_text) or not complete[len(sent_text)].isspace():
                                raise SophonSpeechError("final speech differs from the committed sentence")
                            send_text(complete[len(sent_text):].lstrip())
                        finish_input()
                    elif ready and not ended and updates is not None:
                        latest = None
                        while True:
                            try:
                                latest = updates.get_nowait()
                            except Empty:
                                break
                        if latest is not None:
                            complete, _ = self._prepare_text(latest, language)
                            next_affect, complete = split_affect(complete)
                            if (next_affect == affect and complete.startswith(sent_text) and complete != sent_text
                                    and complete[len(sent_text)].isspace()):
                                send_text(complete[len(sent_text):].lstrip() + " ")
                                sent_text = complete
                    pacing_ready = "segment_pacing.ready" not in acknowledgements
                    affect_ready = "affect.ready" not in acknowledgements
                    remaining = (deadline if pacing_ready and affect_ready else control_deadline) - time.monotonic()
                    if remaining <= 0:
                        if not pacing_ready:
                            raise SophonSpeechError("Sophon did not confirm segment pacing")
                        if not affect_ready:
                            raise SophonSpeechError("Sophon did not confirm the selected affect")
                        raise SophonSpeechDeadlineExceeded("Sophon synthesis deadline exceeded")
                    try:
                        frame = socket.recv(timeout=min(remaining, 0.05) if cancelled is not None else remaining)
                    except TimeoutError as exc:
                        if cancelled is None:
                            if not pacing_ready:
                                raise SophonSpeechError("Sophon did not confirm segment pacing") from exc
                            if not affect_ready:
                                raise SophonSpeechError("Sophon did not confirm the selected affect") from exc
                            raise SophonSpeechDeadlineExceeded("Sophon synthesis deadline exceeded") from exc
                        if final_text is not None:
                            yield None
                        continue
                    if cancelled is not None and cancelled.is_set():
                        return
                    if not ready:
                        message = ("Sophon did not confirm segment pacing" if not pacing_ready
                                   else "Sophon did not confirm the selected affect" if "affect.ready" in acknowledgements
                                   else "Sophon did not confirm the configured voice")
                        try:
                            event = json.loads(frame) if isinstance(frame, str) else None
                        except ValueError as exc:
                            raise SophonSpeechError(message if not pacing_ready else "invalid Sophon voice acknowledgement") from exc
                        kind = event.get("type") if isinstance(event, dict) else None
                        if not isinstance(kind, str) or kind not in acknowledgements or event != acknowledgements[kind]:
                            detail = (event.get("detail") or event.get("message")) if isinstance(event, dict) else None
                            raise SophonSpeechError(detail or message)
                        del acknowledgements[kind]
                        ready = not acknowledgements
                        if ready:
                            submit_text()
                        continue
                    if isinstance(frame, str):
                        try:
                            event = json.loads(frame)
                        except ValueError as exc:
                            raise SophonSpeechError("invalid Sophon completion event") from exc
                        if not isinstance(event, dict) or event.get("type") != "done" or not total or not ended:
                            raise SophonSpeechError("Sophon synthesis ended without valid PCM")
                        stats = event.get("segs") or []
                        if any(isinstance(segment, dict) and segment.get("truncated") for segment in stats):
                            raise SophonSpeechError("Sophon truncated the utterance")
                        finished = True
                        if tail:
                            yield fade_pcm16_endpoint(tail)
                        return
                    total += len(frame)
                    if not frame or len(frame) % 2:
                        raise SophonSpeechError("invalid Sophon PCM stream")
                    if self.max_audio_bytes is not None and total > self.max_audio_bytes:
                        raise SophonSpeechError("Sophon PCM stream exceeded the configured utterance duration")
                    if self.refresh_on_pcm:
                        deadline = min(utterance_deadline, time.monotonic() + self.timeout_s)
                    delivered_at = time.monotonic() if self.exclude_consumer_wait else None
                    if not self.end_fade_bytes:
                        yield frame
                    else:
                        stream = tail + frame
                        if len(stream) > self.end_fade_bytes:
                            tail = stream[-self.end_fade_bytes:]
                            yield stream[:-self.end_fade_bytes]
                        else:
                            tail = stream
                    if delivered_at is not None:
                        # A full playback queue delays the next pull from this iterator; that wait is playback,
                        # not synthesis, so it does not spend either synthesis budget.
                        waited = time.monotonic() - delivered_at
                        deadline += waited
                        utterance_deadline += waited
            finally:
                if not finished:
                    try:
                        socket.send('{"type":"cancel"}')
                    except Exception:
                        # Cleanup must preserve the original stream error.
                        pass


def render_sophon_pcm16(worker: SophonSpeech, text: str, language: str, *, sample_rate: int) -> bytes:
    """Render a corpus clip with the configured Talker and resample its mono PCM."""
    pcm = b"".join(worker.frames(text, language))
    if not pcm or len(pcm) % 2:
        raise SophonSpeechError("Sophon returned an invalid corpus clip")
    if sample_rate == SAMPLE_RATE:
        return pcm
    return subprocess.check_output([
        "ffmpeg", "-nostdin", "-loglevel", "error", "-f", "s16le", "-ar", str(SAMPLE_RATE),
        "-ac", "1", "-i", "pipe:0", "-ar", str(sample_rate), "-ac", "1", "-f", "s16le", "pipe:1",
    ], input=pcm)


def _wav(pcm: bytes) -> bytes:
    result = io.BytesIO()
    with wave.open(result, "wb") as output:
        output.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        output.writeframes(pcm)
    return result.getvalue()


def create_app(worker: SophonSpeech) -> Flask:
    """Serve the existing Omni WAV and PCM contracts."""
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 8192

    @app.post("/synthesize")
    @app.post("/synthesize/stream")
    @app.post("/synthesize/stream/batch")
    def synthesize():
        try:
            body = request.get_json(silent=True)
            if request.path.endswith("/batch"):
                if not isinstance(body, dict) or "text" in body:
                    raise ValueError("batch body must supply blocks without text")
                options = dict(body)
                blocks = options.pop("blocks", None)
                if not isinstance(blocks, list) or not 1 <= len(blocks) <= 16:
                    raise ValueError("batch must contain between 1 and 16 text blocks")
                if options.get("pronunciations") is not None:
                    raise ValueError("pronunciation overrides require a single text block")
                specs = [_speech_request({**options, "text": block}) for block in blocks]
            else:
                specs = [_speech_request(body)]
        except ValueError as exc:
            return jsonify(error=str(exc)), 422

        def render() -> Iterator[bytes]:
            total = 0
            for text, language in specs:
                with closing(worker.frames(text, language)) as block_frames:
                    for frame in block_frames:
                        total += len(frame)
                        if total > MAX_AUDIO_BYTES:
                            raise SophonSpeechError("oversized Sophon response")
                        yield frame

        frames = render()
        try:
            first = next(frames)
            if request.path == "/synthesize":
                return Response(_wav(first + b"".join(frames)), content_type="audio/wav")
        except (SophonSpeechError, StopIteration) as exc:
            frames.close()
            return jsonify(error=str(exc) or "Sophon returned no PCM"), 502

        def stream() -> Iterator[bytes]:
            try:
                yield first
                yield from frames
            finally:
                frames.close()

        response = Response(stream(), content_type=PCM_TYPE)
        response.call_on_close(frames.close)
        response.headers.update({
            "Cache-Control": "no-store",
            "X-Audio-Codec": "pcm_s16le",
            "X-Audio-Sample-Rate": str(SAMPLE_RATE),
            "X-Audio-Channels": "1",
            "X-Audio-Stream-Version": "1",
            "X-Accel-Buffering": "no",
        })
        return response

    @app.get("/healthz")
    def health():
        try:
            with worker.connect():
                return jsonify(ok=True, speech_backend="sophon-e2e", voices=["chelsie"])
        except SophonSpeechError:
            return jsonify(ok=False, speech_backend="sophon-e2e"), 503

    return app
