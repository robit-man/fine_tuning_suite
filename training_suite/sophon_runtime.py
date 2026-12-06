"""Committed native model turns with structured tool continuation and Sophon PCM."""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import closing
from dataclasses import dataclass
from threading import Event
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall, decode_native_turn, validate_visible_turn
from training_suite.sophon_speech import SAMPLE_RATE, SophonSpeechError

if TYPE_CHECKING:
    from training_suite.models.backplane import BackplaneSignature


class IntelligenceBackplane(Protocol):
    signature: BackplaneSignature
    tokenizer: Any

    def pack(self, messages, media=None, *, tools=None, audio_index=None): ...

    def generate(self, packed, *, max_new_tokens: int, cancelled: Event): ...


@runtime_checkable
class StructuredIntelligenceBackplane(Protocol):
    def complete_turn(
        self, messages, *, media=None, tools=None, audio_index=None, max_new_tokens: int, cancelled: Event,
    ) -> NativeAssistantTurn | None: ...


class SpeechWorker(Protocol):
    def frames(self, text: str, language: str, *, cancelled: Event) -> Iterator[bytes]: ...


@dataclass(frozen=True)
class NativeToolResult:
    call: NativeToolCall
    status: str
    data: Any

    def as_message(self) -> dict:
        payload = json.dumps({"status": self.status, "data": self.data}, ensure_ascii=False, allow_nan=False)
        if len(payload) > 16_384:
            raise ValueError("tool result exceeds context budget")
        # Keep result data inside the renderer's tool role, including literal XML.
        content = payload.replace("<", r"\u003c").replace(">", r"\u003e")
        return {"role": "tool", "tool_call_id": self.call.id, "name": self.call.name, "content": content}


@dataclass(frozen=True)
class NativeSpeechFrame:
    pcm: bytes
    sample_rate_hz: int = SAMPLE_RATE


@dataclass(frozen=True)
class NativeSpeechFailure:
    message: str
    error_type: str | None = None


_ROLE_MARKUP = re.compile(r"<\||</?(?:tool_call|tool_response|function|parameter|think)\b", re.IGNORECASE)


def _has_role_markup(message: dict) -> bool:
    content = message["content"]
    if isinstance(content, str):
        return bool(_ROLE_MARKUP.search(content))
    if isinstance(content, list):
        return any(
            _ROLE_MARKUP.search(part["text"]) for part in content
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
        )
    return False


def _tool_validators(tools: list[dict]):
    if not tools:
        return {}
    from jsonschema import Draft202012Validator
    from referencing import Registry

    validators = {}
    for tool in tools:
        function = tool["function"]
        name, schema = function["name"], function["parameters"]
        if tool.get("type") != "function" or not re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", name):
            raise ValueError("invalid native function definition")
        if name in validators or schema.get("type") != "object":
            raise ValueError("native functions need distinct names and object parameter schemas")
        Draft202012Validator.check_schema(schema)
        validators[name] = Draft202012Validator(schema, registry=Registry())
    return validators


class NativeTurnRuntime:
    """Run completed turns through the same speech worker for every backplane.

    The caller provides a dispatcher with application authorization and tool
    cancellation support. Only this API's explicit committed path can dispatch.
    The backend keeps ownership of native rendering and generation state.
    """

    def __init__(self, backplane: IntelligenceBackplane | StructuredIntelligenceBackplane, speech: SpeechWorker | None = None):
        self.backplane = backplane
        self.speech = speech

    def run_committed_turn(
        self,
        messages: Sequence[dict],
        *,
        media=None,
        tools: list[dict] | None = None,
        dispatch: Callable[[NativeToolCall, Event], NativeToolResult] | None = None,
        cancelled: Event | None = None,
        language: str = "en",
        speak: bool = True,
        max_new_tokens: int = 160,
        max_tool_rounds: int = 3,
        tool_timeout_s: float = 20.0,
        await_commit: Callable[[], bool] | None = None,
    ) -> Iterator[NativeAssistantTurn | NativeToolResult | NativeSpeechFrame | NativeSpeechFailure]:
        """Optionally hold the first validated reply for the application's commit decision."""
        if not messages or messages[-1].get("role") != "user":
            raise ValueError("native turn requires a committed user message")
        if not 0 < tool_timeout_s <= 300 or not 0 <= max_tool_rounds <= 8:
            raise ValueError("invalid native tool execution budget")
        if speak and self.speech is None:
            raise ValueError("a speech worker is required when speech is enabled")
        definitions = tools or []
        validators = _tool_validators(definitions)
        if validators and dispatch is None:
            raise ValueError("tool definitions require an application dispatcher")
        if any(_has_role_markup(message) for message in messages):
            raise ValueError("control markup in incoming message content")
        cancel = cancelled if cancelled is not None else Event()
        history = list(messages)
        audio_index = len(history) - 1 if media is not None else None
        seen_calls = set()
        verified_integers = set()
        format_integers = getattr(self.speech, "format_verified_integers", None)

        def speech_text(text):
            if callable(format_integers) and verified_integers:
                return format_integers(text, language, verified_integers)
            return text

        def execute(call):
            if cancel.is_set():
                return NativeToolResult(call, "cancelled", None)
            assert dispatch is not None
            return dispatch(call, cancel)

        for round_index in range(max_tool_rounds + 1):
            if cancel.is_set():
                return
            turn = self._complete_turn(history, media, definitions, audio_index, max_new_tokens, cancel)
            if turn is None or cancel.is_set():
                return
            if turn.calls:
                if round_index == max_tool_rounds or len(turn.calls) > 8:
                    raise RuntimeError("native tool execution budget exhausted")
                for call in turn.calls:
                    if call.id in seen_calls:
                        raise ValueError("native model reused a tool call ID")
                    if call.name not in validators or _ROLE_MARKUP.search(json.dumps(call.arguments, allow_nan=False)):
                        raise ValueError("unregistered tool or control markup in tool arguments")
                    validators[call.name].validate(call.arguments)
                    seen_calls.add(call.id)
            if round_index == 0 and await_commit is not None and (not await_commit() or cancel.is_set()):
                return
            yield turn
            if cancel.is_set():
                return
            if not turn.calls:
                if speak and turn.text:
                    yield from self._speech(speech_text(turn.text), language, cancel)
                return
            history.append(turn.as_message())
            deadline = time.monotonic() + tool_timeout_s
            executor = ThreadPoolExecutor(max_workers=min(4, len(turn.calls)))
            finished = False
            try:
                pending = [(call, executor.submit(execute, call)) for call in turn.calls]
                if speak and turn.text:
                    yield from self._speech(speech_text(turn.text), language, cancel)
                # The caller can cancel playback and pending tools while either runs.
                remaining = {future for _, future in pending}
                while remaining and not cancel.is_set() and time.monotonic() < deadline:
                    _, remaining = wait(remaining, timeout=min(0.1, max(0, deadline - time.monotonic())))
                if cancel.is_set():
                    return
                if remaining:
                    raise TimeoutError("native tool round timed out")
                results = []
                for call, future in pending:
                    result = future.result()
                    if result.call != call or result.status not in {"ok", "error", "cancelled"}:
                        raise ValueError("tool result does not match its committed call")
                    results.append((result, result.as_message()))
                    if result.status == "ok" and result.call.name == "safe_math_eval" and isinstance(result.data, dict):
                        value = result.data.get("result")
                        if (type(value) in (int, float) and abs(value) <= 999_999_999
                                and int(value) == value):
                            verified_integers.add(int(value))
                finished = True
                for result, message in results:
                    if cancel.is_set():
                        return
                    history.append(message)
                    yield result
            finally:
                if not finished:
                    cancel.set()
                executor.shutdown(wait=False, cancel_futures=True)

    def _complete_turn(self, history, media, definitions, audio_index, max_new_tokens, cancel):
        if isinstance(self.backplane, StructuredIntelligenceBackplane):
            turn = self.backplane.complete_turn(
                history, media=media, tools=definitions, audio_index=audio_index,
                max_new_tokens=max_new_tokens, cancelled=cancel,
            )
            return validate_visible_turn(turn) if turn is not None and not cancel.is_set() else None

        import torch

        with torch.inference_mode():
            packed = self.backplane.pack(history, media, tools=definitions, audio_index=audio_index)
            ids = self.backplane.generate(packed, max_new_tokens=max_new_tokens, cancelled=cancel)
            raw = self.backplane.tokenizer.decode(
                ids[0], skip_special_tokens=False, clean_up_tokenization_spaces=False,
            )
        if not cancel.is_set():
            return decode_native_turn(self.backplane.signature.architecture, raw)
        return None

    def _speech(self, text: str, language: str, cancelled: Event):
        if cancelled.is_set():
            return
        try:
            with closing(self.speech.frames(text, language, cancelled=cancelled)) as frames:
                for frame in frames:
                    if cancelled.is_set():
                        return
                    yield NativeSpeechFrame(frame)
        except (SophonSpeechError, ValueError) as exc:
            if not cancelled.is_set():
                yield NativeSpeechFailure(str(exc), error_type=type(exc).__name__)
