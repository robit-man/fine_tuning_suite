"""Committed native model turns with structured tool continuation and Sophon PCM."""

from __future__ import annotations

import contextvars
from hashlib import sha256
import itertools
import json
import logging
import re
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, CancelledError, Future, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing, nullcontext
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from queue import Empty, Full, Queue, SimpleQueue
from threading import Event, Thread
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from training_suite.models.native_turn import (
    NativeAssistantFormatError, NativeAssistantTurn, NativeToolCall, decode_native_turn, validate_visible_turn,
)
from training_suite.sophon_speech import SAMPLE_RATE, SophonSpeechError
from training_suite.sophon_public_delivery import (
    CONVERSATION_OBSERVATION_TOOLS, PUBLIC_ADDRESS_DECISIONS, PUBLIC_DELIVERY_DECISIONS, confirmed_repetition,
    copied_live_speech, live_delivery_heard,
    public_address_prompt, public_delivery_prompt, recent_public_dialogue, repetition_prompt,
)
from training_suite.sophon_speculative_response import NATIVE_TASK_SPEECH_GUIDANCE as _TASK_SPEECH_GUIDANCE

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


_FORMAT_REPAIR = (
    "The previous response to this turn did not match the native response format. Continue the caller's request. "
    "For a direct answer, provide regular spoken text. If a tool is needed, use its declared schema and valid native "
    "tool-call syntax."
)
_TOOL_LIMIT_REPLY = (
    "The tool budget for this turn is exhausted. No more tool calls can run. Use the results already received "
    "to answer the caller, and state which requested work is still unverified or unfinished."
)
_UPDATE_NAME = "conversation_update"
_UPDATE_TOOL = {"type": "function", "function": {
    "name": _UPDATE_NAME,
    "description": "Speak an optional brief acknowledgment or meaningful progress update to the caller while continuing the current task. "
                   "Use alongside other calls or before deciding the next action. The caller need not answer. Final answers are ordinary speech.",
    "parameters": {"type": "object", "properties": {"text": {"type": "string", "minLength": 1}},
                   "required": ["text"], "additionalProperties": False},
}}
_PROGRESS_SILENT_ROUNDS = 5
_PROGRESS_SILENT_SECONDS = 60
_PROGRESS_REMINDER_LIMIT = 3
_PROGRESS_REMINDER = (
    "If recent receipts establish a useful finding, a change in direction, or a blocker, "
    "share one short sentence with the caller alongside your next action. Continue from actual results."
)


def _public_task_text(turn):
    return "\n".join([turn.text, *(call.arguments["text"] for call in turn.calls
                                   if call.name == _UPDATE_NAME and isinstance(call.arguments.get("text"), str))]).strip()


class NativeToolBudgetExhausted(RuntimeError):
    """The turn requested tool execution beyond its configured budget."""


def with_tool_round_context(history, notice):
    """Attach changing task guidance to the current prompt without rewriting stored receipts."""
    if history[-1].get("role") != "tool":
        raise ValueError("task context needs a current tool result")
    result = history[-1]
    payload = json.loads(result["content"])
    existing = payload.get("runtime_guidance")
    payload["runtime_guidance"] = f"{existing}\n{notice}" if existing else notice
    content = json.dumps(payload, ensure_ascii=False).replace("<", r"\u003c").replace(">", r"\u003e")
    return [*history[:-1], {**result, "content": content}]


def _with_system_notice(history, audio_index, notice):
    if history and history[0]["role"] == "system":
        content = history[0]["content"]
        content = ([*content, {"type": "text", "text": notice}] if isinstance(content, list)
                   else f"{content}\n\n{notice}")
        system = {**history[0], "content": content}
        return [system, *history[1:]], audio_index
    if audio_index is not None:
        audio_index += 1
    return [{"role": "system", "content": notice}, *history], audio_index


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


@dataclass(frozen=True)
class NativeSpeechSegmentDone:
    """The public speech accompanying a tool round has finished rendering."""


class AcousticPreview:
    """A single private first sentence, scoped to one uninterrupted input."""

    def __init__(self, trace):
        self.trace = trace
        self.cancelled = Event()
        self.held = None

    def close(self):
        self.cancelled.set()


ACOUSTIC_PREVIEW = contextvars.ContextVar("acoustic_preview", default=(None, False))


class _HeldSpeech:
    """Prepare bounded private PCM while the native draft is being reviewed."""

    _END = object()

    def __init__(self, text, render, parent_cancelled, notify, *, final_text=None):
        self.text = text
        self.final_text = final_text
        self.cancelled = Event()
        self.parent_cancelled = parent_cancelled
        self.queue = Queue(maxsize=8)
        self.thread = Thread(target=contextvars.copy_context().run,
                             args=(self._render, render, notify), daemon=True)
        self.thread.start()

    def _put(self, value):
        while not self.cancelled.is_set() and not self.parent_cancelled.is_set():
            try:
                self.queue.put(value, timeout=.05)
                return True
            except Full:
                pass
        return False

    def _render(self, render, notify):
        first = True
        try:
            with closing(render(self.cancelled)) as source:
                for frame in source:
                    if frame is None:
                        continue
                    if first and isinstance(frame, NativeSpeechFrame) and frame.pcm:
                        notify(pcm_sha256=sha256(frame.pcm).hexdigest(), monotonic_ns=time.monotonic_ns())
                        first = False
                    if not self._put(frame):
                        break
        except Exception as error:
            self._put(NativeSpeechFailure(str(error), type(error).__name__))
        finally:
            self._put(self._END)

    def frames(self, *, poll=False):
        while not self.cancelled.is_set() and not self.parent_cancelled.is_set():
            try:
                value = self.queue.get(timeout=.05)
            except Empty:
                if poll:
                    yield None
                continue
            if value is self._END:
                return
            yield value

    def approve(self, text):
        if self.final_text is None:
            return self.text == text
        if self.final_text.done():
            return self.final_text.result() == text
        if text != self.text and (not text.startswith(self.text) or not text[len(self.text):len(self.text) + 1].isspace()):
            return False
        self.final_text.set_result(text)
        return True

    def close(self):
        self.cancelled.set()
        self.thread.join(timeout=1)


@dataclass(frozen=True)
class ToolResultBinding:
    tool: str
    argument: str
    source_tool: str
    result_path: tuple[str, ...]


def parse_tool_result_bindings(rows, tool_names) -> tuple[ToolResultBinding, ...]:
    """Read application-owned dependencies separately from the model-visible tool schemas."""
    if not isinstance(rows, (tuple, list)):
        raise ValueError("tool result bindings must be a list")
    bindings = {}
    for row in rows:
        if (not isinstance(row, dict) or row.keys() != {"tool", "argument", "source_tool", "result_path"}
                or not all(isinstance(row[name], str) and row[name] for name in ("tool", "argument", "source_tool"))
                or row["tool"] not in tool_names or row["source_tool"] not in tool_names
                or not isinstance(row["result_path"], list) or not row["result_path"]
                or not all(isinstance(key, str) and key for key in row["result_path"])):
            raise ValueError("tool result binding requires registered tools, an argument and a result path")
        key = row["tool"], row["argument"]
        if key in bindings:
            raise ValueError("duplicate tool result binding for one argument")
        bindings[key] = ToolResultBinding(*key, row["source_tool"], tuple(row["result_path"]))
    return tuple(bindings.values())


_MISSING = object()
_RESULT_VALUE_TYPES = (str, int, float, bool, type(None))


def _bound_result_value(data, path):
    for key in path:
        data = data.get(key, _MISSING) if isinstance(data, dict) else _MISSING
    return data


def _check_tool_result_bindings(call, bindings, result_values):
    for binding in bindings:
        if binding.tool != call.name or binding.argument not in call.arguments:
            continue
        value = call.arguments[binding.argument]
        allowed = result_values[binding.source_tool, binding.result_path]
        if type(value) not in _RESULT_VALUE_TYPES or (type(value), value) not in allowed:
            return {
                "code": "tool_argument_requires_result", "dispatched": False,
                "argument": binding.argument, "source_tool": binding.source_tool,
                "result_path": list(binding.result_path),
                "message": "Use the value from a successful earlier result of the specified tool in this turn. "
                           "If the source was called in parallel, wait for its result and retry with the returned value.",
            }
    return None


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


def _string_arguments(call, validators):
    """Restore JSON text the tool-call parser decoded into an object or array where the schema wants a string.

    The parser reads every parameter value that parses as JSON as JSON, so file content like {"text": "hi"} for a
    string parameter arrives as a dict. Writing it back with json.dumps returns the text the model wrote.
    """
    validator = validators.get(call.name)
    if validator is None or not isinstance(call.arguments, dict):
        return call
    properties = validator.schema.get("properties") or {}
    fixed = {key: json.dumps(value, ensure_ascii=False)
             if isinstance(value, (dict, list)) and (properties.get(key) or {}).get("type") == "string" else value
             for key, value in call.arguments.items()}
    return call if fixed == call.arguments else replace(call, arguments=fixed)


@lru_cache(maxsize=256)
def _check_tool_schema(encoded: str) -> None:
    from jsonschema import Draft202012Validator

    Draft202012Validator.check_schema(json.loads(encoded))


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
        # Validate each distinct schema once across speculative drafts. Each
        # turn still gets its own validators and checks its actual arguments.
        _check_tool_schema(json.dumps(schema, allow_nan=False))
        validators[name] = Draft202012Validator(schema, registry=Registry())
    return validators


class NativeTurnRuntime:
    """Run completed turns through the same speech worker for every backplane.

    The caller provides a dispatcher with application authorization and tool
    cancellation support. Only this API's explicit committed path can dispatch.
    The backend keeps ownership of native rendering and generation state.
    """

    def __init__(
        self, backplane: IntelligenceBackplane | StructuredIntelligenceBackplane, speech: SpeechWorker | None = None,
        *, progressive_speech: bool = False, system_prefix_cache=None, speak_tool_prefaces: bool = True, addressee=None,
    ):
        if progressive_speech and (not getattr(backplane, "supports_speech_prefix", False)
                                   or not callable(getattr(speech, "continuing_frames", None))):
            raise ValueError("progressive speech requires a native prefix parser and a continuing speech worker")
        self.backplane = backplane
        self.speech = speech
        self.addressee = addressee
        self.progressive_speech = progressive_speech
        self.system_prefix_cache = system_prefix_cache
        self.speak_tool_prefaces = speak_tool_prefaces
        self._recent_room_speech = deque(maxlen=3)
        self._last_addressed_input = None

    def warm_acoustic_prefix(self, messages, tools, *, timing=None):
        warm = getattr(self.backplane, "warm_speculative_prefix", None)
        if callable(warm):
            definitions = [*tools, _UPDATE_TOOL] if tools and self.speak_tool_prefaces else tools
            warm(messages, definitions, timing=timing)

    def _review_live_delivery(self, history, media, audio_index, text, calls, phase, cancel,
                              activity_observer, already_spoken=(), *, task_handoff=None, observation_tools=()):
        started = time.monotonic()
        activity_id = f"public-delivery-{time.monotonic_ns()}"
        decision = "revise"
        if activity_observer is not None:
            activity_observer(event="public_delivery_review_started", activity_id=activity_id, phase="start", stage=phase)
        try:
            heard = live_delivery_heard(media)
            prompt = public_delivery_prompt(history, audio_index, heard, text, calls, phase, already_spoken,
                                            task_handoff=task_handoff, observation_tools=observation_tools)
            result = self.backplane.review_live_delivery(prompt, media=media, heard=heard, cancelled=cancel)
            if not cancel.is_set() and isinstance(result, str):
                answer = result.strip().casefold()
                decisions = {
                    "admitted_reply": ("act", "speak", "revise"),
                    "conversation_reply": ("act", "speak", "revise"),
                    "admitted_task_control": ("act", "speak", "revise"),
                    "task_handoff": ("speak", "revise"),
                }.get(phase, PUBLIC_DELIVERY_DECISIONS)
                if answer in decisions:
                    decision = answer
        except (RuntimeError, ValueError, OSError, TypeError, KeyError) as error:
            logging.getLogger(__name__).warning("Native public delivery review failed: %s", type(error).__name__)
        finally:
            if activity_observer is not None:
                activity_observer(event="public_delivery_review_finished", activity_id=activity_id, phase="end",
                                  stage=phase, decision=decision, elapsed_s=time.monotonic() - started)
        return decision

    def _review_live_address(self, history, media, audio_index, cancel, activity_observer, *, report_heard=None):
        started = time.monotonic()
        activity_id = f"public-address-{time.monotonic_ns()}"
        decision = "unavailable"
        if activity_observer is not None:
            activity_observer(event="public_delivery_address_started", activity_id=activity_id,
                              phase="start", stage="addressee")
        heard = live_delivery_heard(media)
        reference = getattr(media, "transcript_future", None) or getattr(media, "reference_recognition", None)
        if not heard and reference is not None and not cancel.is_set():
            try:
                wait_for_words = 3 if callable(getattr(self.backplane, "begin_live_recognition", None)) else 0.8
                heard = reference.result(timeout=8 if self.addressee is not None else wait_for_words) or ""
            except (CancelledError, TimeoutError, OSError, ValueError, RuntimeError):
                pass
        if report_heard is not None:
            report_heard(heard)
        if not cancel.is_set():
            try:
                result = None
                requires_repetition = False
                quote_requested = None
                room_speech = [text for when, text in self._recent_room_speech if started - when < 120]
                last_addressed = self._last_addressed_input
                if last_addressed is not None:
                    when, text = last_addressed
                    last_addressed = text if started - when < 120 else None
                if heard and self.addressee is not None:
                    context = [row["text"] for row in recent_public_dialogue(history[:audio_index])]
                    score = self.addressee.score(heard, context)
                    quotation = getattr(self.addressee, "quotation", None)
                    if quotation is not None:
                        quote_score = quotation.score(heard, context)
                        quote_requested = quote_score >= quotation.threshold
                        if activity_observer is not None:
                            activity_observer(event="public_delivery_quotation_score", stage="addressee",
                                              probability_quotation=quote_score, selected=quote_requested)
                    if activity_observer is not None:
                        activity_observer(event="public_delivery_addressee_score", stage="addressee",
                                          probability_addressed=score)
                    if score < self.addressee.threshold:
                        requires_repetition = True
                    elif score >= 0.5:
                        if not room_speech and not quote_requested:
                            result = "addressed"
                    elif callable(getattr(self.backplane, "classify_address_evidence", None)):
                        from sophon_harness.conversation_recovery import intent_messages

                        messages, _ = intent_messages(history, audio_index, heard, recent_room_speech=room_speech)
                        evidence = self.backplane.classify_address_evidence(messages, media=media, cancelled=cancel)
                        if evidence == "elsewhere":
                            result = "elsewhere"
                if result is None and not cancel.is_set() and (heard or self.addressee is None):
                    prompt = public_address_prompt(history, audio_index, heard, room_speech,
                                                   last_addressed=last_addressed)
                    result = self.backplane.review_live_address(prompt, media=media, heard=heard, cancelled=cancel)
                if not cancel.is_set() and isinstance(result, str):
                    answer = result.strip().casefold()
                    if answer in (*PUBLIC_ADDRESS_DECISIONS, "elsewhere", "conversation"):
                        # An extractor can find a span in almost any utterance.
                        # Only the independent address decision can request repetition.
                        if quote_requested and answer in {"addressed", "repeat"}:
                            decision = "repeat"
                        elif ((requires_repetition and answer in {"addressed", "conversation"})
                              or (answer == "repeat" and quote_requested is False)):
                            decision = "quiet"
                        else:
                            decision = answer
                        if activity_observer is not None:
                            activity_observer(event="public_delivery_native_address", stage="addressee",
                                              native_decision=answer, repetition_required=requires_repetition)
            except (RuntimeError, ValueError, OSError, TypeError, KeyError) as error:
                logging.getLogger(__name__).warning("Native public addressee review failed: %s", type(error).__name__)
        if activity_observer is not None:
            activity_observer(event="public_delivery_address_finished", activity_id=activity_id, phase="end",
                              stage="addressee", decision=decision, elapsed_s=time.monotonic() - started)
        return decision

    def run_committed_turn(
        self,
        messages: Sequence[dict],
        *,
        media=None,
        tools: list[dict] | None = None,
        select_tools: Callable[[list[dict], Sequence[dict], int | None], list[dict]] | None = None,
        prepare_messages: Callable[[Sequence[dict], list[dict], int | None], Sequence[dict]] | None = None,
        dispatch: Callable[[NativeToolCall, Event], NativeToolResult] | None = None,
        tool_result_bindings: Sequence[dict] = (),
        cancelled: Event | None = None,
        language: str = "en",
        speak: bool = True,
        max_new_tokens: int = 160,
        max_tool_rounds: int | None = 3,
        tool_timeout_s: float = 20.0,
        await_commit: Callable[[], bool] | None = None,
        conversation_disposition: bool = False,
        activity_observer: Callable[..., None] | None = None,
    ) -> Iterator[NativeAssistantTurn | NativeToolResult | NativeSpeechFrame | NativeSpeechFailure | NativeSpeechSegmentDone]:
        """Optionally hold the first validated reply for the application's commit decision."""
        if not messages or messages[-1].get("role") != "user":
            raise ValueError("native turn requires a committed user message")
        if not 0 < tool_timeout_s <= 300 or (max_tool_rounds is not None and not 0 <= max_tool_rounds <= 8):
            raise ValueError("invalid native tool execution budget")
        if speak and self.speech is None:
            raise ValueError("a speech worker is required when speech is enabled")
        definitions = tools or []
        task_speech = speak and conversation_disposition and bool(definitions) and self.speak_tool_prefaces
        if task_speech:
            definitions = [*definitions, _UPDATE_TOOL]
        validators = _tool_validators(definitions)
        bindings = parse_tool_result_bindings(tool_result_bindings, validators)
        if any(binding.argument not in validators[binding.tool].schema.get("properties", {}) for binding in bindings):
            raise ValueError("tool result bindings require a declared top-level argument")
        if validators and dispatch is None:
            raise ValueError("tool definitions require an application dispatcher")
        if any(_has_role_markup(message) for message in messages):
            raise ValueError("control markup in incoming message content")
        cancel = cancelled if cancelled is not None else Event()
        history = list(messages)
        audio_index = len(history) - 1 if media is not None else None
        review_delivery = (conversation_disposition and media is not None
                           and getattr(self.backplane, "live_public_delivery_review", False))
        seen_calls = set()
        result_values = {(binding.source_tool, binding.result_path): set() for binding in bindings}
        verified_integers = set()
        format_integers = getattr(self.speech, "format_verified_integers", None)
        trace_decode = (getattr(await_commit, "trace_decode", None)
                        if getattr(self.backplane, "supports_decode_timing", False) else None)
        if activity_observer is None and review_delivery and trace_decode is not None:
            def activity_observer(**fields):
                trace_decode(0, {"activity_event": fields.pop("event"), "monotonic_ns": time.monotonic_ns(), **fields})
        preview, preparing = ACOUSTIC_PREVIEW.get()

        def speech_text(text):
            if callable(format_integers) and verified_integers:
                return format_integers(text, language, verified_integers)
            return text

        def execute(call, rejected, trace_round):
            started = time.monotonic()
            result = None
            def trace_tool(phase, **extra):
                if trace_round is not None:
                    trace_round({"activity_event": "backend_tool_dispatch_" + ("started" if phase == "start" else "finished"),
                                 "activity_id": call.id, "stage": "executor", "name": call.name,
                                 "phase": phase, "monotonic_ns": time.monotonic_ns(), **extra})
            trace_tool("start")
            try:
                if cancel.is_set():
                    result = NativeToolResult(call, "cancelled", None)
                elif rejected is not None:
                    result = NativeToolResult(call, "error", rejected)
                elif task_speech and call.name == _UPDATE_NAME:
                    result = NativeToolResult(call, "ok", {"speech_queued": True})
                else:
                    assert dispatch is not None
                    result = dispatch(call, cancel)
                return result, time.monotonic()
            finally:
                trace_tool("end", status=result.status if result is not None else "error",
                           elapsed_s=time.monotonic()-started)


        defer_tool_speech = speak and not self.speak_tool_prefaces
        progress_since = time.monotonic()
        spoken_this_turn = []
        silent_rounds = progress_reminders = 0
        failed_calls = {}
        recovering_delivery = False
        background_handoff = None
        observation_tools = None

        def public_speech_rendered(acknowledgment=None, *, record_history=True):
            nonlocal progress_since, silent_rounds, progress_reminders
            progress_since = time.monotonic()
            silent_rounds = progress_reminders = 0
            if acknowledgment:
                spoken_this_turn.append(acknowledgment)
                if record_history:
                    history.append(NativeAssistantTurn(acknowledgment, (), disposition="progress").as_message())

        rounds = itertools.count() if max_tool_rounds is None else range(max_tool_rounds + 1)
        for round_index in rounds:
            if cancel.is_set():
                return
            visible = definitions if select_tools is None else select_tools(definitions, history, audio_index)
            if observation_tools is not None:
                visible = observation_tools
            elif background_handoff:
                visible = []
            elif task_speech and not any(tool["function"]["name"] == _UPDATE_NAME for tool in visible):
                visible = [*visible, _UPDATE_TOOL]
            visible_names = {entry["function"]["name"] for entry in visible}
            if not visible_names <= validators.keys():
                raise ValueError("tool selection expanded beyond the configured catalog")
            prompt = history if prepare_messages is None else prepare_messages(history, visible, audio_index)
            prompt_audio_index = audio_index
            if recovering_delivery:
                prompt, prompt_audio_index = _with_system_notice(
                    prompt, prompt_audio_index,
                    "The last proposed closeout was held. Continue this addressed task from the actual results. "
                    "Choose a materially different remaining action, or report the verified result and any unresolved "
                    "part directly. A failed attempt or a promise does not establish completion.",
                )
            if background_handoff:
                prompt, prompt_audio_index = _with_system_notice(
                    prompt, prompt_audio_index,
                    "The durable worker accepted the task control in the current tool receipt. "
                    "Briefly report the accepted work or guidance and return the conversational floor. "
                    "The worker owns the remaining work. State what was accepted or queued. Claim a finished "
                    "result only when a separate receipt verifies it.",
                )
            elif task_speech:
                guidance = _TASK_SPEECH_GUIDANCE
                if silent_rounds and progress_reminders < _PROGRESS_REMINDER_LIMIT and (
                    silent_rounds >= _PROGRESS_SILENT_ROUNDS
                    or time.monotonic() - progress_since >= _PROGRESS_SILENT_SECONDS
                ):
                    progress_reminders += 1
                    silent_rounds = 0
                    progress_since = time.monotonic()
                    if activity_observer is not None:
                        activity_observer(event="task_progress_reminder", stage="task_continuation",
                                          count=progress_reminders)
                    if getattr(self.backplane, "stable_native_prefix", False) and prompt[-1]["role"] == "tool":
                        prompt = with_tool_round_context(prompt, _PROGRESS_REMINDER)
                    else:
                        guidance += "\n" + _PROGRESS_REMINDER
                prompt, prompt_audio_index = _with_system_notice(prompt, prompt_audio_index, guidance)
            if definitions and round_index == max_tool_rounds:
                prompt, prompt_audio_index = _with_system_notice(prompt, prompt_audio_index, _TOOL_LIMIT_REPLY)
            release = await_commit if round_index == 0 else None
            trace_round = partial(trace_decode, round_index) if trace_decode is not None else None
            with ExitStack() as resources:
                continuing = None
                held_speech = None
                address = None
                reviewed_heard = ""
                revised_address = None
                review_address = (review_delivery and round_index == 0 and not preparing
                                  and callable(getattr(self.backplane, "review_live_address", None)))

                def record_reviewed_heard(heard):
                    nonlocal reviewed_heard
                    reviewed_heard = heard

                def start_address_review():
                    nonlocal address
                    if review_address and address is None and not cancel.is_set():
                        executor = resources.enter_context(ThreadPoolExecutor(max_workers=1))
                        address = executor.submit(contextvars.copy_context().run, self._review_live_address,
                                                  history, media, audio_index, cancel, activity_observer,
                                                  report_heard=record_reviewed_heard)

                def address_verdict():
                    nonlocal revised_address
                    start_address_review()
                    if address is None:
                        return None
                    verdict = address.result()
                    if (revised_address is None and verdict != "repeat" and not cancel.is_set()
                            and (heard := live_delivery_heard(media)) and heard != reviewed_heard):
                        revised_address = self._review_live_address(history, media, audio_index, cancel, activity_observer)
                        if revised_address == "unavailable":
                            revised_address = verdict if verdict != "addressed" else "conversation"
                    return revised_address or verdict

                def addressed():
                    return address_verdict() in {None, "addressed", "repeat"}

                def prepare_private_speech(text, *, prefix=False):
                    nonlocal held_speech
                    if not speak or cancel.is_set():
                        return
                    text = speech_text(text)
                    if held_speech is not None:
                        if prefix or held_speech.approve(text):
                            return
                        discard_private_speech()
                    continuing_frames = getattr(self.speech, "continuing_frames", None)
                    if prefix and not callable(continuing_frames):
                        return
                    final_text = Future() if prefix else None
                    def notify(**receipt):
                        if activity_observer is not None:
                            activity_observer(event="speculative_speech_pcm", **receipt)
                    def render(stop):
                        if final_text is not None:
                            return self._speech_events(continuing_frames(text, final_text, language, cancelled=stop), stop)
                        return self._speech(text, language, stop)
                    held_speech = _HeldSpeech(text, render, cancel, notify, final_text=final_text)
                    resources.callback(held_speech.close)

                def discard_private_speech():
                    nonlocal held_speech
                    if held_speech is not None:
                        held_speech.close()
                        held_speech = None

                def complete_conversation():
                    return self._complete_conversation_turn(
                        prompt, media, visible, prompt_audio_index, max_new_tokens, cancel, trace_round,
                        activity_observer, continued_task=round_index > 0, failed_calls=failed_calls,
                        acknowledge=task_speech and round_index == 0, release=release, language=language,
                        public_speech_rendered=public_speech_rendered,
                        prepare_private_speech=prepare_private_speech, discard_private_speech=discard_private_speech,
                        review_delivery=review_delivery,
                    )

                prompt_snapshot = tuple(prompt)
                prior_dialogue = tuple(row["text"] for row in recent_public_dialogue(history[:audio_index]))

                def regenerate_latest_speech(recognized=None, *, speculative=False, conversation_only=False):
                    """Recover an addressed reply from one recognized utterance."""
                    heard = recognized or live_delivery_heard(media)
                    if (not callable(getattr(self.backplane, "complete_turn", None))
                            or not heard or getattr(media, "image", None) is not None
                            or not isinstance(prompt_snapshot[prompt_audio_index]["content"], str)):
                        return None
                    from sophon_harness.conversation_recovery import resolve_disposition

                    fast_text = None
                    if conversation_only:
                        fast_text = getattr(self.backplane, "complete_live_conversation", None)
                    if fast_text is None and not speculative and (conversation_only or address_verdict() == "addressed"):
                        fast_text = getattr(self.backplane, "complete_admitted_live_text", None)
                    if fast_text is None:
                        fast_text = getattr(self.backplane, "complete_live_text", None)
                    if callable(fast_text):
                        return fast_text(prompt_snapshot, heard, visible, prompt_audio_index, max_new_tokens, cancel)
                    revised = list(prompt_snapshot)
                    revised[prompt_audio_index] = {**revised[prompt_audio_index], "content": heard}
                    revised, index = _with_system_notice(revised, None, (
                        "Reply directly to the latest user message. Give the relevant natural reply or take the "
                        "requested action. Use one short sentence when it completes the request. "
                        "Keep private commentary out of speech and ground current-state claims in actual results."
                    ))
                    fast_reply = getattr(self.backplane, "fast_live_reply", None)
                    with fast_reply() if callable(fast_reply) else nullcontext():
                        result = self._complete_turn(revised, None, visible, index, max_new_tokens, cancel,
                                                     trace_decode=None if speculative else trace_round)
                    if result is not None:
                        result = resolve_disposition(result)
                        if result.disposition == "intentional_repeat":
                            result = replace(result, disposition=None)
                    return result

                def recognized_alternative():
                    deadline = time.monotonic() + 2.5
                    while not cancel.is_set() and time.monotonic() < deadline:
                        if heard := live_delivery_heard(media):
                            if self.addressee.score(heard, prior_dialogue) >= self.addressee.threshold:
                                return regenerate_latest_speech(heard, speculative=True)
                            return None
                        cancel.wait(.03)
                    return None

                stream_acoustic = getattr(self.backplane, "complete_direct_acoustic_turn", None)
                prefer_recognized = getattr(self.backplane, "prefer_recognized_live_turn", None)
                prefetch = getattr(self.backplane, "begin_live_recognition", None)
                recognized_route = False
                if (round_index == 0 and conversation_disposition and media is not None and speak
                        and callable(prefer_recognized) and callable(prefetch) and prefer_recognized(media)):
                    if preparing:
                        return
                    if review_address and not cancel.is_set():
                        prefetch(media, cancel)
                        admission = address_verdict()
                        if live_delivery_heard(media) and not cancel.is_set():
                            recognized_route = True
                            if activity_observer is not None:
                                activity_observer(event="public_delivery_recognized_turn", stage="admission", decision=admission)

                if recognized_route:
                    turn = (regenerate_latest_speech() if admission == "addressed" else
                            NativeAssistantTurn("", (), disposition="ignored"))
                elif (round_index == 0 and conversation_disposition and media is not None and speak
                        and getattr(self.backplane, "direct_acoustic_streaming", False)
                        and (review_delivery or not self._recent_room_speech) and callable(stream_acoustic)
                        and callable(getattr(self.speech, "continuing_frames", None))):
                    if review_address and callable(prefetch):
                        prefetch(media, cancel)
                    if (getattr(media, "transcript_future", None) is not None
                            or getattr(media, "reference_recognition", None) is not None):
                        start_address_review()
                    turn, continuing = yield from self._complete_with_speech_prefix(
                        prompt, media, visible, prompt_audio_index, max_new_tokens, cancel, language, release, resources,
                        speech_text, trace_round, complete_turn=stream_acoustic, prepare_before_commit=True,
                        activity_observer=activity_observer, private_only=review_delivery,
                        on_private_prefix=start_address_review,
                        alternative_turn=recognized_alternative if review_address and self.addressee is not None else None,
                    )
                    if preparing:
                        return
                    if (turn is None or review_delivery and turn.disposition == "ignored") and not cancel.is_set():
                        if not addressed():
                            turn = NativeAssistantTurn("", (), disposition="ignored")
                        elif address_verdict() != "repeat":
                            turn = regenerate_latest_speech() if review_address else None
                            if (turn is None or turn.disposition == "ignored") and not cancel.is_set():
                                turn = yield from complete_conversation()
                elif preparing:
                    return
                elif conversation_disposition and media is not None and (round_index == 0 or not self.progressive_speech):
                    if addressed():
                        turn = yield from complete_conversation()
                    else:
                        turn = NativeAssistantTurn("", (), disposition="ignored")
                elif (self.progressive_speech and speak and language == "en"
                        and (not defer_tool_speech or not definitions)):
                    turn, continuing = yield from self._complete_with_speech_prefix(
                        prompt, media, visible, prompt_audio_index, max_new_tokens, cancel, language, release, resources,
                        speech_text, trace_round, private_only=review_delivery, activity_observer=activity_observer,
                    )
                else:
                    turn = self._complete_turn(prompt, media, visible, prompt_audio_index, max_new_tokens, cancel,
                                               trace_decode=trace_round)
                literal_repetition = None
                extract_repetition = getattr(self.backplane, "extract_live_repetition", None)
                if review_address:
                    start_address_review()
                admission = address_verdict()

                def delivery_clarification(decision, phase):
                    if activity_observer is not None:
                        activity_observer(event="public_delivery_clarification", stage=phase, decision=decision)
                    return NativeAssistantTurn(
                        "I heard you. Please rephrase the request so I can continue.",
                        (), disposition="clarification",
                    )

                if admission == "conversation" and not cancel.is_set():
                    discard_private_speech()
                    if isinstance(continuing, _HeldSpeech):
                        continuing.close()
                    continuing = None
                    observation_tools = [entry for entry in definitions
                                         if entry["function"]["name"] in CONVERSATION_OBSERVATION_TOOLS]
                    visible = observation_tools
                    visible_names = {entry["function"]["name"] for entry in visible}
                    turn = regenerate_latest_speech(conversation_only=True)
                    if turn is None or any(call.name not in visible_names for call in turn.calls):
                        turn = NativeAssistantTurn("", (), disposition="ignored")
                if admission == "repeat" and not cancel.is_set():
                    # A literal request authorizes only the verified span. A
                    # failed extraction cannot release the unrelated draft.
                    turn = NativeAssistantTurn("", (), disposition="ignored")
                    heard = live_delivery_heard(media)
                    if heard and callable(extract_repetition):
                        try:
                            room_speech = [text for when, text in self._recent_room_speech
                                           if time.monotonic() - when < 120]
                            proposed_text = extract_repetition(repetition_prompt(heard, room_speech), cancelled=cancel)
                            literal_repetition = confirmed_repetition(heard, proposed_text)
                        except (RuntimeError, ValueError, OSError) as error:
                            logging.getLogger(__name__).warning("Native repetition extraction failed: %s", type(error).__name__)
                        if literal_repetition and not cancel.is_set():
                            turn = validate_visible_turn(NativeAssistantTurn(
                                literal_repetition, (), disposition="intentional_repeat",
                            ))
                if cancel.is_set():
                    return
                missing_addressed_reply = (admission == "addressed" and speak
                                           and (turn is None or not (turn.text or turn.calls)))
                if missing_addressed_reply:
                    discard_private_speech()
                    if isinstance(continuing, _HeldSpeech):
                        continuing.close()
                    continuing = None
                    turn = delivery_clarification("no_reply", "admitted_reply")
                elif turn is None:
                    return
                if (turn.text or turn.calls) and admission not in {None, "addressed", "repeat", "conversation"}:
                    turn = NativeAssistantTurn("", (), disposition="ignored")
                if cancel.is_set():
                    return
                if review_delivery and (turn.text or turn.calls) and literal_repetition is None and not missing_addressed_reply:
                    phase = "initial_reply" if round_index == 0 else "task_continuation"
                    if background_handoff:
                        phase = "task_handoff"
                    elif observation_tools is not None:
                        phase = "conversation_reply"
                    elif admission == "addressed":
                        if any(call.name == "background_task" for call in turn.calls):
                            phase = "admitted_task_control"
                        else:
                            phase = "admitted_reply"

                    def check_delivery(proposal):
                        if (not (proposal.text or proposal.calls) or proposal.disposition == "intentional_repeat"
                                or (background_handoff and proposal.calls)
                                or (observation_tools is not None and any(call.name not in visible_names for call in proposal.calls))):
                            return "revise"
                        words = _public_task_text(proposal) if task_speech else proposal.text
                        if defer_tool_speech and proposal.calls:
                            words = ""
                        if copied_live_speech(history, audio_index, live_delivery_heard(media), words,
                                              already_spoken=spoken_this_turn):
                            if activity_observer is not None:
                                activity_observer(event="public_delivery_source_conflict", stage=phase)
                            if any(call.name != _UPDATE_NAME for call in proposal.calls):
                                verdict = self._review_live_delivery(history, media, audio_index, "", proposal.calls,
                                                                     phase, cancel, activity_observer, spoken_this_turn,
                                                                     observation_tools=tuple(sorted(visible_names)) if observation_tools is not None else ())
                                return "act" if verdict == "speak" else verdict
                            return "revise"
                        if words and continuing is None:
                            prepare_private_speech(words)
                        return self._review_live_delivery(history, media, audio_index, words, proposal.calls,
                                                          phase, cancel, activity_observer, spoken_this_turn,
                                                          task_handoff=background_handoff,
                                                          observation_tools=tuple(sorted(visible_names)) if observation_tools is not None else ())

                    decision = check_delivery(turn)
                    if (decision == "revise" or decision == "quiet" and review_address) and not cancel.is_set():
                        if isinstance(continuing, _HeldSpeech):
                            continuing.close()
                            continuing = None
                        discard_private_speech()
                        replacement = (regenerate_latest_speech(conversation_only=admission == "conversation")
                                       if round_index == 0 else None)
                        if replacement is None and decision == "revise" and admission != "conversation" and not cancel.is_set():
                            revised, revised_index = _with_system_notice(prompt, prompt_audio_index, (
                                "The prior draft failed the public delivery check. Give the relevant reply or a justified "
                                "native action. Keep private commentary out of speech and ground current-state claims "
                                "in actual results."
                            ))
                            replacement = self._complete_turn(revised, media, visible, revised_index, max_new_tokens, cancel,
                                                              trace_decode=trace_round)
                        if decision == "quiet" and replacement is None:
                            turn = NativeAssistantTurn("", (), disposition="ignored")
                        else:
                            turn = replacement
                        if cancel.is_set():
                            return
                        from sophon_harness.conversation_recovery import resolve_disposition

                        if turn is not None:
                            turn = resolve_disposition(turn)
                            if observation_tools is not None and any(call.name not in visible_names for call in turn.calls):
                                turn = NativeAssistantTurn("", (), disposition="ignored")
                            decision = "quiet" if turn.disposition == "ignored" else check_delivery(turn)
                    if cancel.is_set():
                        return
                    effects = (tuple(call for call in turn.calls if call.name != _UPDATE_NAME)
                               if decision == "act" and turn is not None else ())
                    if admission == "addressed" and speak and decision != "speak" and not effects:
                        discard_private_speech()
                        if isinstance(continuing, _HeldSpeech):
                            continuing.close()
                        continuing = None
                        turn = delivery_clarification(decision, phase)
                    elif turn is None:
                        return
                    elif decision == "quiet" and (round_index == 0 or not speak):
                        turn = NativeAssistantTurn("", (), disposition="ignored")
                    elif effects:
                        turn = replace(turn, text="", calls=effects)
                    elif decision != "speak":
                        if round_index > 0 and speak:
                            if not recovering_delivery and (max_tool_rounds is None or round_index < max_tool_rounds):
                                recovering_delivery = True
                                continue
                            raise NativeAssistantFormatError("public delivery review held the unfinished task closeout")
                        return
                if turn.calls:
                    if max_tool_rounds is not None and (round_index == max_tool_rounds or len(turn.calls) > 8):
                        raise NativeToolBudgetExhausted("native tool execution budget exhausted")
                    rejected_calls = {}
                    malformed = set()
                    turn = replace(turn, calls=tuple(_string_arguments(call, validators) for call in turn.calls))
                    for call in turn.calls:
                        if call.id in seen_calls:
                            raise ValueError("native model reused a tool call ID")
                        if call.name not in validators or _ROLE_MARKUP.search(json.dumps(call.arguments, allow_nan=False)):
                            if select_tools is None:
                                raise ValueError("unregistered tool or control markup in tool arguments")
                            # A live turn reports a malformed call back so the model can correct it and continue.
                            malformed.add(call.id)
                            rejected_calls[call.id] = {
                                "error": "malformed_tool_call", "dispatched": False, "retry_mode": "correct_arguments",
                                "message": ("Call a listed tool, and write each parameter as <parameter=name>, a newline, "
                                            "the value, a newline, then </parameter>."),
                            }
                        elif select_tools is None and not (conversation_disposition and media is not None):
                            # Strict batch callers expect the schema exception. Live acoustic
                            # turns can instead correct a rejected proposal in the same dialogue.
                            validators[call.name].validate(call.arguments)
                        elif call.name not in visible_names:
                            rejected_calls[call.id] = {"error": "tool_not_discovered", "dispatched": False,
                                                       "message": "Discover its exact schema with tool_search first."}
                        elif error := next(validators[call.name].iter_errors(call.arguments), None):
                            rejected_calls[call.id] = {"error": "invalid_arguments", "dispatched": False,
                                                       "retry_mode": "correct_arguments",
                                                       "path": list(error.absolute_path), "rule": error.validator,
                                                       "message": error.message[:500]}
                        seen_calls.add(call.id)
                    if malformed:
                        turn = replace(turn, calls=tuple(
                            replace(call, arguments={}) if call.id in malformed else call for call in turn.calls))
                if (continuing is None or isinstance(continuing, _HeldSpeech) or turn.calls) and release is not None and (
                        not release() or cancel.is_set()):
                    return
                if conversation_disposition and media is not None and round_index == 0:
                    caller = live_delivery_heard(media)
                    if admission == "addressed" and isinstance(caller, str) and caller.strip():
                        self._last_addressed_input = (time.monotonic(), caller[-500:])
                    if turn.disposition == "ignored" and admission in {None, "elsewhere"}:
                        if isinstance(caller, str) and caller.strip():
                            self._recent_room_speech.append((time.monotonic(), caller[-500:]))
                    elif turn.disposition != "ignored":
                        self._recent_room_speech.clear()
                tool_preface = defer_tool_speech and bool(turn.calls)
                public_text = _public_task_text(turn) if task_speech else turn.text
                if tool_preface:
                    public_text = ""
                if task_speech and turn.calls:
                    public_text = _public_task_text(replace(turn, calls=tuple(call for call in turn.calls
                                                                            if call.id not in rejected_calls)))
                    if review_delivery and rejected_calls:
                        public_text = ""
                if isinstance(continuing, _HeldSpeech):
                    # Release only the PCM whose text survived public review,
                    # native validation and the application's commit fence.
                    if (public_text and (not turn.calls or task_speech and not rejected_calls)
                            and continuing.approve(speech_text(public_text))):
                        held_speech = continuing
                    else:
                        continuing.close()
                    continuing = None
                elif held_speech is not None and (turn.calls and not review_delivery
                                                  or not held_speech.approve(speech_text(public_text))):
                    discard_private_speech()
                # Keep the model's tool round in history without treating its text as a user-facing reply.
                yield NativeAssistantTurn("", turn.calls) if tool_preface else replace(turn, text=public_text)
                if cancel.is_set():
                    return
                if continuing is not None:
                    final_text, frames = continuing
                    final_text.set_result(speech_text(public_text))
                    speech_frames = (frame for frame in frames if frame is not None)
                elif held_speech is not None:
                    speech_frames = held_speech.frames()
                elif speak and public_text and not tool_preface:
                    speech_frames = resources.enter_context(closing(self._speech(speech_text(public_text), language, cancel)))
                else:
                    speech_frames = ()
                if not turn.calls:
                    yield from speech_frames
                    return
                history.append(turn.as_message())
                deadline = time.monotonic() + tool_timeout_s
                executor = ThreadPoolExecutor(max_workers=min(4, len(turn.calls)))
                finished = False
                try:
                    pending = [
                        (call, executor.submit(execute, call, rejected_calls.get(call.id) or
                                               _check_tool_result_bindings(call, bindings, result_values), trace_round))
                        for call in turn.calls
                    ]
                    rendered_progress = False
                    speech_failed = False
                    for frame in speech_frames:
                        if isinstance(frame, NativeSpeechFrame) and frame.pcm:
                            rendered_progress = True
                        elif isinstance(frame, NativeSpeechFailure):
                            speech_failed = True
                        yield frame
                    if rendered_progress and task_speech and not cancel.is_set():
                        public_speech_rendered(public_text, record_history=False)
                        yield NativeSpeechSegmentDone()
                    # The caller can cancel playback and pending tools while either runs.
                    remaining = {future for _, future in pending if not future.done()}
                    while remaining and not cancel.is_set() and time.monotonic() < deadline:
                        _, remaining = wait(remaining, timeout=min(0.1, max(0, deadline - time.monotonic())))
                    if cancel.is_set():
                        return
                    if remaining:
                        raise TimeoutError("native tool round timed out")
                    results = []
                    for call, future in pending:
                        result, completed_at = future.result()
                        if completed_at > deadline:
                            raise TimeoutError("native tool round timed out")
                        if result.call != call or result.status not in {"ok", "error", "cancelled"}:
                            raise ValueError("tool result does not match its committed call")
                        if task_speech and call.name == _UPDATE_NAME and result.status == "ok":
                            result = (NativeToolResult(call, "ok", {"speech_rendered": True}) if rendered_progress and not speech_failed
                                      else NativeToolResult(call, "error", {"error": "speech_render_failed"}))
                        results.append((result, result.as_message()))
                        if result.status == "ok":
                            if result.call.name == "safe_math_eval" and isinstance(result.data, dict):
                                value = result.data.get("result")
                                if (type(value) in (int, float) and abs(value) <= 999_999_999
                                        and int(value) == value):
                                    verified_integers.add(int(value))
                            for (source_tool, path), values in result_values.items():
                                if result.call.name == source_tool:
                                    value = _bound_result_value(result.data, path)
                                    if type(value) in _RESULT_VALUE_TYPES:
                                        values.add((type(value), value))
                    finished = True
                    if task_speech and any(result.call.name != _UPDATE_NAME for result, _ in results):
                        silent_rounds += 1
                    for result, message in results:
                        if cancel.is_set():
                            return
                        if result.call.name != _UPDATE_NAME:
                            recovering_delivery = False
                        if (speak and conversation_disposition and result.call.name == "background_task"
                                and result.status == "ok" and isinstance(result.data, dict)
                                and result.data.get("accepted") is True):
                            action = result.call.arguments.get("action")
                            accepted_task = result.data.get("task")
                            if (
                                action == "start" and isinstance(result.data.get("task_id"), str)
                                and bool(result.data["task_id"])
                            ) or (
                                action == "update" and isinstance(accepted_task, dict)
                                and isinstance(accepted_task.get("task_id"), str)
                                and accepted_task["task_id"] == result.call.arguments.get("task_id")
                            ):
                                background_handoff = {"action": action, "receipt": result.data}
                        signature = (result.call.name, json.dumps(result.call.arguments, sort_keys=True))
                        if (result.status == "error" and isinstance(result.data, dict)
                                and result.data.get("retry_mode") in {"correct_arguments", "change_capability", "report_failure"}):
                            failed_calls[signature] = result.data
                        elif result.status == "ok":
                            failed_calls.pop(signature, None)
                        history.append(message)
                        yield result
                finally:
                    if not finished:
                        cancel.set()
                    executor.shutdown(wait=False, cancel_futures=True)

    def _complete_conversation_turn(self, history, media, definitions, audio_index, max_new_tokens, cancel,
                                    trace_decode, activity_observer=None, *, continued_task=False, failed_calls=None,
                                    acknowledge=False, release=None, language="en", public_speech_rendered=None,
                                    prepare_private_speech=None, discard_private_speech=None, review_delivery=False):
        """Resolve conversational intent before committing speech or any device action."""
        from sophon_harness.conversation_recovery import (
            CONTROL_GUIDANCE, CONTROL_NAME, CONTROL_TOOL, COPY_REPAIR, NATURAL_CONVERSATION_GUIDANCE, accumulated_reply, copied_caller_reply,
            copied_previous_reply, intent_messages, repeated_reply_span, resolve_disposition,
        )

        if not continued_task:
            prepare_speculative = getattr(self.backplane, "prepare_speculative_conversation_media", None)
            if callable(prepare_speculative):
                prepare_speculative(history, audio_index, media, cancel,
                                    tools=definitions,
                                    max_new_tokens=max_new_tokens,
                                    on_speech_prefix=(lambda text: prepare_private_speech(text, prefix=True))
                                    if prepare_private_speech is not None else None)
        prepare_media = getattr(self.backplane, "prepare_conversation_media", None)
        if callable(prepare_media):
            prepare_media(media)
        if cancel.is_set():
            return None
        caller = getattr(media, "transcript_evidence", None) or getattr(media, "user_text", None)
        if not review_delivery and getattr(media, "transcript_evidence", None):
            from sophon_harness.acoustic_history import recognition_text, with_recognition_text

            # The recognizer may have finished after the first native draft.
            # Keep the resulting words with the original user audio on retry.
            user = history[audio_index]
            history = [*history[:audio_index],
                       {**user, "content": with_recognition_text(user["content"], recognition_text(media))},
                       *history[audio_index + 1:]]
        proposal = getattr(media, "speculative_response", None)
        if (prepare_private_speech is not None and proposal and proposal.get("decision") == "reply"
                and proposal.get("speech") and not copied_caller_reply(proposal["speech"], caller)):
            try:
                provisional = validate_visible_turn(NativeAssistantTurn(proposal["speech"], ()))
                prepare_private_speech(provisional.text)
            except (NativeAssistantFormatError, ValueError):
                pass
        logger = logging.getLogger(__name__)
        # A short, session-local record of unaddressed room speech helps tell
        # ongoing side conversations from a new request. It is never passed to
        # the main response or tool prompt and never becomes episodic memory.
        recent_room_speech = [] if continued_task else [text for when, text in self._recent_room_speech if time.monotonic() - when < 120]
        engaged_context = continued_task or not recent_room_speech and any(
            message.get("role") == "assistant" and message.get("content") for message in history[:audio_index])

        classify_audio = getattr(self.backplane, "classify_conversation_audio", None)
        acknowledgment = ""
        clarification = ""
        reviewed_replacement = ""
        capability_review = bool(definitions) and getattr(self.backplane, "review_capability_completion", False)

        def assess(draft=None, *, acoustic=False, evidence_only=False):
            nonlocal acknowledgment, clarification, reviewed_replacement
            clarification = ""
            reviewed_replacement = ""
            if cancel.is_set() or (not acoustic and (not isinstance(caller, str) or not caller.strip())):
                return None
            review_options = {}
            if capability_review:
                review_options["available_tools"] = tuple(tool["function"]["name"] for tool in definitions)
            if recognition_review := getattr(media, "recognition_review", None):
                review_options["recognition_review"] = recognition_review
            if perception := getattr(media, "perception_observation", None):
                review_options["perception_evidence"] = perception.summary()
            if runtime_state := getattr(media, "runtime_state", None):
                review_options["runtime_state"] = runtime_state
            messages, choices = intent_messages(
                history, audio_index, caller, draft, recent_room_speech=recent_room_speech,
                structured=getattr(self.backplane, "structured_conversation_intent", False),
                task_speech=acknowledge and draft is None and not evidence_only,
                **review_options,
            )
            deliberate = bool(recent_room_speech) and not acoustic
            structured_options = ({"room_context": bool(recent_room_speech), "engaged_context": engaged_context,
                                   "action_review": bool(isinstance(draft, dict) and draft.get("actions"))}
                                  if getattr(self.backplane, "structured_conversation_intent", False) else {})
            started = time.monotonic()
            activity_id = f"intent-{time.monotonic_ns()}"
            stage = ("conversation_addressee" if evidence_only else
                     "conversation_review" if draft is not None else "conversation_intent")
            metadata = {"activity_id": activity_id, "stage": stage, "acoustic": acoustic,
                        "draft_review": draft is not None}

            def publish(phase, **extra):
                event = "conversation_assessment_started" if phase == "start" else "conversation_assessment_finished"
                if activity_observer is not None:
                    activity_observer(event=event, phase=phase, **metadata, **extra)
                if trace_decode is not None:
                    trace_decode({"activity_event": event, "phase": phase, "monotonic_ns": time.monotonic_ns(),
                                  **metadata, **extra})

            publish("start")
            try:
                classify = getattr(self.backplane, "classify_conversation", None)
                review_task = getattr(self.backplane, "review_completed_task", None)
                decision = None
                if continued_task and isinstance(draft, dict) and not draft.get("actions") and callable(review_task):
                    decision = review_task(messages, cancelled=cancel)
                if evidence_only:
                    decision = self.backplane.classify_address_evidence(messages, media=media, cancelled=cancel)
                    choices = ("elsewhere", "ambiguous")
                elif decision is None and acoustic and callable(classify_audio):
                    decision = classify_audio(messages, choices, media=media, cancelled=cancel, deliberate=deliberate,
                                              **structured_options)
                elif decision is None and callable(classify):
                    decision = classify(messages, choices, cancelled=cancel, deliberate=deliberate, **structured_options)
                elif decision is None:
                    # The miniature text-only native turn avoids the acoustic
                    # decoder's tendency to reproduce the caller's waveform.
                    assessed = self._complete_turn(messages, None, [], None, 256, cancel)
                    decision = assessed.text.strip().casefold() if assessed is not None and not assessed.calls else None
                if isinstance(decision, tuple) and len(decision) == 2 and decision[0] == "task":
                    decision, words = decision
                    if acknowledge and draft is None and isinstance(words, str):
                        acknowledgment = words.strip()
                elif (draft is not None and isinstance(decision, tuple) and len(decision) == 2
                      and decision[0] == "clarify" and isinstance(decision[1], str)):
                    clarification = decision[1].strip()
                    decision = "clarify" if clarification else None
                elif (draft is not None and isinstance(decision, tuple) and len(decision) == 2
                      and decision[0] == "repair" and isinstance(decision[1], str)):
                    reviewed_replacement = decision[1].strip()
                    decision = "repair" if reviewed_replacement else None
                decision = decision if decision in choices or (draft is not None and decision in {"clarify", "repair", "accept_verified"}) else None
            except (ValueError, RuntimeError, KeyError, TypeError) as error:
                logger.warning("Native conversation assessment failed: %s", type(error).__name__)
                decision = None
            elapsed = time.monotonic() - started
            publish("end", decision=decision or "unresolved", elapsed_s=elapsed)
            logger.info("Native conversation assessment: %s in %.3fs", decision, elapsed)
            from training_suite import live_transcript
            live_transcript.record("conversation_assessment", decision=decision, draft_review=draft is not None,
                                   acoustic=acoustic, elapsed_s=time.monotonic() - started)
            return decision

        suppression_evidence = None

        def can_suppress():
            nonlocal suppression_evidence
            if not callable(getattr(self.backplane, "classify_address_evidence", None)):
                return True
            if suppression_evidence is None:
                suppression_evidence = assess(acoustic=True, evidence_only=True) == "elsewhere"
            return suppression_evidence

        def finish_speech(turn, intent):
            review_style = getattr(self.backplane, "review_public_speech", None)
            review_sentences = getattr(self.backplane, "review_speech_sentences", None)
            if ((not callable(review_style) and not callable(review_sentences)) or not turn.text or turn.calls
                    or intent == "repeat" or cancel.is_set()):
                return turn
            instructions = (
                "Classify the closing sentence in the context of the caller's current words. "
                "First, if the caller explicitly requested those words as a quotation, reading, or repetition, "
                "choose conversational and preserve them. Otherwise choose one speech act. "
                "solicit_work: offers further help, announces availability, volunteers an extra answer or optional "
                "explanation, or invites the caller to ask for assistance. This includes conditional offers even when "
                "they sound polite or relate broadly to the current subject. "
                "new_agenda: asks or demands that the caller introduce an unspecified desire, purpose, need, task, "
                "question, or new topic. This includes curt or friendly invitations, and content-free prompts for more "
                "when a substantive answer has already been given. "
                "conversational: directly answers or develops the actual subject, expresses emotion, returns a greeting "
                "with a genuine question about the other person's state, or asks for missing information needed to "
                "answer the current request. A completed thought can end without soliciting another exchange. "
                "For instance, 'Feel free to come back if you need more support' is solicit_work; 'Tell me what brings "
                "you here' is new_agenda; 'Did your headache ease?' and 'How have you been since the move?' are "
                "conversational. If the caller requests that a sentence be read exactly, its function is a quotation. "
                "Classify the closing sentence regardless of personality or politeness. Return solicit_work, "
                "new_agenda, or conversational."
            )
            started = time.monotonic()
            activity_id = f"conversation-style-{time.monotonic_ns()}"
            def publish_style(phase, **fields):
                event = "conversation_style_review_started" if phase == "start" else "conversation_style_review_finished"
                metadata = {"activity_id": activity_id, "phase": phase, **fields}
                if activity_observer is not None:
                    activity_observer(event=event, **metadata)
                if trace_decode is not None:
                    trace_decode({"activity_event": event, "monotonic_ns": time.monotonic_ns(), **metadata})
            publish_style("start")
            revised = False
            try:
                if callable(review_sentences):
                    sentences = re.split(r"(?<=[.!?])\s+", turn.text.strip())
                    review_instructions = (
                        "Classify the conversational function of every sentence independently, in order. "
                        "requested_content: supplies information, concrete limitations, relevant uncertainty, or clarification requested by the caller. "
                        "relevant_expression: emotional, personal or stylistic expression that furthers the actual subject. "
                        "unrequested_commentary: introduces an unrelated agenda, discusses the speaker's own category or terminology, "
                        "or makes a comparison to other kinds of speakers without the caller asking for that explanation. "
                        "An ordinary question about an experience asks for the activity, observation or memory that the words refer to. "
                        "A discussion of whether the words apply to the speaker is unrequested commentary unless the caller actually "
                        "asks about the term's definition or the speaker's category. This holds even when other sentences answer correctly. "
                        "unsupported_claim: asserts a state, identity or outcome beyond the provided observation evidence or its coverage. "
                        "service_invitation: solicits further work or an unspecified new topic. "
                        "uncertain: the sentence combines important requested content and another function that cannot be separated safely. "
                        "Preserve explicitly requested quotations as requested_content. Return JSON with roles, exactly one of these "
                        "six labels for each sentence in its original order."
                    )
                    data = {"latest_caller": caller, "sentences": sentences}
                    if perception := getattr(media, "perception_observation", None):
                        data["identity_observations"] = perception.summary()
                    if runtime_state := getattr(media, "runtime_state", None):
                        data["observed_runtime_state"] = runtime_state
                    messages = [{"role": "system", "content": review_instructions}, {"role": "user", "content":
                        json.dumps(data, ensure_ascii=False).replace("<", r"\u003c").replace(">", r"\u003e")}]
                    roles = review_sentences(messages, cancelled=cancel, max_new_tokens=min(384, 24 + 8 * len(sentences)))
                    valid_roles = {"requested_content", "relevant_expression", "unrequested_commentary", "unsupported_claim", "service_invitation", "uncertain"}
                    if isinstance(roles, list) and len(roles) == len(sentences) and all(isinstance(role, str) and role in valid_roles for role in roles):
                        omitted = {index for index, role in enumerate(roles) if role in {"unrequested_commentary", "unsupported_claim", "service_invitation"}}
                        if omitted:
                            revised = True
                            kept = [sentence for index, sentence in enumerate(sentences) if index not in omitted]
                            if not kept:
                                regenerate = getattr(self.backplane, "rephrase_public_speech", None)
                                if not callable(regenerate):
                                    return None
                                conversation, _ = intent_messages(history, audio_index, caller, recent_room_speech=recent_room_speech, task_speech=True)
                                evidence = json.loads(conversation[-1]["content"])
                                evidence.update({key:value for key,value in data.items() if key != "sentences"})
                                evidence["reviewed_functions"] = roles
                                messages = [{"role": "system", "content": (
                                    NATURAL_CONVERSATION_GUIDANCE + " " + evidence.get("speaking_preferences", "") + "\n\n"
                                    "Answer the latest speaker in a direct conversational voice. Express a stance or reaction when the subject calls for one. "
                                    "Use observed activity and memory for questions about experience. Give the relevant information or a specific "
                                    "clarification, then finish the thought. Return JSON with reply containing only your spoken answer.")},
                                    {"role": "user", "content": json.dumps(evidence, ensure_ascii=False)}]
                                replacement = regenerate(messages, cancelled=cancel, max_new_tokens=max(128, max_new_tokens))
                                if (not isinstance(replacement,str) or not replacement.strip() or copied_caller_reply(replacement,caller)
                                        or repeated_reply_span(replacement) or any(copied_previous_reply(replacement, previous) for previous in previous_replies)):
                                    return None
                                replacement_sentences = re.split(r"(?<=[.!?])\s+",replacement.strip())
                                messages = [{"role":"system","content":review_instructions}, {"role":"user","content":
                                    json.dumps({**data,"sentences":replacement_sentences},ensure_ascii=False).replace("<",r"\u003c").replace(">",r"\u003e")}]
                                replacement_roles = review_sentences(messages,cancelled=cancel,max_new_tokens=min(384,24+8*len(replacement_sentences)))
                                if (isinstance(replacement_roles,list) and len(replacement_roles)==len(replacement_sentences)
                                        and all(isinstance(role,str) and role in valid_roles for role in replacement_roles)):
                                    replacement_sentences = [sentence for sentence,role in zip(replacement_sentences,replacement_roles)
                                                             if role not in {"unrequested_commentary","unsupported_claim","service_invitation"}]
                                if not replacement_sentences:
                                    return None
                                return validate_visible_turn(replace(turn,text=" ".join(replacement_sentences)))
                            turn = validate_visible_turn(replace(turn, text=" ".join(kept)))
                        return turn
                if not callable(review_style):
                    return turn
                # Let the resident model judge the function of each closing sentence.
                # Retain its exact preceding speech and affect cues, without rewriting facts.
                while turn.text.strip() and not cancel.is_set():
                    sentences = re.split(r"(?<=[.!?])\s+", turn.text.strip())
                    data = {"latest_caller": caller, "closing_sentence": sentences[-1]}
                    messages = [{"role": "system", "content": instructions}, {"role": "user", "content":
                        json.dumps(data, ensure_ascii=False).replace("<", r"\u003c").replace(">", r"\u003e")}]
                    output = review_style(messages, cancelled=cancel, max_new_tokens=24)
                    if not isinstance(output, str) or output.strip().casefold() not in {"solicit_work", "new_agenda"}:
                        break
                    revised = True
                    if len(sentences) == 1:
                        # A draft consisting solely of solicitation needs a fresh answer.
                        return None
                    turn = validate_visible_turn(replace(turn, text=" ".join(sentences[:-1])))
            except (ValueError, RuntimeError, KeyError, TypeError) as error:
                logger.warning("Native conversational style review failed: %s", type(error).__name__)
            finally:
                publish_style("end", elapsed_s=time.monotonic() - started, revised=revised)
            return turn

        acoustic_first = (not continued_task and callable(classify_audio)
                          and getattr(self.backplane, "prefer_acoustic_conversation_intent", False)
                          and bool(getattr(media, "admission_pcm", None)))
        intent = "respond" if continued_task else assess(acoustic=acoustic_first)
        text_intent = None if acoustic_first else intent
        acoustic_assessed = acoustic_first and intent is not None
        if intent is None and not continued_task:
            if acoustic_first:
                intent = text_intent = assess()
            elif callable(classify_audio):
                intent = text_intent = assess(acoustic=True)
        if intent in {"ignore", "uncertain"} and callable(classify_audio) and not acoustic_assessed:
            # ASR is supporting evidence. Resolve unclear addressees or proposed
            # suppression against the original audio before committing a turn.
            confirmation = assess(acoustic=True)
            if confirmation in {"ignore", "repeat"}:
                intent = confirmation
            elif confirmation in {"respond", "task"} and intent == "uncertain":
                intent = confirmation
            else:
                intent = "uncertain"
        if cancel.is_set():
            return None
        if intent == "ignore":
            if can_suppress():
                return NativeAssistantTurn("", (), disposition="ignored")
            intent = "uncertain" if recent_room_speech else "respond"

        # Admission may select a better acoustically supported recognition.
        # Reuse that exact caller text for the reply and receipt verification.
        caller = getattr(media, "transcript_evidence", None) or getattr(media, "user_text", None) or caller
        # The acoustic model may already have generated a direct, addressed
        # conversational reply in the same native decision. Preserve its words
        # and check the existing echo/history guards before ordinary delivery.
        # Requests routed to tools and ambiguous input keep the full path.
        previous_replies = [message["content"] for message in reversed(history[:audio_index])
                            if message.get("role") == "assistant" and isinstance(message.get("content"), str)
                            and message["content"]][:6]
        direct_reply = getattr(media, "admitted_public_reply", None)
        if intent == "respond" and direct_reply and not continued_task:
            media.admitted_public_reply = None
            if (not copied_caller_reply(direct_reply, caller) and not repeated_reply_span(direct_reply)
                    and not any(copied_previous_reply(direct_reply, past) for past in previous_replies)):
                try:
                    direct = validate_visible_turn(NativeAssistantTurn(direct_reply, ()))
                    # The trained response-preparation path performs one joint
                    # native evidence, address, capability and delivery review.
                    # Preserve that result through the remaining commit fence.
                    if getattr(media, "speculative_reply_verified", False):
                        return direct
                    verify = getattr(self.backplane, "review_direct_acoustic_reply", None)
                    if callable(verify) and prepare_private_speech is not None:
                        prepare_private_speech(direct.text)
                    verdict = (verify(caller, direct.text, definitions, media=media, cancelled=cancel)
                               if callable(verify) else "review" if capability_review else "accept")
                    if verdict == "task" and definitions:
                        intent = "task"
                        media.conversational = False
                    elif verdict == "accept":
                        final = finish_speech(direct, intent)
                        if final is not None and final.text:
                            return final
                except (NativeAssistantFormatError, ValueError, RuntimeError):
                    pass

        if discard_private_speech is not None:
            discard_private_speech()

        admitted_task = intent == "task"
        if admitted_task:
            intent = "respond"
            if (not acknowledgment and not recent_room_speech and caller and acknowledge
                    and not getattr(media, "speculative_task_verified", False)):
                generate = getattr(self.backplane, "task_acknowledgment", None)
                if callable(generate) and (release is None or release()) and not cancel.is_set():
                    style = history[0].get("content", "")
                    if not isinstance(style, str):
                        style = ""
                    prompt = [{"role": "system", "content": style + (
                        "\n\nThe current addressed task will continue immediately after this public utterance. "
                        "When a brief acknowledgment would be natural, speak one short sentence about the work you are about to begin. "
                        "Use the selected personality and appropriate native vocal cues. Give no result yet. "
                        "If the request needs no acknowledgment, return SILENT."
                    )}, {"role": "user", "content": "Latest speech recognition hypothesis: " +
                          json.dumps(caller, ensure_ascii=False).replace("<", r"\u003c").replace(">", r"\u003e")}]
                    started = time.monotonic()
                    activity_id = f"task-acknowledgment-{time.monotonic_ns()}"
                    def mark(phase, **fields):
                        event = "conversation_acknowledgment_started" if phase == "start" else "conversation_acknowledgment_finished"
                        metadata = {"activity_id": activity_id, "phase": phase, **fields}
                        if activity_observer is not None:
                            activity_observer(event=event, **metadata)
                        if trace_decode is not None:
                            trace_decode({"activity_event": event, "monotonic_ns": time.monotonic_ns(), **metadata})
                    mark("start")
                    try:
                        words = generate(prompt, cancelled=cancel)
                        if isinstance(words, str) and words.strip().casefold() != "silent":
                            acknowledgment = words.strip()
                    except (ValueError, RuntimeError, KeyError, TypeError) as error:
                        logger.warning("Native task acknowledgment failed: %s", type(error).__name__)
                    finally:
                        mark("end", elapsed_s=time.monotonic() - started, selected=bool(acknowledgment))
            if acknowledgment and not recent_room_speech and not copied_caller_reply(acknowledgment, caller) and not repeated_reply_span(acknowledgment):
                try:
                    prelude = validate_visible_turn(NativeAssistantTurn(acknowledgment, (), disposition="progress"))
                except ValueError:
                    prelude = None
                if prelude is not None and review_delivery:
                    decision = ("revise" if copied_live_speech(history, audio_index, caller, prelude.text)
                                else self._review_live_delivery(history, media, audio_index, prelude.text, (),
                                                                "task_acknowledgment", cancel, activity_observer))
                    if decision == "quiet":
                        return NativeAssistantTurn("", (), disposition="ignored")
                    if decision != "speak":
                        prelude = None
                if prelude is not None:
                    if (release is not None and not release()) or cancel.is_set():
                        return None
                    yield prelude
                    rendered = False
                    for frame in self._speech(prelude.text, language, cancel):
                        if isinstance(frame, NativeSpeechFrame) and frame.pcm:
                            rendered = True
                        yield frame
                    if rendered and not cancel.is_set():
                        public_speech_rendered(prelude.text)
                        yield NativeSpeechSegmentDone()
                        history, audio_index = _with_system_notice(history, audio_index,
                            "You have already said this acknowledgment aloud: " + json.dumps(prelude.text, ensure_ascii=False)
                            + ". Continue the actual request and report new progress when useful.")
            if cancel.is_set():
                return None
            prepared_turn = getattr(media, "admitted_native_turn", None)
            if prepared_turn is not None:
                media.admitted_native_turn = None
                return validate_visible_turn(prepared_turn)

        allow_update = continued_task or admitted_task
        available = definitions if allow_update else [
            tool for tool in definitions if tool["function"]["name"] != _UPDATE_NAME
        ]
        allow_disposition = not continued_task and intent in {None, "uncertain", "repeat"}
        tools = [*available, CONTROL_TOOL] if allow_disposition else available
        if continued_task:
            guidance = ("Continue the current addressed request using its actual tool receipts. "
                        "Earlier tasks are historical context; return to them only when the latest caller asks.")
        elif allow_disposition:
            guidance = CONTROL_GUIDANCE
        else:
            guidance = ("Admission has established this speech is addressed to you. Give your own natural answer "
                        "to the latest caller, or use the needed native device tools. Do not transcribe the caller "
                        "or repeat earlier replies or internal instructions.")
        if not allow_update:
            guidance += (" Give a direct conversational reply as final speech, once. For work requiring a tool, "
                         "you can speak a brief preface with the actual native call; progress updates become available during work.")
        prompt, index = _with_system_notice(history, audio_index, guidance)
        previous = previous_replies[0] if previous_replies else ""
        failed_calls = failed_calls or {}
        withheld_tools = set()
        for attempt in range(3):
            if cancel.is_set():
                return None
            trace = trace_decode
            if attempt and trace_decode is not None:
                trace = lambda timing: trace_decode({**timing, "conversation_retry": attempt})
            turn = self._complete_turn(prompt, media, tools, index, max_new_tokens, cancel, trace_decode=trace)
            if turn is None or cancel.is_set():
                return None
            repeated_failures = {}
            premature_update = False
            unavailable_disposition = False
            try:
                unavailable_disposition = not allow_disposition and any(call.name == CONTROL_NAME for call in turn.calls)
                if unavailable_disposition:
                    raise NativeAssistantFormatError("conversation disposition was not offered for an admitted response")
                if any(call.name in withheld_tools for call in turn.calls):
                    raise NativeAssistantFormatError("the proposed tool was unavailable for this recovery draft")
                turn = resolve_disposition(turn)
                unconfirmed_repeat = turn.disposition == "intentional_repeat" and intent != "repeat"
                if unconfirmed_repeat:
                    # A control call does not itself establish that the operator
                    # asked to hear their own words. Review it as an ordinary reply.
                    turn = replace(turn, disposition=None)
                public_text = _public_task_text(turn)
                validate_visible_turn(replace(turn, text=public_text))
                recognition = getattr(media, "recognition_review", None) or {}
                if (intent == "respond" and turn.disposition == "clarification" and not turn.calls
                        and recognition.get("resolution") == "clarify"
                        and public_text.strip() == recognition.get("clarifying_question", "").strip()):
                    # The native model already resolved conflicting acoustic
                    # hypotheses by selecting this precise question. It is a
                    # completed clarification, not an unfinished device task.
                    return turn
            except NativeAssistantFormatError as error:
                reason = str(error)
            else:
                premature_update = not allow_update and any(call.name == _UPDATE_NAME for call in turn.calls)
                repeated_failures = {
                    call.name: failure for call in turn.calls
                    if (failure := failed_calls.get((call.name, json.dumps(call.arguments, sort_keys=True)))) is not None
                }
                if premature_update:
                    reason = "a progress update was proposed without an ongoing task"
                elif repeated_failures:
                    reason = "the same tool and arguments already failed with instructions to change the approach"
                    if continued_task and audio_index is not None:
                        # Keep the current audio and every receipt for the active task.
                        # Earlier dialogue can revive the same rejected approach.
                        system = history[:1] if history[0].get("role") == "system" else []
                        history = [*system, *history[audio_index:]]
                        audio_index = len(system)
                elif turn.disposition == "ignored":
                    if intent in (None, "uncertain") and (not caller or can_suppress()):
                        return turn
                    reason = "native silence lacked evidence that speech was addressed elsewhere"
                    allow_disposition = False
                    tools = available
                    guidance = ("The last attempt to stay silent had no evidence of another addressee. "
                                "Respond to the latest speech using the actual conversation, or ask a brief "
                                "specific question about what remains unclear. Use available tools for requested work.")
                    if attempt == 2 and not continued_task and caller and not cancel.is_set():
                        recognition = getattr(media, "recognition_review", None) or {}
                        question = (recognition.get("clarifying_question") or "") if recognition.get("resolution") == "clarify" else ""
                        clarify = getattr(self.backplane, "clarify_unresolved_address", None)
                        if not question and callable(clarify):
                            messages, _ = intent_messages(history, audio_index, caller,
                                                          recent_room_speech=recent_room_speech,
                                                          recognition_review=recognition)
                            question = clarify(messages, media=media, cancelled=cancel)
                        if cancel.is_set():
                            return None
                        if isinstance(question, str) and question.strip() and not copied_caller_reply(question, caller):
                            return validate_visible_turn(NativeAssistantTurn(question.strip(), (), disposition="clarification"))
                elif not turn.text.strip() and not turn.calls:
                    reason = "empty conversational draft"
                else:
                    echoed_request = copied_caller_reply(public_text, caller)
                    copied = (unconfirmed_repeat or echoed_request
                              or accumulated_reply(public_text, caller, previous)
                              or repeated_reply_span(public_text)
                              or any(copied_previous_reply(public_text, old_reply) for old_reply in previous_replies))
                    review_required = (copied or intent == "uncertain" or attempt > 0
                                       or (capability_review and not turn.calls and intent != "repeat")
                                       or (bool(turn.calls) and bool(recent_room_speech)))
                    accepted = not review_required
                    if not accepted:
                        # The completed-task reviewer may accept, replace or
                        # reject this reply. Render privately during review,
                        # retaining only PCM for the approved final text.
                        if (continued_task and not copied and not turn.calls and prepare_private_speech is not None):
                            prepare_private_speech(public_text)
                        draft = {"speech": public_text, "actions": [call.as_message_call() for call in turn.calls]}
                        audio_review = callable(classify_audio) and (not caller or (text_intent == "ignore" and intent != "ignore"))
                        review = assess(draft, acoustic=audio_review)
                        if cancel.is_set():
                            return None
                        if (review == "ignore" and not continued_task and not audio_review and intent in {"respond", "repeat", "uncertain"}
                                and callable(classify_audio)):
                            review = assess(draft, acoustic=True)
                        if review == "ignore" and not continued_task and can_suppress():
                            return NativeAssistantTurn("", (), disposition="ignored")
                        if review == "clarify" and clarification and not copied_caller_reply(clarification, caller):
                            # The review model selected a concrete question about
                            # the unresolved request. Let the operator resolve it
                            # through normal conversation rather than retrying a
                            # materially ambiguous action without new evidence.
                            try:
                                return validate_visible_turn(NativeAssistantTurn(clarification, (), disposition="clarification"))
                            except NativeAssistantFormatError:
                                pass
                        if review == "repair" and reviewed_replacement and not copied_caller_reply(reviewed_replacement, caller):
                            try:
                                return validate_visible_turn(replace(turn, text=reviewed_replacement))
                            except NativeAssistantFormatError:
                                pass
                        if review == "accept_verified" and not copied:
                            return turn
                        accepted = review == "accept" and (
                            not echoed_request or continued_task or bool(turn.calls) or intent == "repeat")
                    if accepted:
                        final = finish_speech(turn, intent)
                        if final is not None:
                            return final
                        reason = "the entire draft lacked substantive conversational content"
                    else:
                        reason = ("copied conversational draft" if copied else
                                  "response did not establish completion using available capabilities"
                                  if capability_review and not turn.calls else "unresolved conversational intent")
            if discard_private_speech is not None:
                discard_private_speech()
            logger.warning("Native conversation retry %d: %s", attempt + 1, reason)
            if attempt == 2:
                raise NativeAssistantFormatError(reason)
            repair = ("" if reason == "native silence lacked evidence that speech was addressed elsewhere" else
                      "Answer the admitted caller in ordinary speech or with the necessary device tools. "
                      "Do not use a conversation disposition control for this answer."
                      if unavailable_disposition else
                      "Give an ordinary conversational answer once as final speech, or make an actual tool call if work is needed."
                      if premature_update else
                      "The last proposal repeated an unchanged tool call whose receipt called for a different approach. "
                      "Inspect the specific error and any suggested alternatives in the receipt. Select a materially "
                      "different action supported by what you already observed. A guessed input is not evidence. "
                      "If one path is blocked, continue other requested work that is still possible."
                      if repeated_failures else
                      "Respond to the caller's actual subject in your own voice. Finish the thought and leave a pause. "
                      "Your previous reply contained unrelated commentary, unsupported claims or a service invitation. "
                      "Give a substantive answer from the current evidence and your selected personality."
                      if reason == "the entire draft lacked substantive conversational content" else
                      "Reconsider the latest request against your actual tool interfaces and current receipts. "
                      "Use any permitted method that can advance the request. Investigate uncertainty or a failed attempt, "
                      "and give final speech when you have a supported answer or a specific unresolved blocker."
                      if reason == "response did not establish completion using available capabilities" else COPY_REPAIR)
            if continued_task and attempt and repeated_failures:
                offered = {tool["function"]["name"] for tool in tools} - repeated_failures.keys()
                for name, failure in repeated_failures.items():
                    alternatives = failure.get("alternative_tools")
                    if (failure["retry_mode"] == "change_capability" and isinstance(alternatives, list)
                            and any(isinstance(other, str) and other in offered for other in alternatives)):
                        withheld_tools.add(name)
                if withheld_tools:
                    tools = [tool for tool in tools if tool["function"]["name"] not in withheld_tools]
                    repair += (" The repeated capability is temporarily unavailable for this draft. "
                               "Use the remaining tools to advance the request, or report what is still unresolved.")
            prompt, index = _with_system_notice(history, audio_index, guidance + "\n" + repair)
        return None

    def _complete_with_speech_prefix(
        self, history, media, definitions, audio_index, max_new_tokens, cancel, language, release, resources, speech_text,
        trace_decode, *, complete_turn=None, prepare_before_commit=False, activity_observer=None, private_only=False,
        on_private_prefix=None, alternative_turn=None,
    ):
        prepare_before_commit = prepare_before_commit or private_only
        prefix = Future()
        updates = SimpleQueue() if not private_only and getattr(self.backplane, "incremental_acoustic_speech", False) else None
        approval = (Future() if prepare_before_commit and not private_only
                    and getattr(self.backplane, "private_acoustic_prefix_approval", False) else None)

        def publish_text(text):
            if not prefix.done():
                prefix.set_result(text)
            elif updates is not None:
                updates.put(speech_text(text))

        def approve_text():
            if not approval.done():
                approval.set_result(True)

        options = {"on_speech_approved": approve_text} if approval is not None else {}
        if private_only and complete_turn is not None and getattr(self.backplane, "private_acoustic_prefix_approval", False):
            # Some direct decoders use this callback to permit speculative
            # synthesis of a tool opening. Public delivery remains fenced here.
            options["on_speech_approved"] = lambda: None
        if private_only and complete_turn is not None and getattr(self.backplane, "deferred_reference_review", False):
            options["defer_reference_review"] = True
        if complete_turn is not None and prepare_before_commit and self.system_prefix_cache is not None and getattr(
                self.backplane, "direct_acoustic_system_prefix_cache", False):
            options["system_prefix_cache"] = self.system_prefix_cache
        executor = resources.enter_context(ThreadPoolExecutor(max_workers=2 if alternative_turn is not None else 1))
        completion = executor.submit(
            contextvars.copy_context().run, complete_turn or self._complete_turn, history, media, definitions, audio_index, max_new_tokens, cancel,
            on_speech_prefix=publish_text, trace_decode=trace_decode,
            **options,
        )
        alternative = (executor.submit(contextvars.copy_context().run, alternative_turn)
                       if alternative_turn is not None else None)
        selected_alternative = False

        def stop_pending_decode():
            if not completion.done() and not selected_alternative:
                cancel.set()

        def resolved_turn():
            nonlocal selected_alternative
            try:
                if alternative is not None:
                    wait((completion, alternative), return_when=FIRST_COMPLETED)
                    result = completion.result() if completion.done() else None
                    if result is None or result.disposition == "ignored":
                        try:
                            result = alternative.result()
                        except (NativeAssistantFormatError, ValueError, RuntimeError, OSError):
                            result = None
                        if result is not None and (result.text or result.calls):
                            selected_alternative = True
                            if activity_observer is not None:
                                activity_observer(event="public_delivery_recognized_draft", stage="initial_reply")
                            return result
                    alternative.cancel()
                return completion.result()
            except (NativeAssistantFormatError, ValueError, RuntimeError) as error:
                if not prepare_before_commit:
                    raise
                if activity_observer is not None:
                    activity_observer(event="speculative_stream_recovery", error_type=type(error).__name__)
                return None

        resources.callback(stop_pending_decode)
        pending = (prefix, completion) if alternative is None else (prefix, completion, alternative)
        wait(pending, return_when=FIRST_COMPLETED)
        preview, preparing = ACOUSTIC_PREVIEW.get()
        if alternative is not None and alternative.done() and not prefix.done():
            return resolved_turn(), None
        if cancel.is_set() or (completion.done() and not (prefix.done() and preview is not None)):
            return resolved_turn(), None
        if not prepare_before_commit and release is not None:
            if not release() or cancel.is_set():
                cancel.set()
                return None, None
            release = None
        final_text = Future()
        if prepare_before_commit:
            text = speech_text(prefix.result())
            def notify(**receipt):
                if activity_observer is not None:
                    activity_observer(event="speculative_speech_pcm", **receipt)
            if preparing:
                # Let capture continue. Only the first complete sentence is
                # retained. The full acoustic pass owns all public output.
                def record_preview(phase, **receipt):
                    preview.trace(phase)
                    if activity_observer is not None:
                        receipt.setdefault("monotonic_ns", time.monotonic_ns())
                        activity_observer(event=phase, **receipt)
                record_preview("preview_prefix")
                preview.held = _HeldSpeech(text, lambda stop: self._speech_events(
                    self.speech.continuing_frames(text, final_text, language, cancelled=stop), stop),
                    preview.cancelled, partial(record_preview, "preview_pcm"), final_text=final_text)
                return None, None
            if preview is not None and preview.held is not None and preview.held.text == text:
                held = preview.held
                final_text = held.final_text
                preview.trace("preview_matched")
                if activity_observer is not None:
                    activity_observer(event="preview_matched", monotonic_ns=time.monotonic_ns())
            else:
                if preview is not None:
                    preview.close()
                held = _HeldSpeech(text, lambda stop: self._speech_events(
                    self.speech.continuing_frames(text, final_text, language, cancelled=stop,
                                                   **({"updates": updates} if updates is not None else {})), stop), cancel, notify,
                    final_text=final_text)
            resources.callback(held.close)
            if private_only:
                if on_private_prefix is not None:
                    on_private_prefix()
                return resolved_turn(), held
            frames = resources.enter_context(closing(held.frames(poll=True)))
        else:
            frames = resources.enter_context(closing(self._speech_events(
                self.speech.continuing_frames(speech_text(prefix.result()), final_text, language, cancelled=cancel,
                                              **({"updates": updates} if updates is not None else {})), cancel,
            )))
        if release is not None and (not release() or cancel.is_set()):
            cancel.set()
            return None, None
        if approval is not None:
            # The native acoustic proposal may prepare PCM before the independent
            # evidence arrives. Hold it until both the acoustic commit and the
            # model's admission checks have succeeded.
            while not approval.done() and not completion.done() and not cancel.is_set():
                wait((approval, completion), timeout=.05, return_when=FIRST_COMPLETED)
            if not approval.done() or cancel.is_set():
                frames.close()
                turn = resolved_turn() if completion.done() and not cancel.is_set() else None
                if turn is not None and turn.calls and turn.text:
                    # A task acknowledgement can finish before the public
                    # reply is admitted. Retain its PCM until the caller
                    # validates the complete native action and spoken text.
                    return turn, held
                held.close()
                return turn, None
        released_pcm = False
        while not completion.done() and not cancel.is_set():
            try:
                frame = next(frames)
            except StopIteration:
                break
            if frame is not None:
                released_pcm |= isinstance(frame, NativeSpeechFrame) and bool(frame.pcm)
                yield frame
        turn = resolved_turn()
        if prepare_before_commit and turn is None:
            held.close()
            frames.close()
            if released_pcm and not cancel.is_set():
                yield NativeSpeechFailure("Native streamed reply ended before completing; recovering the addressed turn.",
                                         error_type="incomplete_native_stream")
            return None, None
        return turn, (final_text, frames)

    def _complete_turn(self, history, media, definitions, audio_index, max_new_tokens, cancel, *,
                       on_speech_prefix=None, trace_decode=None):
        if isinstance(self.backplane, StructuredIntelligenceBackplane):
            prefix_sent = False

            def publish_prefix(sentence):
                nonlocal prefix_sent
                prefix_sent = True
                on_speech_prefix(sentence)

            options = {"on_speech_prefix": publish_prefix} if on_speech_prefix is not None else {}
            if trace_decode is not None:
                options["trace_decode"] = trace_decode
            if self.system_prefix_cache is not None:
                options["system_prefix_cache"] = self.system_prefix_cache
            try:
                turn = self.backplane.complete_turn(
                    history, media=media, tools=definitions, audio_index=audio_index,
                    max_new_tokens=max_new_tokens, cancelled=cancel, **options,
                )
            except NativeAssistantFormatError:
                if cancel.is_set():
                    return None
                if prefix_sent:
                    raise
                repair_history, audio_index = _with_system_notice(history, audio_index, _FORMAT_REPAIR)
                if trace_decode is not None:
                    options["trace_decode"] = lambda timing: trace_decode({**timing, "format_retry": True})
                turn = self.backplane.complete_turn(
                    repair_history, media=media, tools=definitions, audio_index=audio_index,
                    max_new_tokens=max_new_tokens, cancelled=cancel, **options,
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
        yield from self._speech_events(self.speech.frames(text, language, cancelled=cancelled), cancelled)

    def _speech_events(self, source, cancelled: Event):
        try:
            with closing(source) as frames:
                for frame in frames:
                    if cancelled.is_set():
                        return
                    yield NativeSpeechFrame(frame) if frame is not None else None
        except (SophonSpeechError, ValueError) as exc:
            if not cancelled.is_set():
                yield NativeSpeechFailure(str(exc), error_type=type(exc).__name__)
