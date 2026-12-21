"""Keep recent native voice turns together across a Phosphor conversation."""

from collections import deque
from contextlib import closing
import json

from training_suite.models.native_turn import NativeAssistantTurn
from training_suite.sophon_acoustic_session import AcousticCommitGate
from training_suite.sophon_runtime import NativeSpeechFailure, NativeToolResult


def phosphor_live_prompt(instructions: str) -> str:
    from qwen_omni_adapters.context import context_text

    return f"{context_text('prompts', 'live_call_system')}\n\n{instructions}"


def phosphor_round_prompt(messages, visible_tools, audio_index):
    """Add the shared guidance when the model discovers tools or obtains relevant evidence."""
    from sophon_harness import tools
    from sophon_harness.tool_workflows import workflow_context

    instructions = getattr(tools, "voice_tool_instructions", None)
    guidance = [instructions(visible_tools)] if instructions else []
    workflows, outcomes = workflow_context(tools.current_turn(messages, audio_index), visible_tools, set())
    guidance.extend(workflow.guidance for workflow in workflows)
    if outcomes:
        guidance.append("Observed progress for this request: " + json.dumps(outcomes, ensure_ascii=False))
    text = "\n".join(filter(None, guidance))
    if not text:
        return messages
    system, *history = messages
    return [{**system, "content": f"{system['content']}\n\n{text}"}, *history]


def _interrupted_tool_history(receipts):
    received_ids = {message["tool_call_id"] for message in receipts if message["role"] == "tool"}
    for message in receipts:
        if message["role"] == "tool":
            yield message
        else:
            calls = [call for call in message["tool_calls"] if call["id"] in received_ids]
            if calls:
                yield {**message, "content": "", "tool_calls": calls}


def _settled_tool_history(receipts):
    """Retain actual past receipts while collapsing identical failed attempts."""
    errors = {}
    for message in receipts:
        if message.get("role") != "tool":
            continue
        payload = json.loads(message["content"])
        if payload.get("status") == "error":
            errors[message["tool_call_id"]] = payload
    latest = {}
    for message in receipts:
        for call in message.get("tool_calls", ()):
            if call["id"] in errors:
                key = json.dumps([call["function"], errors[call["id"]]], sort_keys=True, ensure_ascii=False)
                latest[key] = call["id"]
    obsolete = errors.keys() - set(latest.values())
    for message in receipts:
        if message.get("role") == "tool" and message["tool_call_id"] in obsolete:
            continue
        if message.get("tool_calls"):
            calls = [call for call in message["tool_calls"] if call["id"] not in obsolete]
            if calls or message.get("content"):
                yield {**message, "tool_calls": calls}
        else:
            yield message


_INTERRUPTED_NOTE = "[Runtime: the reply to this earlier audio was interrupted.]"
_FAILED_NOTE = "[Runtime: this earlier turn ended before its final reply. Recorded tool results can establish completed effects.]"


class PhosphorConversation:
    """Retain committed multimedia projections and their actual native receipts in memory."""

    def __init__(self, run_turn, *, turns=6, receipt_chars=32_000, audio_rows=1_536, visual_rows=2_048,
                 conversation_visual=None):
        self._run_turn = run_turn
        self._turns = deque(maxlen=turns)
        self._receipt_chars = receipt_chars
        self._audio_rows = audio_rows
        self._visual_rows = visual_rows
        self._conversation_visual = conversation_visual

    def __call__(self, messages, *, media, cancelled, **options):
        *system, user = messages
        history = [*system, *self._history(), user]
        receipts = []
        settled = False
        released = False
        speech_failed = False
        completed = False
        ignored = False
        try:
            with closing(self._run_turn(history, media=media, cancelled=cancelled, **options)) as events:
                for event in events:
                    # The native runtime yields events only after the commit fence opens.
                    released = True
                    if isinstance(event, NativeAssistantTurn) and event.disposition == "ignored":
                        ignored = True
                    if isinstance(event, (NativeAssistantTurn, NativeToolResult)):
                        receipts.append(event.as_message())
                    if isinstance(event, NativeAssistantTurn) and event.text and not event.calls and event.disposition != "progress":
                        settled = True
                    if isinstance(event, NativeSpeechFailure):
                        speech_failed = True
                    yield event
            completed = True
        finally:
            gate = options.get("await_commit")
            committed = gate.committed() if isinstance(gate, AcousticCommitGate) else released
            failed = not completed or not settled or speech_failed
            tool_receipts = any(message["role"] == "tool" for message in receipts)
            if committed and not ignored and (cancelled.is_set() or not failed or tool_receipts):
                self._remember(user, media, receipts, cancelled, failed)

    def _history(self):
        for (user, *receipts), cancelled, failed, _, _, _ in self._turns:
            if cancelled.is_set() or failed:
                content = user["content"]
                text = _INTERRUPTED_NOTE if cancelled.is_set() else _FAILED_NOTE
                note = {"type": "text", "text": text}
                yield {**user, "content": [*content, note] if isinstance(content, list) else text}
                yield from _interrupted_tool_history(receipts)
            else:
                yield user
                yield from receipts

    def _remember(self, original_user, media, receipts, cancelled, failed):
        # Retain the actual voice across turns without a second decode or an invented transcript.
        span = media.embeddings[media.attention_mask].detach().to("cpu") if media is not None else None
        audio_rows = len(span) if span is not None else 0
        if not failed and not cancelled.is_set():
            receipts = list(_settled_tool_history(receipts))
        note = _FAILED_NOTE if failed and not cancelled.is_set() else _INTERRUPTED_NOTE
        chars = len(note) + sum(len(message["content"]) for message in receipts)
        if audio_rows > self._audio_rows or chars > self._receipt_chars:
            return
        user = {"role": "user", "content": ""}
        if span is not None:
            user["_projected_audio"] = span
        visual_rows = 0
        if self._conversation_visual is not None:
            feature = self._conversation_visual(original_user)
            if feature is not None and feature.row_count <= self._visual_rows:
                user["content"] = [{"type": feature.kind, "_projected_visual": feature.for_history()}]
                visual_rows = feature.row_count
        # Keep one unresolved request for a natural follow-up. Multiple canceled
        # drafts with no observed tool results must not pile up as caller-only turns.
        if self._turns and (cancelled.is_set() or failed) and not any(
                message["role"] == "tool" for message in receipts):
            prior, prior_cancelled, prior_failed, *_ = self._turns[-1]
            if (prior_cancelled.is_set() or prior_failed) and not any(
                    message["role"] == "tool" for message in prior):
                self._turns.pop()
        self._turns.append(([user, *receipts], cancelled, failed, audio_rows, chars, visual_rows))
        while (sum(rows for _, _, _, rows, _, _ in self._turns) > self._audio_rows
               or sum(size for _, _, _, _, size, _ in self._turns) > self._receipt_chars
               or sum(rows for _, _, _, _, _, rows in self._turns) > self._visual_rows):
            self._turns.popleft()
