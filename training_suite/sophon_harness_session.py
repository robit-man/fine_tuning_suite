"""Keep recent native voice turns together across a Phosphor conversation."""

from collections import deque
from contextlib import closing
import json

from training_suite.models.native_turn import NativeAssistantTurn
from training_suite.sophon_runtime import NativeSpeechFailure, NativeToolResult


def phosphor_live_prompt(instructions: str) -> str:
    from qwen_omni_adapters.context import live_call_system_prompt

    return f"{live_call_system_prompt(engaged=True)}\n\n{instructions}"


def phosphor_round_prompt(messages, visible_tools, audio_index):
    """Add the shared guidance when the model discovers tools or obtains relevant evidence."""
    from sophon_harness.tool_workflows import workflow_context
    from sophon_harness.tools import current_turn

    workflows, outcomes = workflow_context(current_turn(messages, audio_index), visible_tools, set())
    if not workflows:
        return messages
    guidance = "\n".join(workflow.guidance for workflow in workflows)
    if outcomes:
        guidance += "\nObserved progress for this request: " + json.dumps(outcomes, ensure_ascii=False)
    system, *history = messages
    return [{**system, "content": f"{system['content']}\n\n{guidance}"}, *history]


def _interrupted_tool_history(receipts):
    received_ids = {message["tool_call_id"] for message in receipts if message["role"] == "tool"}
    for message in receipts:
        if message["role"] == "tool":
            yield message
        else:
            calls = [call for call in message["tool_calls"] if call["id"] in received_ids]
            if calls:
                yield {**message, "content": "", "tool_calls": calls}


_INTERRUPTED_NOTE = "[Runtime: the reply to this earlier audio was interrupted.]"


class PhosphorConversation:
    """Retain committed audio projections and their actual native receipts in memory."""

    def __init__(self, run_turn, *, turns=6, receipt_chars=32_000, audio_rows=1_536):
        self._run_turn = run_turn
        self._turns = deque(maxlen=turns)
        self._receipt_chars = receipt_chars
        self._audio_rows = audio_rows

    def __call__(self, messages, *, media, cancelled, **options):
        *system, user = messages
        history = [*system, *self._history(), user]
        receipts = []
        settled = False
        released = False
        speech_failed = False
        completed = False
        try:
            with closing(self._run_turn(history, media=media, cancelled=cancelled, **options)) as events:
                for event in events:
                    # The native runtime yields events only after the commit fence opens.
                    released = True
                    if isinstance(event, (NativeAssistantTurn, NativeToolResult)):
                        receipts.append(event.as_message())
                    if isinstance(event, NativeAssistantTurn) and event.text and not event.calls:
                        settled = True
                    if isinstance(event, NativeSpeechFailure):
                        speech_failed = True
                    yield event
            completed = True
        finally:
            if released and (cancelled.is_set() or (completed and settled and not speech_failed)):
                self._remember(media, receipts, cancelled)

    def _history(self):
        for (user, *receipts), cancelled, _, _ in self._turns:
            if cancelled.is_set():
                yield {**user, "content": _INTERRUPTED_NOTE}
                yield from _interrupted_tool_history(receipts)
            else:
                yield user
                yield from receipts

    def _remember(self, media, receipts, cancelled):
        # Retain the actual voice across turns without a second decode or an invented transcript.
        span = media.embeddings[media.attention_mask].detach().to("cpu")
        chars = len(_INTERRUPTED_NOTE) + sum(len(message["content"]) for message in receipts)
        if len(span) > self._audio_rows or chars > self._receipt_chars:
            return
        turn = [{"role": "user", "content": "", "_projected_audio": span}, *receipts]
        self._turns.append((turn, cancelled, len(span), chars))
        while (sum(rows for _, _, rows, _ in self._turns) > self._audio_rows
               or sum(size for _, _, _, size in self._turns) > self._receipt_chars):
            self._turns.popleft()
