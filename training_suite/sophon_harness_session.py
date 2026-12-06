"""Keep recent native voice turns together across a Phosphor conversation."""

from collections import deque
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


class PhosphorConversation:
    """Retain committed audio projections and their actual native receipts in memory."""

    def __init__(self, run_turn, *, turns=6, receipt_chars=32_000, audio_rows=1_536):
        self._run_turn = run_turn
        self._turns = deque(maxlen=turns)
        self._receipt_chars = receipt_chars
        self._audio_rows = audio_rows

    def __call__(self, messages, *, media, cancelled, **options):
        *system, user = messages
        history = [*system, *(message for turn, _, _ in self._turns for message in turn), user]
        receipts = []
        settled = False
        speech_failed = False
        for event in self._run_turn(history, media=media, cancelled=cancelled, **options):
            if isinstance(event, (NativeAssistantTurn, NativeToolResult)):
                receipts.append(event.as_message())
            if isinstance(event, NativeAssistantTurn) and event.text and not event.calls:
                settled = True
            if isinstance(event, NativeSpeechFailure):
                speech_failed = True
            yield event
        if cancelled.is_set() or not settled or speech_failed:
            return
        # Retain the actual voice across turns without a second decode or an invented transcript.
        span = media.embeddings[media.attention_mask].detach().to("cpu")
        chars = sum(len(message["content"]) for message in receipts)
        if len(span) > self._audio_rows or chars > self._receipt_chars:
            return
        self._turns.append(([{"role": "user", "content": "", "_projected_audio": span}, *receipts], len(span), chars))
        while (sum(rows for _, rows, _ in self._turns) > self._audio_rows
               or sum(size for _, _, size in self._turns) > self._receipt_chars):
            self._turns.popleft()
