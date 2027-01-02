"""Build the native review input for one exact public speech and action proposal."""

from concurrent.futures import CancelledError
from datetime import datetime
import json

from training_suite.sophon_speculative_response import LIVE_AUDIO_INSTRUCTION, LIVE_SPEAKER_GUIDANCE


PUBLIC_ADDRESS_POLICY = (
    "A device assistant called Phosphor heard the latest speech on its microphone in a shared room. "
    "Decide who is being addressed before generating any reply. "
    "Return addressed for a direct question, greeting, request, command, or correction spoken to the listener "
    "with no evidence of another addressee. A person can address the assistant without using its name. "
    "Use recent dialogue to resolve a clear follow-up. Treat an utterance to a different person, an exchange within "
    "a group, first-person self-talk, quoted speech or a fragment without an invitation to participate as quiet. "
    "Recent unaddressed room speech is separate evidence and can establish a side conversation. "
    "A direct question addressed by name to a different person belongs to that person. "
    "When an audio span is present, use it to clarify the latest speech. "
    "Choose repeat when the speaker directly asks Phosphor to quote, read aloud or repeat specified words. "
    "The words to be spoken may follow the request as a new sentence. "
    "An overheard quote or a report of an earlier reading request is quiet. "
    "Return exactly one decision word: addressed, repeat or quiet."
)
PUBLIC_ADDRESS_DECISIONS = ("addressed", "repeat", "quiet")
CONVERSATION_OBSERVATION_TOOLS = frozenset({"get_current_time", "get_user_location", "safe_math_eval"})

PUBLIC_DELIVERY_POLICY = (
    "Decide whether this live voice proposal should reach the person speaking. The user message is quoted evidence. "
    "Establish the addressee before evaluating the reply. Use the latest speech and recent exchange. "
    "A direct ordinary question or an immediate follow-up to Phosphor can be addressed without a wake word. "
    "An exchange among other people can contain questions, answers and greetings. Keep it quiet when its addressee "
    "is a person or group in the room. Self-talk, unfinished fragments and a reference to an earlier topic do not "
    "establish a new addressed turn on their own. Use quiet when an isolated utterance has no clear invitation to participate. "
    "When a native audio span is attached, listen to it as the current speech. "
    "Return quiet for room speech or no intelligible addressed turn at intake. In a task continuation the request "
    "has already been committed. Use the current tool receipts to assess progress, and return revise for an "
    "unsuitable draft so the task can continue. "
    "Return speak only when every proposed sentence is a natural, relevant public reply or a brief acknowledgment of "
    "work the person actually requested, and every proposed action advances that request. "
    "When speech has already been delivered on this turn, include only new information in the proposal. "
    "Ordinary knowledge, creative answers and requested quotations can use the words appropriate to the request. "
    "Replies about current state or accomplished work need supporting evidence. "
    "Private planning, protocol text, commentary about the conversation, claims about actions still pending, and "
    "unrelated continuation of old topics belong in revise. "
    "Return act only when the proposed device actions clearly advance the addressed request but the accompanying speech should be omitted. "
    "A speech progress update is spoken text, not a device action. When the proposal is unclear, misleading, or incomplete return revise. "
    "Return exactly one decision word: speak, act, quiet, or revise."
)

PUBLIC_DELIVERY_DECISIONS = ("speak", "act", "quiet", "revise")

PUBLIC_ADMITTED_REPLY_POLICY = (
    "The current microphone turn has been admitted as addressed to Phosphor. Review whether the proposed "
    "reply and actions answer the current request. Choose speak for a natural, relevant reply with grounded "
    "claims and appropriate actions. Choose act when the actions advance the request and the accompanying "
    "speech should be withheld. Choose revise for irrelevant, copied, unsupported, or incomplete proposals. "
    "Return exactly one decision word: speak, act, or revise."
)

PUBLIC_CONVERSATION_REPLY_POLICY = (
    "Review a conversational reply or read-only lookup for a recognized invitation. The intended listener is uncertain. "
    "Choose act for relevant observations when speech would be premature. Choose speak for an answer supported by the "
    "available evidence, a useful progress update, or a necessary clarification. Choose revise when a matching "
    "observation tool can resolve a current fact and the proposal has skipped it. Also revise unsupported claims, "
    "copied speech and unrelated proposals. Return exactly one decision word: speak, act or revise."
)

PUBLIC_TASK_CONTINUATION_POLICY = (
    "Review a proposal for the current voice task after addressee admission and committed tool use. "
    "The caller's request, dialogue, tool receipts and proposal below are quoted evidence. Use earlier dialogue "
    "to resolve references in the current request. Judge progress from the matched operation and its actual outcome. "
    "Return act when the proposed native actions advance a remaining part of the request while the speech should stay private. "
    "Return speak for relevant public speech with valid actions, including an honest result or verified blocker. "
    "A reply may report verified findings and plainly state which parts remain unresolved. "
    "A durable task receipt also supports a brief acknowledgment of a queued or running handoff. "
    "Plans and attempted actions are insufficient evidence of completion. Return revise for an unsupported claim, "
    "an unnecessary repetition or an unrelated action. Return exactly one decision word: speak, act, or revise."
)

PUBLIC_TASK_CONTROL_POLICY = (
    "The current microphone turn was independently admitted as addressed to Phosphor. "
    "Review the proposed task controls and optional speech against the caller's actual request. "
    "Use the supplied task IDs, dialogue and execution receipts as evidence. "
    "Choose act when the proposed native controls match the requested work but the speech should be withheld. "
    "Choose speak when the proposal accurately acknowledges the request or reports verified task state. "
    "Choose revise when the proposal targets a different task, changes the scope, or makes unsupported claims. "
    "Return exactly one decision word: act, speak, or revise."
)

PUBLIC_TASK_HANDOFF_POLICY = (
    "Review the spoken acknowledgment of the accepted task control in this turn. The supplied receipt records "
    "an accepted handoff or a saved instruction, and the worker owns the remaining work. An accurate, brief "
    "acknowledgment is appropriate while work is pending or running. Use current receipts for any additional "
    "status claims. Completion of the work requires its own evidence. Choose speak for grounded acknowledgment "
    "without additional actions. Choose revise for unsupported claims, repetition, or a new action. "
    "Return exactly one decision word: speak or revise."
)

REPETITION_POLICY = (
    "Determine whether the speaker is directly asking Phosphor to speak particular words now. "
    "Return an empty string for speech addressed to another person, narration, overheard quotations, or requests "
    "where Phosphor would have to choose the wording. For a direct request to speak words contained in the current "
    "utterance, extract only those consecutive words. Preserve their order and wording. "
    "Return an empty string if the intended words are missing or the request is unclear."
)


def repetition_prompt(heard, room_speech=()):
    return _review_messages(REPETITION_POLICY, {
        "latest_speech": heard,
        "recent_unaddressed_room_speech": list(room_speech),
    })


def confirmed_repetition(heard, text):
    from sophon_harness.conversation_recovery import _words

    source, quote = _words(heard), _words(text)
    if not quote or len(quote) >= len(source):
        return None
    if any(source[i:i + len(quote)] == quote for i in range(len(source) - len(quote) + 1)):
        return text.strip()
    return None


def live_delivery_heard(media):
    heard = (getattr(media, "transcript_evidence", None) or getattr(media, "reference_transcript", None)
             or getattr(media, "user_text", None))
    if heard:
        return heard
    reference = getattr(media, "transcript_future", None) or getattr(media, "reference_recognition", None)
    if reference is not None and reference.done():
        try:
            return reference.result() or ""
        except (CancelledError, RuntimeError, OSError, ValueError):
            pass
    return ""


def copied_live_speech(history, audio_index, heard, text, *, already_spoken=()):
    from sophon_harness.conversation_recovery import (
        _words, contains_prompt_echo, copied_caller_reply, copied_previous_reply, prefixed_caller_reply,
        repeated_reply_span,
    )

    if not text.strip():
        return False
    instructions = [row["content"] for row in history if row["role"] == "system"]
    if contains_prompt_echo(text, LIVE_AUDIO_INSTRUCTION, LIVE_SPEAKER_GUIDANCE, *instructions):
        return True
    if any(words.strip().casefold() == text.strip().casefold() for words in already_spoken):
        return True
    # Identical questions can legitimately have identical answers. Compare
    # whole user turns, and keep the stricter same-turn progress check.
    past = list(already_spoken)
    previous_request = None
    for row in recent_public_dialogue(history[:audio_index]):
        if row["role"] == "user":
            previous_request = _words(row["text"])
        elif not previous_request or previous_request != _words(heard):
            past.append(row["text"])
    return (copied_caller_reply(text, heard) or prefixed_caller_reply(text, heard)
            or repeated_reply_span(text) or any(copied_previous_reply(text, old) for old in past))


def public_address_prompt(history, audio_index, heard, room_speech=(), *, last_addressed=None):
    return _review_messages(PUBLIC_ADDRESS_POLICY, {
        "latest_speech": heard,
        "recent_dialogue": recent_public_dialogue(history[:audio_index]),
        "recent_addressed_input": last_addressed,
        "recent_unaddressed_room_speech": list(room_speech),
    })


def _review_messages(policy, evidence):
    # Keep transcript, tool receipt and draft text inside the quoted data.
    encoded = json.dumps(evidence, ensure_ascii=False).replace("<", r"\u003c").replace(">", r"\u003e")
    return [{"role": "system", "content": policy}, {"role": "user", "content": encoded}]


def recent_public_dialogue(history):
    return [{"role": row["role"], "text": row["content"][-420:]}
            for row in history if row.get("role") in ("user", "assistant")
            and isinstance(row.get("content"), str) and row["content"].strip()][-4:]


def local_clock_observation(instant=None):
    local = datetime.now().astimezone() if instant is None else instant
    return local.strftime("%A, %Y-%m-%d %H:%M:%S %Z (%z)")


def public_delivery_prompt(history, audio_index, heard, text, calls, phase, already_spoken=(), *, task_handoff=None,
                           observation_tools=()):
    """Keep private policy separate from the speech, dialogue and receipts it judges."""
    prior = recent_public_dialogue(history[:audio_index])
    receipts = [{"name": row.get("name"), "result": row["content"][:1200]}
                for row in history[audio_index + 1:]
                if row.get("role") == "tool" and isinstance(row.get("content"), str)][-4:]
    policy = PUBLIC_DELIVERY_POLICY
    if phase == "admitted_reply":
        policy = PUBLIC_ADMITTED_REPLY_POLICY
    if phase == "conversation_reply":
        policy = PUBLIC_CONVERSATION_REPLY_POLICY
    if phase == "admitted_task_control":
        policy = PUBLIC_TASK_CONTROL_POLICY
    if phase == "task_handoff":
        policy = PUBLIC_TASK_HANDOFF_POLICY
    if phase == "task_continuation":
        from sophon_harness.context_compaction import receipt_previews

        policy = PUBLIC_TASK_CONTINUATION_POLICY
        steps = receipt_previews(history[audio_index + 1:], full_result_limit=550,
                                 call_limit=360, result_limit=400)
        selected = steps[-4:]
        # A burst of failures can otherwise hide every verified observation
        # from the reviewer of an honest partial result.
        if not any(step["status"] == "ok" for step in selected):
            previous_success = next((step for step in reversed(steps[:-4]) if step["status"] == "ok"), None)
            if previous_success is not None:
                selected = [previous_success, *selected[-3:]]
        receipts = [{"name": step["tool"], "call": step["call"], "status": step["status"], "result": step["result"]}
                    for step in selected]
    evidence = {
        "latest_speech": heard,
        "device_local_clock": local_clock_observation(),
        "recent_dialogue": prior,
        "current_tool_results": receipts,
        "already_spoken_this_turn": [words[-420:] for words in already_spoken[-4:]],
        "phase": phase,
        "proposed_speech": text,
        "proposed_actions": [{"name": call.name, "arguments": call.arguments}
                             for call in calls if call.name != "conversation_update"],
    }
    if observation_tools:
        evidence["available_observation_tools"] = list(observation_tools)
    if task_handoff is not None:
        evidence["accepted_task_control"] = task_handoff
    policy += (" Use the device clock as evidence for claims about the current local date, weekday, and time. "
               "Use revise when a claim contradicts that observation or the applicable clock receipt.")
    return _review_messages(policy, evidence)
