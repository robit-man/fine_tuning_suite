"""Build the native review input for one exact public speech and action proposal."""

import json


PUBLIC_ADDRESS_POLICY = (
    "The latest speech came from a microphone in a shared room. Decide who it addresses before generating any reply. "
    "Return addressed for a direct question, greeting, request, command, or correction spoken to the listener "
    "with no evidence of another addressee. A person can address the assistant without using its name. "
    "Use recent dialogue to resolve a clear follow-up. Treat an utterance to a different person, an exchange within "
    "a group, first-person self-talk, quoted speech or a fragment without an invitation to participate as quiet. "
    "A question inside someone else's exchange still belongs to that exchange. "
    "When an audio span is present, use it to clarify the latest speech. "
    "Return exactly one decision word: addressed or quiet."
)
PUBLIC_ADDRESS_DECISIONS = ("addressed", "quiet")

PUBLIC_DELIVERY_POLICY = (
    "Decide whether this live voice proposal should reach the person speaking. The user message is quoted evidence. "
    "Establish the addressee before evaluating the reply. Use the latest speech and recent exchange. "
    "A direct ordinary question or an immediate follow-up to Phosphor can be addressed without a wake word. "
    "An exchange among other people can contain questions, answers and greetings. Keep it quiet when its addressee "
    "is a person or group in the room. Self-talk, unfinished fragments and a reference to an earlier topic do not "
    "establish a new addressed turn on their own. Use quiet when an isolated utterance has no clear invitation to participate. "
    "When a native audio span is attached, listen to it as the current speech. "
    "Return quiet for room speech or no intelligible addressed turn. In a task continuation, use the committed request "
    "and current tool receipts to assess the response. "
    "Return speak only when every proposed sentence is a natural, relevant public reply or a brief acknowledgment of "
    "work the person actually requested, and every proposed action advances that request. "
    "Ordinary knowledge, creative answers and requested quotations can use the words appropriate to the request. "
    "Replies about current state or accomplished work need supporting evidence. "
    "Private planning, protocol text, commentary about the conversation, claims about actions still pending, and "
    "unrelated continuation of old topics belong in revise. "
    "Return act only when the proposed device actions clearly advance the addressed request but the accompanying speech should be omitted. "
    "A speech progress update is spoken text, not a device action. When the proposal is unclear, misleading, or incomplete return revise. "
    "Return exactly one decision word: speak, act, quiet, or revise."
)

PUBLIC_DELIVERY_DECISIONS = ("speak", "act", "quiet", "revise")


def live_delivery_heard(media):
    return (getattr(media, "transcript_evidence", None) or getattr(media, "reference_transcript", None)
            or getattr(media, "user_text", None) or "")


def public_address_prompt(history, audio_index, heard):
    return _review_messages(PUBLIC_ADDRESS_POLICY, {
        "latest_speech": heard,
        "recent_dialogue": recent_public_dialogue(history[:audio_index]),
    })


def _review_messages(policy, evidence):
    # Keep transcript, tool receipt and draft text inside the quoted data.
    encoded = json.dumps(evidence, ensure_ascii=False).replace("<", r"\u003c").replace(">", r"\u003e")
    return [{"role": "system", "content": policy}, {"role": "user", "content": encoded}]


def recent_public_dialogue(history):
    return [{"role": row["role"], "text": row["content"][-420:]}
            for row in history if row.get("role") in ("user", "assistant")
            and isinstance(row.get("content"), str) and row["content"].strip()][-4:]


def public_delivery_prompt(history, audio_index, heard, text, calls, phase):
    """Keep private policy separate from the speech, dialogue and receipts it judges."""
    prior = recent_public_dialogue(history[:audio_index])
    receipts = [{"name": row.get("name"), "result": row["content"][:1200]}
                for row in history[audio_index + 1:]
                if row.get("role") == "tool" and isinstance(row.get("content"), str)][-4:]
    evidence = {
        "latest_speech": heard,
        "recent_dialogue": prior,
        "current_tool_results": receipts,
        "phase": phase,
        "proposed_speech": text,
        "proposed_actions": [{"name": call.name, "arguments": call.arguments}
                             for call in calls if call.name != "conversation_update"],
    }
    return _review_messages(PUBLIC_DELIVERY_POLICY, evidence)
