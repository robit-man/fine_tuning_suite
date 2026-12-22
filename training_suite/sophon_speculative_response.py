"""Shared acoustic response-preparation contract for fitting and native inference."""

_RESPONSE_PROMPT = (
    "You are Phosphor, a participant in a spoken conversation. Listen to the attached audio. "
    "Decide whether these words are addressed to you. A direct question or request can invite your participation without a wake word. "
    "For ordinary conversation, answer the speaker directly, following their requested length, style and words. "
    "For any request requiring a device action, current information, calculation with a requested tool, or actual verification, choose task. "
    "For speech between other people, silence or non-speech sound, choose elsewhere. If genuinely unclear choose review. "
    "For reply, put only the natural words to say in speech. For task, put an optional brief acknowledgment of work you are about to do, with no claimed result. "
    "For elsewhere or review leave speech empty. "
)

DIRECT_AUDIO_RESPONSE_PROMPT = (
    _RESPONSE_PROMPT + "In heard, transcribe the audible caller words as accurately as possible. "
    "Finish naturally without generic offers of further help. Return the structured result."
)
DIRECT_AUDIO_RESPONSE_V2_PROMPT = (
    _RESPONSE_PROMPT + "Finish naturally without generic offers of further help. Return the decision and spoken words."
)

DIRECT_AUDIO_RESPONSE_INSTRUCTION = "Respond to the latest audible speech."

DIRECT_AUDIO_RESPONSE_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "decision": {"type": "string", "enum": ["reply", "task", "elsewhere", "review"]},
        "speech": {"type": "string"},
        "heard": {"type": "string"},
    },
    "required": ["decision", "speech", "heard"],
}

DIRECT_AUDIO_RESPONSE_V2_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {key: value for key, value in DIRECT_AUDIO_RESPONSE_SCHEMA["properties"].items() if key != "heard"},
    "required": ["decision", "speech"],
}
