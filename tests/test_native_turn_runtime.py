from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from threading import Event, current_thread
from types import SimpleNamespace

import pytest

from training_suite.models.native_turn import NativeAssistantFormatError, NativeAssistantTurn, NativeToolCall, decode_native_turn
from training_suite.sophon_acoustic_session import AcousticCommitGate
from training_suite.sophon_runtime import NativeSpeechFrame, NativeToolBudgetExhausted, NativeToolResult, NativeTurnRuntime
from training_suite.sophon_speech import SophonSpeech


def test_qwen_native_tool_blocks_are_distinct_from_speech():
    turn = decode_native_turn(
        "qwen3",
        '<think>private decision</think>Let me check.\n'
        '<tool_call>{"name":"weather","arguments":{"city":"Seattle",'
        '"note":{"text":"literal </tool_call> \\"quote\\""}}}</tool_call>\n'
        '<tool_call>{"name":"time","arguments":{}}</tool_call><|im_end|>',
    )
    assert turn.text == "Let me check."
    assert [call.name for call in turn.calls] == ["weather", "time"]
    assert turn.calls[0].arguments["note"]["text"] == 'literal </tool_call> "quote"'


def test_inkling_native_role_blocks():
    turn = decode_native_turn(
        "inkling2_loop_text",
        "<|message_model|><|content_thinking|>private<|end_message|>"
        "<|message_model|><|content_text|>Let me check.<|end_message|>"
        '<|message_model|>weather<|content_invoke_tool_json|>{"name":"weather","args":{"city":"Seattle"}}'
        "<|end_message|><|content_model_end_sampling|>",
    )
    assert turn.text == "Let me check."
    assert turn.calls[0].as_message_call()["function"] == {
        "name": "weather", "arguments": {"city": "Seattle"},
    }


@pytest.mark.parametrize("architecture,raw", [
    ("qwen3", '<tool_call>{"name":"weather","arguments":{}}'),
    ("qwen3", '<tool_call>{"name":"weather","arguments":{},"arguments":{}}</tool_call>'),
    ("qwen3", '<tool_call>{"name":"weather","arguments":{"x":NaN}}</tool_call>'),
    ("qwen3", 'Private reasoning</think>Answer.'),
    ("inkling2_loop_text", '<|message_model|><|content_text|>Unclosed'),
    ("inkling2_loop_text", '<|message_model|>other<|content_invoke_tool_json|>'
                           '{"name":"weather","args":{}}<|end_message|>'),
])
def test_incomplete_or_ambiguous_generation_does_not_become_a_tool_call(architecture, raw):
    with pytest.raises(ValueError):
        decode_native_turn(architecture, raw)


class ScriptedBackplane:
    signature = SimpleNamespace(architecture="qwen3")
    tokenizer = SimpleNamespace(decode=lambda raw, **_options: raw)

    def __init__(self, *replies: str):
        self.replies = iter(replies)
        self.prompts = []

    def pack(self, messages, media=None, *, tools=None, audio_index=None):
        self.prompts.append((deepcopy(messages), media, tools, audio_index))
        return self.prompts[-1]

    def generate(self, _packed, **_options):
        return [next(self.replies)]


_DEFINITIONS = [{
    "type": "function",
    "function": {"name": "weather", "parameters": {
        "type": "object", "additionalProperties": False, "required": ["city"],
        "properties": {"city": {"type": "string", "enum": ["Seattle"]}},
    }},
}]
_USER = [{"role": "user", "content": "What's the weather in Seattle?"}]
_CALL = '<tool_call>{"name":"weather","arguments":{"city":"Seattle"}}</tool_call><|im_end|>'


@pytest.mark.parametrize("draft_disposition", [None, "intentional_repeat"])
def test_live_retry_replaces_an_assistant_echo_with_the_current_reply(draft_disposition):
    heard = "What causes thunder?"
    old = "The garden looks lovely after the rain."
    reply = "Thunder is the sound of air expanding around lightning."
    delivered = []

    class Backplane:
        live_public_delivery_review = True
        direct_acoustic_streaming = True

        def complete_direct_acoustic_turn(self, *_args, **_options):
            return NativeAssistantTurn(old, (), disposition=draft_disposition)

        def review_live_address(self, _messages, **_options):
            return "addressed"

        def review_live_delivery(self, messages, **_options):
            import json

            delivered.append(json.loads(messages[-1]["content"])["proposed_speech"])
            return "speak"

        def complete_turn(self, messages, *, media, **_options):
            assert media is None
            assert messages[-1] == {"role": "user", "content": heard}
            return NativeAssistantTurn(reply, ())

    class Speech:
        def frames(self, text, _language, *, cancelled):
            assert text == reply
            yield b"\1\0"

        def continuing_frames(self, *_args, **_kwargs):
            pytest.fail("This native reply finishes before publishing a streaming prefix")

    history = [{"role": "user", "content": "How is the garden?"},
               {"role": "assistant", "content": old},
               {"role": "user", "content": ""}]
    events = list(NativeTurnRuntime(Backplane(), Speech()).run_committed_turn(
        history, media=SimpleNamespace(transcript_evidence=heard), conversation_disposition=True,
    ))
    assert events == [NativeAssistantTurn(reply, ()), NativeSpeechFrame(b"\1\0")]
    assert delivered == [reply]


def test_live_speech_rejects_progress_already_spoken_before_the_latest_update():
    from training_suite.sophon_public_delivery import copied_live_speech

    hearing = "Would you check how much the supplies cost?"
    earlier = "I am comparing the prices."
    latest = "I found three suppliers."
    history = [{"role": "user", "content": ""}]
    spoken = (earlier, latest)
    assert copied_live_speech(history, 0, hearing, earlier, already_spoken=spoken)
    assert not copied_live_speech(history, 0, hearing, "The lowest total is six dollars.", already_spoken=spoken)


def test_repeated_question_permits_its_own_answer_but_not_an_unrelated_recap():
    from training_suite.sophon_public_delivery import copied_live_speech

    question = "What makes a shadow longer?"
    answer = "A lower light source casts a longer shadow."
    history = [{"role": "user", "content": question}, {"role": "assistant", "content": answer},
               {"role": "user", "content": ""}]
    assert not copied_live_speech(history, 2, question, answer)
    assert copied_live_speech(history, 2, "How far away is the sun?", answer)
    assert copied_live_speech(history, 2, question, answer, already_spoken=[answer])


@pytest.mark.parametrize("extracted", ["Seven paper stars.", "Eight paper stars."])
@pytest.mark.parametrize("native_address", ["repeat", "addressed"])
def test_live_repetition_is_tied_to_the_words_actually_heard(extracted, native_address):
    heard = "Please repeat these words: seven paper stars."
    draft = "An unrelated reply."

    class Backplane:
        live_public_delivery_review = True
        direct_acoustic_streaming = True

        def complete_direct_acoustic_turn(self, *_args, **_options):
            return NativeAssistantTurn(draft, ())

        def review_live_address(self, _messages, **_options):
            return native_address

        def extract_live_repetition(self, _messages, **_options):
            if native_address != "repeat":
                pytest.fail("A generic address decision cannot authorize copying part of room speech")
            return extracted

        def review_live_delivery(self, _messages, **_options):
            return "quiet"

    class Speech:
        def frames(self, text, _language, *, cancelled):
            assert text == "Seven paper stars."
            yield b"\1\0"

        def continuing_frames(self, *_args, **_kwargs):
            pytest.fail("This native reply has no streaming prefix")

    addressee = SimpleNamespace(threshold=0.2, score=lambda *_: 0.01)
    events = list(NativeTurnRuntime(Backplane(), Speech(), addressee=addressee).run_committed_turn(
        [{"role": "user", "content": ""}],
        media=SimpleNamespace(transcript_evidence=heard), conversation_disposition=True,
    ))
    if native_address == "repeat" and extracted.startswith("Seven"):
        assert events == [NativeAssistantTurn(extracted, (), disposition="intentional_repeat"),
                          NativeSpeechFrame(b"\1\0")]
    else:
        assert events == [NativeAssistantTurn("", (), disposition="ignored")]


@pytest.mark.parametrize("native,quotation,expected", [
    ("addressed", 0.98, "repeat"), ("addressed", 0.03, "quiet"),
    ("repeat", 0.03, "quiet"), ("quiet", 0.98, "quiet"),
])
def test_independent_literal_intent_requires_address_and_quotation(native, quotation, expected):
    class Backplane:
        def review_live_address(self, *_args, **_kwargs):
            return native

    request = "Could you read this back to me? Each leaf is different."
    model = SimpleNamespace(threshold=0.2, score=lambda *_: 0.01,
                            quotation=SimpleNamespace(threshold=0.9, score=lambda *_: quotation))
    runtime = NativeTurnRuntime(Backplane(), addressee=model)
    media = SimpleNamespace(transcript_evidence=request)
    assert runtime._review_live_address([{"role": "user", "content": ""}], media, 0, Event(), None) == expected


@pytest.mark.parametrize("extraction", ["", "The wrong words.", None])
def test_failed_literal_extraction_cannot_release_draft_or_tool(extraction):
    class Backplane:
        live_public_delivery_review = True
        direct_acoustic_streaming = True

        def complete_direct_acoustic_turn(self, *_args, **_options):
            return NativeAssistantTurn("I will check that now.", (NativeToolCall("one", "lookup", {}),))

        def review_live_address(self, *_args, **_options):
            return "repeat"

        def extract_live_repetition(self, *_args, **_options):
            if extraction is None:
                raise RuntimeError("Extraction failed")
            return extraction

        def review_live_delivery(self, *_args, **_options):
            pytest.fail("An unrelated draft reached delivery review")

    class Speech:
        def frames(self, *_args, **_options):
            pytest.fail("An unrelated draft reached public speech")

        def continuing_frames(self, *_args, **_options):
            pytest.fail("The direct draft did not prepare a prefix")

    events = list(NativeTurnRuntime(Backplane(), Speech()).run_committed_turn(
        [{"role": "user", "content": ""}], media=SimpleNamespace(transcript_evidence="Read this aloud. A white sail."),
        tools=_DEFINITIONS, dispatch=lambda *_: pytest.fail("An unrelated tool was dispatched"),
        conversation_disposition=True,
    ))
    assert events == [NativeAssistantTurn("", (), disposition="ignored")]


def test_learned_admission_waits_for_recognition_from_the_final_turn():
    class PendingReference:
        def done(self):
            return False

        def result(self, *, timeout):
            assert timeout >= 3
            raise TimeoutError()

    class Backplane:
        def review_live_address(self, *_args, **_options):
            pytest.fail("An unfinished recognizer cannot authorize public speech through acoustic fallback")

    class Addressee:
        def score(self, *_args):
            pytest.fail("No current words were recognized")

    runtime = NativeTurnRuntime(Backplane(), addressee=Addressee())
    history = [{"role": "user", "content": ""}]
    media = SimpleNamespace(transcript_future=PendingReference())
    result = runtime._review_live_address(history, media, 0, Event(), None)
    assert result == "unavailable"


def test_late_recognition_reopens_silence_and_keeps_admission_through_delivery():
    import json

    heard = "How many sides does a hexagon have?"
    first_review = Event()
    assessments = []
    private_draft = "A hexagon has five sides."
    reply = "A hexagon has six sides."

    class Recognizer:
        def done(self):
            return False

        def result(self, *, timeout):
            return ""

    class Backplane:
        live_public_delivery_review = True
        direct_acoustic_streaming = True

        def review_live_address(self, messages, **_options):
            latest = json.loads(messages[-1]["content"])["latest_speech"]
            assessments.append(latest)
            first_review.set()
            return "addressed" if latest == heard else "quiet"

        def complete_direct_acoustic_turn(self, _history, media, *_args, **_options):
            assert first_review.wait(2)
            media.transcript_evidence = heard
            return NativeAssistantTurn(private_draft, ())

        def complete_admitted_live_text(self, _history, reference, *_args):
            assert reference == heard
            return NativeAssistantTurn(reply, ())

        def complete_turn(self, *_args, **_options):
            pytest.fail("The admitted text path can supply the revision")

        def review_live_delivery(self, messages, **_options):
            evidence = json.loads(messages[-1]["content"])
            assert evidence["phase"] == "admitted_reply"
            return "quiet" if evidence["proposed_speech"] == private_draft else "speak"

    class Speech:
        def frames(self, text, _language, *, cancelled):
            yield b"\1\0" if text == reply else b"\2\0"

        def continuing_frames(self, *_args, **_options):
            pytest.fail("The direct draft has no streaming prefix")

    events = list(NativeTurnRuntime(Backplane(), Speech()).run_committed_turn(
        [{"role": "user", "content": ""}], media=SimpleNamespace(transcript_future=Recognizer()),
        conversation_disposition=True,
    ))
    assert assessments == ["", heard]
    assert events == [NativeAssistantTurn(reply, ()), NativeSpeechFrame(b"\1\0")]


def test_recent_room_exchange_keeps_native_preparation_private_until_reviewed():
    import json
    from time import monotonic

    room = "I can ask them tomorrow."
    heard = "Could you check it now?"
    prepared = Event()

    class Backplane:
        live_public_delivery_review = True
        direct_acoustic_streaming = True

        def complete_direct_acoustic_turn(self, *_args, **_options):
            prepared.set()
            return NativeAssistantTurn("I will take a look.", ())

        def review_live_address(self, messages, **_options):
            evidence = json.loads(messages[-1]["content"])
            assert evidence["latest_speech"] == heard
            assert evidence["recent_unaddressed_room_speech"] == [room]
            return "quiet"

    class Addressee:
        threshold = 0.08

        def score(self, *_args):
            return 0.99

    class Speech:
        def frames(self, *_args, **_options):
            pytest.fail("A room exchange may not release public speech")

        continuing_frames = frames

    runtime = NativeTurnRuntime(Backplane(), Speech(), addressee=Addressee())
    runtime._recent_room_speech.append((monotonic(), room))
    result = list(runtime.run_committed_turn(
        [{"role": "user", "content": ""}],
        media=SimpleNamespace(transcript_evidence=heard), conversation_disposition=True,
    ))
    assert prepared.is_set()
    assert result == [NativeAssistantTurn("", (), disposition="ignored")]


def test_only_confirmed_room_speech_informs_the_next_live_admission():
    import json

    ambiguous = "The door was open earlier."
    room = "Morgan, check the other door."
    caller = "Phosphor, how do I adjust this hinge?"
    reply = "Which kind of hinge is it?"
    reviews = []

    class Backplane:
        live_public_delivery_review = True
        direct_acoustic_streaming = True

        def complete_direct_acoustic_turn(self, *_args, **_options):
            return NativeAssistantTurn(reply, ())

        def review_live_address(self, messages, **_options):
            evidence = json.loads(messages[-1]["content"])
            heard = evidence["latest_speech"]
            reviews.append(evidence["recent_unaddressed_room_speech"])
            return {ambiguous: "quiet", room: "elsewhere", caller: "addressed"}[heard]

        def review_live_delivery(self, *_args, **_options):
            return "speak"

    class Speech:
        def frames(self, text, *_args, **_options):
            assert text == reply
            yield b"\1\0"

        def continuing_frames(self, *_args, **_options):
            pytest.fail("This reply has no speculative speech prefix")

    runtime = NativeTurnRuntime(Backplane(), Speech())
    history = [{"role": "user", "content": ""}]
    for heard in (ambiguous, room):
        assert list(runtime.run_committed_turn(history, media=SimpleNamespace(transcript_evidence=heard),
                                               conversation_disposition=True)) == [
            NativeAssistantTurn("", (), disposition="ignored"),
        ]
    assert list(runtime.run_committed_turn(history, media=SimpleNamespace(transcript_evidence=caller),
                                           conversation_disposition=True)) == [
        NativeAssistantTurn(reply, ()), NativeSpeechFrame(b"\1\0"),
    ]
    assert reviews == [[], [], [room]]


@pytest.mark.parametrize("tries_tool", [False, True])
def test_followup_after_failed_delivery_uses_admitted_context_without_tool_authority(tries_tool):
    import json

    first = "Can you tell me how the new keyboard works?"
    followup = "Are we still talking?"
    unsupported = "I already set it up."
    reply = "Yes, I'm here. What would you like to know about the keyboard?"
    call = NativeToolCall("unexpected", "weather", {"city": "Seattle"})

    class Backplane:
        live_public_delivery_review = True
        direct_acoustic_streaming = True

        def complete_direct_acoustic_turn(self, *_args, **_options):
            return NativeAssistantTurn(unsupported, ())

        def complete_turn(self, *_args, **_options):
            return NativeAssistantTurn(unsupported, ())

        def review_live_address(self, messages, **_options):
            evidence = json.loads(messages[-1]["content"])
            if evidence["latest_speech"] == first:
                return "addressed"
            assert evidence["recent_addressed_input"] == first
            assert evidence["recent_unaddressed_room_speech"] == []
            return "conversation"

        def complete_live_conversation(self, _history, heard, tools, *_args):
            assert heard == followup and tools == []
            return NativeAssistantTurn(reply, (call,) if tries_tool else ())

        def review_live_delivery(self, messages, **_options):
            evidence = json.loads(messages[-1]["content"])
            if evidence["phase"] == "conversation_reply":
                assert evidence["proposed_speech"] == reply and evidence["proposed_actions"] == []
                return "speak"
            assert evidence["phase"] == "admitted_reply"
            return "revise"

    class Speech:
        def frames(self, text, *_args, **_options):
            assert text != unsupported
            yield b"\1\0"

        def continuing_frames(self, *_args, **_options):
            pytest.fail("This turn has no spoken prefix")

    runtime = NativeTurnRuntime(Backplane(), Speech())

    def run(heard):
        return list(runtime.run_committed_turn(
            [{"role": "user", "content": ""}], media=SimpleNamespace(transcript_evidence=heard),
            tools=_DEFINITIONS, dispatch=lambda *_: pytest.fail("No action on a speech-only invitation"),
            conversation_disposition=True,
        ))

    clarification, frame = run(first)
    assert clarification.disposition == "clarification" and frame == NativeSpeechFrame(b"\1\0")
    assert run(followup) == ([NativeAssistantTurn("", (), disposition="ignored")] if tries_tool else [
        NativeAssistantTurn(reply, ()), NativeSpeechFrame(b"\1\0"),
    ])


def test_live_admission_uses_recognition_while_the_native_draft_is_pending():
    from concurrent.futures import Future

    hearing = "Which shelf is closer?"
    reply = "The lower shelf is closer."
    reviewing = Event()

    class Backplane:
        live_public_delivery_review = True
        direct_acoustic_streaming = True

        def begin_live_recognition(self, media, _cancel):
            assert media.reference_recognition is None
            media.reference_recognition = Future()

        def complete_direct_acoustic_turn(self, _history, media, *_args, **_options):
            media.reference_recognition.set_result(hearing)
            assert reviewing.wait(1), "Admission waited for the native draft"
            return NativeAssistantTurn(reply, ())

        def review_live_address(self, _messages, *, heard, **_options):
            assert heard == hearing
            reviewing.set()
            return "addressed"

        def review_live_delivery(self, *_args, **_options):
            return "speak"

    class Speech:
        def frames(self, text, *_args, **_options):
            assert text == reply
            yield bytes((1, 0))

        def continuing_frames(self, *_args, **_options):
            pytest.fail("This turn has no spoken prefix")

    events = list(NativeTurnRuntime(Backplane(), Speech()).run_committed_turn(
        [{"role": "user", "content": ""}], media=SimpleNamespace(reference_recognition=None),
        conversation_disposition=True,
    ))
    assert events == [NativeAssistantTurn(reply, ()), NativeSpeechFrame(bytes((1, 0)))]


def test_recognized_turn_under_pressure_retains_tools_without_drafting_audio():
    from concurrent.futures import Future

    hearing = "What's the weather in Seattle?"
    reply = "It is clear in Seattle."
    call = NativeToolCall("under-pressure", "weather", {"city": "Seattle"})
    dispatched = []

    class Backplane:
        live_public_delivery_review = True
        direct_acoustic_streaming = True

        def prefer_recognized_live_turn(self, _media):
            return True

        def begin_live_recognition(self, media, _cancel):
            media.reference_recognition = Future()
            media.reference_recognition.set_result(hearing)

        def complete_direct_acoustic_turn(self, *_args, **_options):
            pytest.fail("A constrained recognized turn must not draft the same audio")

        def complete_admitted_live_text(self, _history, heard, tools, *_args):
            assert heard == hearing and tools == _DEFINITIONS
            return NativeAssistantTurn("", (call,))

        def complete_turn(self, history, **_options):
            assert history[-1]["role"] == "tool"
            return NativeAssistantTurn(reply, ())

        def review_live_address(self, _messages, *, heard, **_options):
            assert heard == hearing
            return "addressed"

        def review_live_delivery(self, *_args, **_options):
            return "speak"

    class Speech:
        def frames(self, text, *_args, **_options):
            assert text == reply
            yield bytes((1, 0))

    def dispatch(proposal, _cancelled):
        dispatched.append(proposal)
        return NativeToolResult(proposal, "ok", {"forecast": "clear"})

    events = list(NativeTurnRuntime(Backplane(), Speech(), speak_tool_prefaces=False).run_committed_turn(
        [{"role": "user", "content": ""}], media=SimpleNamespace(reference_recognition=None),
        tools=_DEFINITIONS, dispatch=dispatch, conversation_disposition=True,
    ))
    assert dispatched == [call]
    assert events[-2:] == [NativeAssistantTurn(reply, ()), NativeSpeechFrame(bytes((1, 0)))]


def test_conversational_invitation_uses_available_observations_and_preserves_scope():
    import json

    hearing = "What city is this device in?"
    reply = "The network location is approximately in Salem, Oregon."
    location = NativeToolCall("location", "get_user_location", {})
    location_tool = {"type": "function", "function": {
        "name": location.name, "description": "Read approximate device location evidence.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
    }}
    readings = []

    class Backplane:
        live_public_delivery_review = True
        direct_acoustic_streaming = True

        def complete_direct_acoustic_turn(self, *_args, **_options):
            return NativeAssistantTurn("", (), disposition="ignored")

        def review_live_address(self, _messages, **_options):
            return "conversation"

        def complete_live_conversation(self, _messages, words, tools, *_args):
            assert words == hearing and tools == [location_tool]
            return NativeAssistantTurn("", (location,))

        def complete_turn(self, messages, *, tools, **_options):
            assert tools == [location_tool]
            assert messages[-1]["role"] == "tool" and "Salem" in messages[-1]["content"]
            return NativeAssistantTurn(reply, ())

        def review_live_delivery(self, messages, **_options):
            packet = json.loads(messages[-1]["content"])
            assert packet["phase"] == "conversation_reply"
            assert packet["available_observation_tools"] == [location.name]
            if packet["proposed_actions"]:
                assert packet["proposed_actions"] == [{"name": location.name, "arguments": {}}]
                return "act"
            assert "Salem" in packet["current_tool_results"][0]["result"]
            return "speak"

    class Speech:
        def frames(self, text, *_args, **_options):
            assert text == reply
            yield b"\1\0"

    def dispatch(call, _cancel):
        readings.append(call)
        return NativeToolResult(call, "ok", {"available": True, "city": "Salem", "region": "Oregon"})

    events = list(NativeTurnRuntime(Backplane(), Speech(), speak_tool_prefaces=False).run_committed_turn(
        [{"role": "user", "content": ""}], media=SimpleNamespace(transcript_evidence=hearing),
        tools=[*_DEFINITIONS, location_tool], dispatch=dispatch, conversation_disposition=True,
    ))
    assert readings == [location]
    assert events[-2:] == [NativeAssistantTurn(reply, ()), NativeSpeechFrame(b"\1\0")]


def test_task_delivery_review_keeps_current_success_before_a_run_of_failures():
    observed = []

    class Backplane:
        def review_live_delivery(self, messages, **_options):
            observed.extend(json.loads(messages[-1]["content"])["current_tool_results"])
            return "speak"

    def receipt(name, status, data):
        content = json.dumps({"status": status, "data": data})
        return {"role": "tool", "name": name, "tool_call_id": name, "content": content}

    heard = "Check the listener count and recent errors."
    history = [receipt("old", "ok", {"listeners": 10}), {"role": "user", "content": heard},
               receipt("listeners", "ok", {"listeners": 3})]
    history.extend(receipt(f"logs-{attempt}", "error", {"error": "deadline"}) for attempt in range(5))
    runtime = NativeTurnRuntime(Backplane())
    result = runtime._review_live_delivery(history, SimpleNamespace(user_text=heard), 1,
                                           "Three listeners. The log check timed out.", (),
                                           "task_continuation", Event(), None)

    assert result == "speak"
    assert [item["name"] for item in observed] == ["listeners", "logs-2", "logs-3", "logs-4"]
    assert observed[0]["result"] == {"listeners": 3}


@pytest.mark.parametrize("verdict", ["act", "quiet", "unaddressed", "defer"])
def test_tool_opening_is_reviewed_separately_from_its_native_effect(verdict):
    pytest.importorskip("referencing")
    call = NativeToolCall("weather-1", "weather", {"city": "Seattle"})
    opening = "The printer order is approved."
    final = "It is clear in Seattle."
    dispatched, synthesized, drafts = [], [], []

    class Backplane:
        direct_acoustic_streaming = True
        live_public_delivery_review = True

        def complete_direct_acoustic_turn(self, _history, _media, *_args, on_speech_prefix, **_options):
            on_speech_prefix(opening)
            return NativeAssistantTurn(opening, (call,))

        def complete_turn(self, _history, **_options):
            return NativeAssistantTurn(final, ())

        def review_live_address(self, _messages, **_options):
            return "quiet" if verdict == "unaddressed" else "addressed"

        def review_live_delivery(self, messages, **_options):
            import json

            packet = json.loads(messages[-1]["content"])
            drafts.append(packet)
            if packet["phase"] == "admitted_reply":
                return "speak" if verdict == "defer" else verdict
            assert packet["current_tool_results"][0]["name"] == "weather"
            return "speak"

    class Speech:
        def continuing_frames(self, text, _complete, _language, *, cancelled):
            synthesized.append(("private", text))
            yield b"\1\0"

        def frames(self, text, _language, *, cancelled):
            synthesized.append(("whole", text))
            yield b"\2\0" if text == final else b"\3\0"

    def dispatch(proposed, _cancel):
        dispatched.append(proposed)
        return NativeToolResult(proposed, "ok", {"forecast": "clear"})

    output = list(NativeTurnRuntime(Backplane(), Speech(), speak_tool_prefaces=verdict != "defer").run_committed_turn(
        _USER, media=SimpleNamespace(transcript_evidence=_USER[0]["content"]),
        tools=_DEFINITIONS, dispatch=dispatch, conversation_disposition=True,
    ))
    assert NativeSpeechFrame(b"\1\0") not in output
    if verdict == "unaddressed":
        assert drafts == []
    else:
        assert drafts[0]["proposed_speech"] == ("" if verdict == "defer" else opening)
        assert drafts[0]["proposed_actions"] == [{"name": "weather", "arguments": {"city": "Seattle"}}]
    if verdict in {"act", "defer"}:
        assert dispatched == [call]
        assert NativeAssistantTurn("", (call,)) in output
        assert NativeAssistantTurn(final, ()) in output
        assert NativeSpeechFrame(b"\2\0") in output
    elif verdict == "unaddressed":
        assert dispatched == []
        assert output == [NativeAssistantTurn("", (), disposition="ignored")]
    else:
        assert dispatched == []
        clarification, frame = output
        assert clarification.disposition == "clarification" and not clarification.calls
        assert clarification.text != opening
        assert frame == NativeSpeechFrame(b"\3\0")


def test_native_format_retry_keeps_the_original_request_and_only_releases_repaired_output():
    attempts, timeline = [], []
    media = object()
    history = [{"role": "system", "content": "Help the caller."}, *_USER]
    final = NativeAssistantTurn("The weather report is unavailable.", ())

    class Backplane:
        supports_decode_timing = True

        def complete_turn(self, messages, **options):
            attempts.append((messages, options))
            options["trace_decode"]({"generated_tokens": 8})
            if len(attempts) == 1:
                raise NativeAssistantFormatError("bad native block")
            return final

    runtime = NativeTurnRuntime(Backplane(), object())
    replies = list(runtime.run_committed_turn(
        history, media=media, speak=False,
        tools=_DEFINITIONS, dispatch=lambda *_: pytest.fail("malformed output must never dispatch"),
        await_commit=AcousticCommitGate(lambda: True, lambda: True, lambda _, timing: timeline.append(timing)),
    ))
    assert replies == [final]
    assert len(attempts) == 2
    assert all(options["media"] is media for _, options in attempts)
    assert all(options["tools"] == _DEFINITIONS and options["audio_index"] == 1 for _, options in attempts)
    assert attempts[1][0][1:] == history[1:]
    assert attempts[1][0][0]["content"].startswith(history[0]["content"])
    assert "native response format" in attempts[1][0][0]["content"]
    assert history[0]["content"] == "Help the caller."
    assert timeline == [{"generated_tokens": 8}, {"generated_tokens": 8, "format_retry": True}]


@pytest.mark.parametrize("already_spoke", [False, True])
def test_native_format_retry_respects_cancellation_and_committed_prefix(already_spoke):
    cancel, attempts, prefixes = Event(), [], []

    class Backplane:
        def complete_turn(self, _messages, *, on_speech_prefix, **_options):
            attempts.append(True)
            if already_spoke:
                on_speech_prefix("A valid first sentence.")
            else:
                cancel.set()
            raise NativeAssistantFormatError("bad final block")

    runtime = NativeTurnRuntime(Backplane(), object())
    if already_spoke:
        with pytest.raises(NativeAssistantFormatError):
            runtime._complete_turn(_USER, None, [], None, 64, cancel, on_speech_prefix=prefixes.append)
        assert prefixes == ["A valid first sentence."]
    else:
        assert runtime._complete_turn(_USER, None, [], None, 64, cancel, on_speech_prefix=prefixes.append) is None
    assert attempts == [True]


@pytest.mark.parametrize("progressive", [False, True])
def test_final_speech_policy_keeps_tool_prefaces_private(progressive):
    pytest.importorskip("referencing")
    call = NativeToolCall("weather-1", "weather", {"city": "Seattle"})
    drafts = "I have no weather report."
    spoken = []

    class Backplane:
        supports_speech_prefix = True

        def complete_turn(self, messages, *, on_speech_prefix=None, **_options):
            assert on_speech_prefix is None
            if messages[-1]["role"] == "tool":
                assert messages[-2] == NativeAssistantTurn(drafts, (call,)).as_message()
                assert messages[-1]["tool_call_id"] == call.id
                return NativeAssistantTurn("It is seventeen degrees.", ())
            return NativeAssistantTurn(drafts, (call,))

    class Speech:
        def frames(self, text, _language, *, cancelled):
            spoken.append(text)
            yield b"\0\1"

        def continuing_frames(self, *_args, **_kwargs):
            pytest.fail("the decoder can still emit a tool call in this round")

    runtime = NativeTurnRuntime(Backplane(), Speech(), progressive_speech=progressive, speak_tool_prefaces=False)
    events = list(runtime.run_committed_turn(
        _USER, tools=_DEFINITIONS, dispatch=lambda call, _: NativeToolResult(call, "ok", {"degrees": 17}),
    ))
    assert events == [NativeAssistantTurn("", (call,)), NativeToolResult(call, "ok", {"degrees": 17}),
                      NativeAssistantTurn("It is seventeen degrees.", ()), NativeSpeechFrame(b"\0\1")]
    assert spoken == ["It is seventeen degrees."]


@pytest.mark.parametrize("receipt_status,spoken", [("ok", "The answer is four hundred eight."),
                                                  ("error", "The answer is 408.")])
def test_verified_integer_is_spoken_without_changing_native_results(receipt_status, spoken):
    pytest.importorskip("torch")
    pytest.importorskip("referencing")

    class Speech(SophonSpeech):
        def frames(self, text, language, *, cancelled):
            self.last_spoken = text
            yield b"\0\1"

    call = '<tool_call>{"name":"safe_math_eval","arguments":{"expression":"17*24"}}</tool_call><|im_end|>'
    model = ScriptedBackplane(call, "The answer is 408.<|im_end|>", "Read item 408.<|im_end|>")
    worker = Speech("ws://127.0.0.1:8120/tts")
    runtime = NativeTurnRuntime(model, worker)
    schema = {"type": "function", "function": {"name": "safe_math_eval", "parameters": {"type": "object"}}}
    messages = [{"role": "user", "content": "Calculate seventeen times twenty-four."}]
    events = list(runtime.run_committed_turn(
        messages, tools=[schema], dispatch=lambda call, _: NativeToolResult(call, receipt_status, {"result": 408}),
    ))
    assert any(isinstance(event, NativeToolResult) and event.data["result"] == 408 for event in events)
    assert any(isinstance(event, NativeAssistantTurn) and event.text == "The answer is 408." for event in events)
    assert worker.last_spoken == spoken
    list(runtime.run_committed_turn([{"role": "user", "content": "Read the item number."}]))
    assert worker.last_spoken == "Read item 408."


def test_discovered_schema_validates_retries_before_dispatch():
    pytest.importorskip("torch")
    pytest.importorskip("referencing")
    gateway = {"type": "function", "function": {"name": "tool_search", "parameters": {"type": "object"}}}
    dispatches = []

    def select(definitions, history, _audio_index):
        return definitions if any(message.get("name") == "tool_search" for message in history) else [gateway]

    def dispatch(call, _cancelled):
        dispatches.append(call.name)
        return NativeToolResult(call, "ok", {})

    model = ScriptedBackplane(
        _CALL,
        '<tool_call>{"name":"tool_search","arguments":{}}</tool_call><|im_end|>',
        _CALL.replace("Seattle", "Salem"), _CALL, "Done.<|im_end|>",
    )
    events = list(NativeTurnRuntime(model).run_committed_turn(
        _USER, tools=[gateway, *_DEFINITIONS], select_tools=select, dispatch=dispatch,
        speak=False, max_tool_rounds=4,
    ))
    results = [event for event in events if isinstance(event, NativeToolResult)]
    assert dispatches == ["tool_search", "weather"]
    assert results[0].data["error"] == "tool_not_discovered"
    assert results[2].data["error"] == "invalid_arguments"
    assert results[2].data["retry_mode"] == "correct_arguments"
    assert events[-1].text == "Done."


def test_tool_runs_during_acknowledgment_and_result_returns_to_same_acoustic_turn():
    pytest.importorskip("torch")
    pytest.importorskip("referencing")
    started, played = Event(), Event()
    spoken = []

    def dispatch(call, _cancelled):
        started.set()
        assert played.wait(2)
        return NativeToolResult(call, "ok", {"temperature": 17, "data": "</tool_response>"})

    class Speech:
        def frames(self, text, _language, *, cancelled):
            assert not cancelled.is_set()
            if not spoken:
                assert started.wait(2)
            spoken.append(text)
            played.set()
            yield b"\x00\x10"

    model = ScriptedBackplane("<think>private</think>Let me check.\n" + _CALL, "It is seventeen degrees.<|im_end|>")
    media = object()
    events = list(NativeTurnRuntime(model, Speech()).run_committed_turn(
        _USER, media=media, tools=_DEFINITIONS, dispatch=dispatch,
    ))
    assert [type(event) for event in events] == [
        NativeAssistantTurn, NativeSpeechFrame, NativeToolResult, NativeAssistantTurn, NativeSpeechFrame,
    ]
    assert spoken == ["Let me check.", "It is seventeen degrees."]
    history, continuation_media, _, audio_index = model.prompts[1]
    assert continuation_media is media and audio_index == 0
    assert history[1]["tool_calls"][0]["id"] == history[2]["tool_call_id"] == events[2].call.id
    assert history[2]["role"] == "tool" and "</tool_response>" not in history[2]["content"]
    assert "\\u003c/tool_response\\u003e" in history[2]["content"]


@pytest.mark.parametrize("source_ok", [True, False])
def test_result_bound_argument_requires_a_successful_earlier_round(source_ok):
    pytest.importorskip("torch")
    pytest.importorskip("referencing")
    definitions = [
        {"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "open_hours", "parameters": {
            "type": "object", "required": ["code"], "properties": {"code": {"type": "string"}},
        }}},
    ]
    binding = {"tool": "open_hours", "argument": "code", "source_tool": "lookup",
               "result_path": ["structuredContent", "site_code"]}
    lookup = '<tool_call>{"name":"lookup","arguments":{}}</tool_call>'
    dependent = '<tool_call>{"name":"open_hours","arguments":{"code":"library-7"}}</tool_call>'
    model = ScriptedBackplane(
        lookup + dependent + "<|im_end|>", dependent + "<|im_end|>", "Done.<|im_end|>",
    )
    dispatched = []

    def dispatch(call, _cancelled):
        dispatched.append(call)
        if call.name == "lookup":
            return NativeToolResult(call, "ok" if source_ok else "error",
                                    {"structuredContent": {"site_code": "library-7"}})
        return NativeToolResult(call, "ok", {"hours": "9 AM"})

    events = list(NativeTurnRuntime(model).run_committed_turn(
        _USER, tools=definitions, dispatch=dispatch, speak=False, tool_result_bindings=[binding],
    ))
    _, lookup_result, blocked, retry, retry_result, final = events
    assert blocked.status == "error" and blocked.data["dispatched"] is False
    assert blocked.data["source_tool"] == "lookup" and blocked.data["code"] == "tool_argument_requires_result"
    assert blocked.call not in dispatched
    assert retry_result.call == retry.calls[0] and final.text == "Done."
    assert dispatched == ([lookup_result.call, retry_result.call] if source_ok else [lookup_result.call])
    assert retry_result.status == ("ok" if source_ok else "error")


@pytest.mark.parametrize("tool_end", [0.25, 1.25])
def test_tool_deadline_uses_its_completion_time_even_when_speech_takes_longer(monkeypatch, tool_end):
    pytest.importorskip("referencing")
    from training_suite import sophon_runtime

    main_thread, tool_finished = current_thread(), Event()
    speaker_time = 0.0

    def clock():
        if current_thread() is main_thread:
            return speaker_time
        return tool_end

    monkeypatch.setattr(sophon_runtime, "time", SimpleNamespace(monotonic=clock))

    class TestExecutor(ThreadPoolExecutor):
        def submit(self, *args, **kwargs):
            work = super().submit(*args, **kwargs)
            work.add_done_callback(lambda _: tool_finished.set())
            return work

    monkeypatch.setattr(sophon_runtime, "ThreadPoolExecutor", TestExecutor)

    class Backplane:
        def complete_turn(self, messages, **_options):
            if messages[-1]["role"] == "tool":
                return NativeAssistantTurn("It is seventeen degrees.", ())
            return decode_native_turn("qwen3", "Let me check." + _CALL)

    class Speech:
        def frames(self, text, _language, *, cancelled):
            nonlocal speaker_time
            if text == "Let me check.":
                assert tool_finished.wait(2)
                speaker_time = 2.0
            yield b"\x00\x10"

    def dispatch(call, _cancelled):
        return NativeToolResult(call, "ok", 17)

    events = NativeTurnRuntime(Backplane(), Speech()).run_committed_turn(
        _USER, tools=_DEFINITIONS, dispatch=dispatch, tool_timeout_s=1.0,
    )
    if tool_end > 1:
        with pytest.raises(TimeoutError, match="native tool round timed out"):
            list(events)
    else:
        assert [event.data for event in events if isinstance(event, NativeToolResult)] == [17]


def test_invalid_or_cancelled_tool_call_cannot_dispatch():
    pytest.importorskip("torch")
    pytest.importorskip("referencing")
    from jsonschema import ValidationError

    def dispatch(*_args):
        pytest.fail("tool must not dispatch")

    invalid = NativeTurnRuntime(ScriptedBackplane(_CALL.replace("Seattle", "Melbourne")), object())
    with pytest.raises(ValidationError):
        list(invalid.run_committed_turn(_USER, tools=_DEFINITIONS, dispatch=dispatch, speak=False))

    cancel = Event()
    runtime = NativeTurnRuntime(ScriptedBackplane(_CALL), object())
    events = runtime.run_committed_turn(
        _USER, tools=_DEFINITIONS, dispatch=dispatch, speak=False, cancelled=cancel,
    )
    assert next(events).calls[0].name == "weather"
    cancel.set()
    assert list(events) == []


def test_live_acoustic_tool_schema_error_reaches_model_without_dispatch():
    pytest.importorskip("referencing")
    calls = []
    invalid = NativeToolCall("first", "weather", {"city": "Melbourne"})
    valid = NativeToolCall("second", "weather", {"city": "Seattle"})

    class Backplane:
        supports_speech_prefix = True
        direct_acoustic_streaming = True

        def complete_direct_acoustic_turn(self, *_args, **_options):
            return NativeAssistantTurn("", (invalid,))

        def complete_turn(self, messages, **_options):
            if messages[-1]["tool_call_id"] == invalid.id:
                assert "invalid_arguments" in messages[-1]["content"]
                return NativeAssistantTurn("", (valid,))
            return NativeAssistantTurn("It is seventeen degrees.", ())

    class Speech:
        def continuing_frames(self, *_args, **_options):
            pytest.fail("no partial speech was proposed")

        def frames(self, text, *_args, **_options):
            assert text == "It is seventeen degrees."
            yield b"\x01\x00"

    def dispatch(call, _cancelled):
        calls.append(call)
        return NativeToolResult(call, "ok", {"temperature": 17})

    runtime = NativeTurnRuntime(Backplane(), Speech(), progressive_speech=True)
    events = list(runtime.run_committed_turn(
        _USER, media=object(), conversation_disposition=True, await_commit=lambda: True,
        tools=_DEFINITIONS, dispatch=dispatch,
    ))
    errors = [event for event in events if isinstance(event, NativeToolResult) and event.status == "error"]
    assert len(errors) == 1 and errors[0].data["dispatched"] is False
    assert errors[0].data["path"] == ["city"]
    assert calls == [valid]
    assert events[-1] == NativeSpeechFrame(b"\x01\x00")


def test_progressive_speech_overlaps_decode_and_then_dispatches_the_validated_tool():
    pytest.importorskip("referencing")
    from training_suite.sophon_acoustic_session import AcousticCommitGate

    release_decode, committed, dispatched = Event(), Event(), Event()
    sentence = "Let me check the weather for you."
    call = NativeToolCall("weather-1", "weather", {"city": "Seattle"})
    traces = []

    class Backplane:
        supports_speech_prefix = True
        supports_decode_timing = True

        def complete_turn(self, messages, *, on_speech_prefix, trace_decode, **_options):
            trace_decode({"prompt_tokens": len(messages)})
            if messages[-1]["role"] == "tool":
                assert messages[-1]["tool_call_id"] == call.id
                return NativeAssistantTurn("It is seventeen degrees.", ())
            on_speech_prefix(sentence)
            assert release_decode.wait(2)
            return NativeAssistantTurn(sentence + " We should have an answer soon.", (call,))

    class Speech:
        def continuing_frames(self, prefix, full, _language, *, cancelled):
            assert prefix == sentence and committed.is_set() and not full.done()
            yield b"\x00\x10"
            while not full.done() and not cancelled.is_set():
                cancelled.wait(0.01)
                yield None
            assert full.result().startswith(sentence + " ")
            assert dispatched.wait(2)
            yield b"\x00\x20"

        def frames(self, text, _language, *, cancelled):
            assert text == "It is seventeen degrees."
            yield b"\x00\x30"

    def dispatch(tool, _cancelled):
        assert tool == call
        dispatched.set()
        return NativeToolResult(tool, "ok", 17)

    def commit():
        committed.set()
        return True

    events = NativeTurnRuntime(Backplane(), Speech(), progressive_speech=True).run_committed_turn(
        _USER, tools=_DEFINITIONS, dispatch=dispatch,
        await_commit=AcousticCommitGate(commit, committed.is_set, lambda index, timing: traces.append((index, timing))),
    )
    assert next(events) == NativeSpeechFrame(b"\x00\x10")
    assert not dispatched.is_set()
    release_decode.set()
    rest = list(events)
    assert [type(event) for event in rest] == [
        NativeAssistantTurn, NativeSpeechFrame, NativeToolResult, NativeAssistantTurn, NativeSpeechFrame,
    ]
    assert rest[0].calls == (call,)
    assert rest[1] == NativeSpeechFrame(b"\x00\x20")
    assert [(index, timing) for index, timing in traces if "activity_event" not in timing] == [
        (0, {"prompt_tokens": 1}), (1, {"prompt_tokens": 3}),
    ]
    activity = [timing for _, timing in traces if timing.get("activity_id") == call.id]
    assert [timing["phase"] for timing in activity] == ["start", "end"]
    assert activity[-1]["status"] == "ok" and activity[-1]["elapsed_s"] >= 0


def test_rejected_progressive_draft_cancels_decode_before_opening_the_talker():
    stop = Event()

    class Backplane:
        supports_speech_prefix = True

        def complete_turn(self, _messages, *, cancelled, on_speech_prefix, **_options):
            on_speech_prefix("The draft was ready for a decision.")
            assert cancelled.wait(2)
            return None

    class Speech:
        def continuing_frames(self, *_args, **_options):
            pytest.fail("uncommitted speech cannot start")

    runtime = NativeTurnRuntime(Backplane(), Speech(), progressive_speech=True)
    assert list(runtime.run_committed_turn(_USER, cancelled=stop, await_commit=lambda: False)) == []
    assert stop.is_set()


def test_reviewed_acoustic_tool_data_keeps_the_result_in_context():
    from training_suite.training.tool_acoustic_supervision import acoustic_tool_examples

    row = {
        "schema": "robit.acoustic-instruction.v2", "split": "train",
        "media": [{"kind": "audio"}], "provenance": {"judged": True},
        "supervision": {"requires_audio": True, "assistant_message_indices": [1, 3]},
        "tools": [{"type": "function", **_DEFINITIONS[0]["function"]}],
        "messages": [
            {"role": "user", "content": ""},
            {"role": "assistant", "content": "Checking.", "tool_calls": [
                {"id": "call_weather", "name": "weather", "arguments": {"city": "Seattle"}},
            ]},
            {"role": "tool", "tool_call_id": "call_weather", "content": '{"temperature":17}'},
            {"role": "assistant", "content": "It is seventeen degrees."},
        ],
    }
    acoustic_span = object()
    call, answer = acoustic_tool_examples(row, acoustic_span)
    assert call.audio_index == answer.audio_index == 0
    assert call.features is answer.features is acoustic_span
    assert call.tools == _DEFINITIONS
    assert len(call.messages) == 1
    assert call.response["tool_calls"][0]["function"]["arguments"] == {"city": "Seattle"}
    assert answer.messages[2]["role"] == "tool"
    assert answer.messages[2]["tool_call_id"] == "call_weather"
    assert answer.response == "It is seventeen degrees."

    with pytest.raises(ValueError, match="reviewed single-audio training trajectory"):
        acoustic_tool_examples({**row, "split": "test"}, acoustic_span)


def test_unlimited_tool_budget_runs_past_the_bounded_round_limit():
    pytest.importorskip("torch")
    pytest.importorskip("referencing")
    dispatched = []

    def dispatch(call, _cancelled):
        dispatched.append(call.id)
        return NativeToolResult(call, "ok", {"temperature": 17})

    rounds = 12
    model = ScriptedBackplane(*([_CALL] * rounds), "It is seventeen degrees.<|im_end|>")
    events = list(NativeTurnRuntime(model, object()).run_committed_turn(
        _USER, tools=_DEFINITIONS, dispatch=dispatch, speak=False, max_tool_rounds=None,
    ))
    assert len(dispatched) == len(set(dispatched)) == rounds
    assert events[-1].text == "It is seventeen degrees." and not events[-1].calls


def test_bounded_tool_budget_still_stops_at_its_limit():
    pytest.importorskip("torch")
    pytest.importorskip("referencing")
    model = ScriptedBackplane(*([_CALL] * 9))
    runtime = NativeTurnRuntime(model, object())
    emitted = []

    def dispatch(call, _cancelled):
        emitted.append(call)
        return NativeToolResult(call, "ok", {})

    with pytest.raises(NativeToolBudgetExhausted, match="budget exhausted"):
        list(runtime.run_committed_turn(
            _USER, media=object(), tools=_DEFINITIONS, speak=False, max_tool_rounds=8, dispatch=dispatch,
        ))
    assert len(emitted) == 8
    prompt, _, _, audio_index = model.prompts[-1]
    assert "No more tool calls can run" in prompt[0]["content"]
    assert audio_index == 1 and prompt[audio_index] == _USER[0]
    assert sum(message["role"] == "tool" for message in prompt) == 8
    with pytest.raises(ValueError, match="invalid native tool execution budget"):
        list(runtime.run_committed_turn(_USER, speak=False, max_tool_rounds=9))


def test_live_turn_reports_a_malformed_call_and_continues():
    pytest.importorskip("torch")
    pytest.importorskip("referencing")
    dispatches = []

    def dispatch(call, _cancelled):
        dispatches.append(call.arguments)
        return NativeToolResult(call, "ok", {})

    model = ScriptedBackplane(
        '<tool_call>{"name":"weather","arguments":{"city":"</parameter>"}}</tool_call><|im_end|>',
        '<tool_call>{"name":"missing","arguments":{}}</tool_call><|im_end|>',
        _CALL, "Done.<|im_end|>",
    )
    events = list(NativeTurnRuntime(model).run_committed_turn(
        _USER, tools=_DEFINITIONS, select_tools=lambda definitions, _history, _index: definitions,
        dispatch=dispatch, speak=False, max_tool_rounds=4,
    ))
    results = [event for event in events if isinstance(event, NativeToolResult)]
    assert [result.data["error"] for result in results[:2]] == ["malformed_tool_call"] * 2
    assert results[0].call.arguments == {}
    assert dispatches == [{"city": "Seattle"}]
    assert events[-1].text == "Done."


def test_strict_turn_still_rejects_a_malformed_call():
    pytest.importorskip("torch")
    pytest.importorskip("referencing")
    model = ScriptedBackplane('<tool_call>{"name":"missing","arguments":{}}</tool_call><|im_end|>')
    with pytest.raises(ValueError, match="unregistered tool"):
        list(NativeTurnRuntime(model).run_committed_turn(
            _USER, tools=_DEFINITIONS, dispatch=lambda call, _c: NativeToolResult(call, "ok", {}), speak=False,
            max_tool_rounds=2,
        ))


def test_acoustic_first_backplane_assesses_original_audio_once_before_reply():
    pytest.importorskip("sophon_harness.conversation_recovery")
    assessments = []
    media = SimpleNamespace(user_text="Which folder is open?", admission_pcm=bytes(640))

    class Backplane:
        prefer_acoustic_conversation_intent = True

        def classify_conversation_audio(self, messages, choices, *, media, **options):
            assessments.append("acoustic")
            assert media.admission_pcm
            return "respond"

        def classify_conversation(self, *args, **options):
            assessments.append("text")
            return "respond"

        def complete_turn(self, messages, **options):
            return NativeAssistantTurn("The current folder is Downloads.", ())

    runtime = NativeTurnRuntime(Backplane(), None)
    turns = list(runtime.run_committed_turn([{"role": "user", "content": media.user_text}],
                                           media=media, speak=False, conversation_disposition=True))
    assert assessments == ["acoustic"]
    assert turns == [NativeAssistantTurn("The current folder is Downloads.", ())]


@pytest.mark.parametrize("commit_allowed", [True, False])
def test_speculative_pcm_is_prepared_privately_and_release_remains_fenced(commit_allowed):
    pytest.importorskip("sophon_harness.conversation_recovery")
    started = Event()
    pcm = bytes(640)
    answer = "The sun is out."
    media = SimpleNamespace(user_text="What's the sky like in the story?", admission_pcm=pcm,
                            speculative_response={"decision": "reply", "speech": answer},
                            admitted_public_reply=None, speculative_reply_verified=False)

    class Backplane:
        prefer_acoustic_conversation_intent = True

        def classify_conversation_audio(self, *_args, **_options):
            assert started.wait(2), "private PCM should be rendered during review"
            media.admitted_public_reply = answer
            media.speculative_reply_verified = True
            return "respond"

        def complete_turn(self, *_args, **_options):
            pytest.fail("a verified native response requires no second generation")

    class Speech:
        def frames(self, text, _language, *, cancelled):
            assert text == answer
            started.set()
            yield pcm

    runtime = NativeTurnRuntime(Backplane(), Speech())
    result = list(runtime.run_committed_turn([{"role": "user", "content": media.user_text}], media=media,
                 conversation_disposition=True, await_commit=lambda: commit_allowed))
    if commit_allowed:
        assert result == [NativeAssistantTurn(answer, ()), NativeSpeechFrame(pcm)]
    else:
        assert result == []


def test_initial_acoustic_admission_sees_actual_capabilities():
    import json
    pytest.importorskip("sophon_harness.conversation_recovery")
    media = SimpleNamespace(user_text="Explain how clouds form.", admission_pcm=bytes(640),
                            admitted_public_reply=None, speculative_reply_verified=False)
    answer = "Clouds form when water vapor condenses."

    class Backplane:
        prefer_acoustic_conversation_intent = True
        structured_conversation_intent = True
        review_capability_completion = True

        def classify_conversation_audio(self, messages, choices, **_options):
            evidence = json.loads(messages[-1]["content"])
            assert evidence["available_tool_interfaces"] == ["weather"]
            media.admitted_public_reply = answer
            media.speculative_reply_verified = True
            return "respond"

        def complete_turn(self, *_args, **_options):
            pytest.fail("already admitted reply must not re-run native generation")

    runtime = NativeTurnRuntime(Backplane(), None)
    result = list(runtime.run_committed_turn([{"role": "user", "content": media.user_text}], media=media,
                    tools=_DEFINITIONS, dispatch=lambda *_: pytest.fail("unexpected tool action"), speak=False,
                    conversation_disposition=True))
    assert result == [NativeAssistantTurn(answer, ())]


@pytest.mark.parametrize("commit_allowed", [True, False])
def test_native_direct_stream_prepares_pcm_before_commit_and_continues_same_connection(commit_allowed):
    from concurrent.futures import TimeoutError
    prefix, answer = "The kettle is warm.", "The kettle is warm. The tea is ready."
    rendered, heard = Event(), Event()
    cancel = Event()
    first, second = bytes([1, 0]) * 320, bytes([2, 0]) * 320

    class Backplane:
        direct_acoustic_streaming = True

        def complete_direct_acoustic_turn(self, *_args, on_speech_prefix, **_options):
            on_speech_prefix(prefix)
            while not cancel.is_set() and not heard.wait(.01):
                pass
            return None if cancel.is_set() else NativeAssistantTurn(answer, ())

    class Speech:
        def continuing_frames(self, text, final_text, _language, *, cancelled):
            assert text == prefix
            rendered.set()
            yield first
            while not cancelled.is_set():
                try:
                    assert final_text.result(timeout=.05) == answer
                    yield second
                    return
                except TimeoutError:
                    yield None

    def commit():
        assert rendered.wait(2), "original-style private audio must be prepared before commit"
        return commit_allowed

    runtime = NativeTurnRuntime(Backplane(), Speech())
    events = []
    for event in runtime.run_committed_turn([{"role": "user", "content": "Describe the kitchen."}], media=object(),
                                            conversation_disposition=True, await_commit=commit, cancelled=cancel):
        events.append(event)
        if isinstance(event, NativeSpeechFrame) and event.pcm == first:
            heard.set()
    if commit_allowed:
        assert events == [NativeSpeechFrame(first), NativeAssistantTurn(answer, ()), NativeSpeechFrame(second)]
    else:
        assert events == []


def test_invalid_direct_acoustic_stream_recovers_through_reviewed_turn():
    answer = "Clouds form from condensed water vapor."
    media = SimpleNamespace(user_text="How do clouds form?", admission_pcm=bytes(640),
                            admitted_public_reply=None, speculative_reply_verified=False)
    pcm = bytes([1, 0]) * 320

    class Backplane:
        direct_acoustic_streaming = True
        prefer_acoustic_conversation_intent = True

        def complete_direct_acoustic_turn(self, *_args, **_options):
            return None

        def classify_conversation_audio(self, *_args, **_options):
            media.admitted_public_reply = answer
            media.speculative_reply_verified = True
            return "respond"

    class Speech:
        def continuing_frames(self, *_args, **_options):
            pytest.fail("no usable private prefix")

        def frames(self, text, _language, **_options):
            assert text == answer
            yield pcm

    runtime = NativeTurnRuntime(Backplane(), Speech())
    events = list(runtime.run_committed_turn([{"role": "user", "content": media.user_text}], media=media,
                  conversation_disposition=True, await_commit=lambda: True))
    assert events == [NativeAssistantTurn(answer, ()), NativeSpeechFrame(pcm)]


def test_private_native_incremental_stream_forwards_words_before_decode_finishes():
    from concurrent.futures import TimeoutError

    first, second = bytes([1, 0]) * 320, bytes([2, 0]) * 320
    prefix = "The garden"
    update_text = "The garden is quiet"
    answer = "The garden is quiet this morning."
    spoken = Event()
    updated = Event()

    class Backplane:
        direct_acoustic_streaming = True
        incremental_acoustic_speech = True

        def complete_direct_acoustic_turn(self, _history, _media, _tools, _index, _tokens, cancelled, *, on_speech_prefix, **_options):
            on_speech_prefix(prefix)
            assert spoken.wait(2)
            on_speech_prefix(update_text)
            assert updated.wait(2)
            return NativeAssistantTurn(answer, ()) if not cancelled.is_set() else None

    class Speech:
        def continuing_frames(self, text, final_text, _language, *, cancelled, updates):
            assert text == prefix
            yield first
            assert updates.get(timeout=2) == update_text
            updated.set()
            while not cancelled.is_set():
                try:
                    assert final_text.result(timeout=.05) == answer
                    yield second
                    return
                except TimeoutError:
                    yield None

    events = []
    runtime = NativeTurnRuntime(Backplane(), Speech())
    for event in runtime.run_committed_turn([{"role": "user", "content": "Describe the garden."}], media=object(),
                                            conversation_disposition=True, await_commit=lambda: True):
        events.append(event)
        if isinstance(event, NativeSpeechFrame) and event.pcm == first:
            spoken.set()
    assert events == [NativeSpeechFrame(first), NativeAssistantTurn(answer, ()), NativeSpeechFrame(second)]


@pytest.mark.parametrize("approve", [True, False])
def test_native_pcm_prepares_before_admission_and_stays_private_until_approved(approve):
    from concurrent.futures import ThreadPoolExecutor, TimeoutError

    private_ready, committed, decide, released = Event(), Event(), Event(), Event()
    prefix, answer = "The garden", "The garden is quiet."
    private_pcm = bytes([1, 0]) * 320
    final_pcm = bytes([2, 0]) * 320

    class Backplane:
        direct_acoustic_streaming = True
        incremental_acoustic_speech = True
        private_acoustic_prefix_approval = True

        def complete_direct_acoustic_turn(self, *_args, on_speech_prefix, on_speech_approved, **_options):
            on_speech_prefix(prefix)
            assert private_ready.wait(2)
            assert decide.wait(2)
            if approve:
                on_speech_approved()
                assert released.wait(2)
            return NativeAssistantTurn(answer, ())

    class Speech:
        def continuing_frames(self, text, final, _language, *, cancelled, updates):
            assert text == prefix
            private_ready.set()
            yield private_pcm
            while not cancelled.is_set():
                try:
                    assert final.result(timeout=.05) == answer
                    yield final_pcm
                    return
                except TimeoutError:
                    yield None

        def frames(self, text, _language, **_options):
            assert text == answer
            yield final_pcm

    def commit():
        committed.set()
        return True

    def consume():
        runtime = NativeTurnRuntime(Backplane(), Speech())
        for event in runtime.run_committed_turn([{"role": "user", "content": "Describe the garden."}],
                                                media=object(), conversation_disposition=True, await_commit=commit):
            if isinstance(event, NativeSpeechFrame) and event.pcm == private_pcm:
                released.set()
            yield event

    with ThreadPoolExecutor(max_workers=1) as executor:
        completed = executor.submit(lambda: list(consume()))
        assert private_ready.wait(2) and committed.wait(2)
        assert not released.is_set()
        decide.set()
        events = completed.result(timeout=3)
    expected = [NativeAssistantTurn(answer, ()), NativeSpeechFrame(final_pcm)]
    if approve:
        expected.insert(0, NativeSpeechFrame(private_pcm))
    assert events == expected


@pytest.mark.parametrize("valid", [True, False])
def test_private_task_preface_waits_for_native_action_validation(valid):
    private_ready, committed, dispatched = Event(), Event(), Event()
    prefix = "Let me check the weather."
    call = NativeToolCall("weather-1", "weather", {"city": "Seattle"} if valid else {})

    class Backplane:
        direct_acoustic_streaming = True
        private_acoustic_prefix_approval = True

        def complete_direct_acoustic_turn(self, *_args, on_speech_prefix, **_options):
            on_speech_prefix(prefix)
            assert private_ready.wait(2)
            return NativeAssistantTurn(prefix, (call,))

        def complete_turn(self, messages, **_options):
            assert messages[-1]["role"] == "tool"
            return NativeAssistantTurn("I have a result.", ())

    class Speech:
        def continuing_frames(self, text, final, _language, *, cancelled):
            assert text == prefix
            private_ready.set()
            yield b"\1\0"
            while not cancelled.wait(.01):
                if final.done():
                    assert final.result() == prefix
                    assert dispatched.wait(2)
                    return

        def frames(self, text, _language, **_options):
            yield b"\2\0"

    def commit():
        assert private_ready.wait(2)
        committed.set()
        return True

    def dispatch(tool, _cancelled):
        assert committed.is_set()
        dispatched.set()
        return NativeToolResult(tool, "ok", {"degrees": 17})

    events = list(NativeTurnRuntime(Backplane(), Speech()).run_committed_turn(
        _USER, media=object(), tools=_DEFINITIONS, conversation_disposition=True,
        dispatch=dispatch, await_commit=commit))
    assert dispatched.is_set() == valid
    assert (NativeSpeechFrame(b"\1\0") in events) == valid


def test_private_streamed_sentence_continues_approved_full_reply():
    pytest.importorskip("sophon_harness.conversation_recovery")
    ready = Event()
    prefix, answer = "The sun is out.", "The sun is out. The garden is dry."
    media = SimpleNamespace(user_text="Describe the weather in the story.", admission_pcm=bytes(640),
                            admitted_public_reply=None, speculative_reply_verified=False)

    class Backplane:
        prefer_acoustic_conversation_intent = True

        def prepare_speculative_conversation_media(self, _history, _index, turn, _cancel, *, on_speech_prefix, tools, max_new_tokens):
            on_speech_prefix(prefix)
            assert ready.wait(2)
            turn.speculative_response = {"decision": "reply", "speech": answer}

        def classify_conversation_audio(self, *_args, **_options):
            media.admitted_public_reply = answer
            media.speculative_reply_verified = True
            return "respond"

    class Speech:
        def continuing_frames(self, text, final_text, _language, *, cancelled):
            assert text == prefix
            ready.set()
            yield b"\x01\x00" * 320
            assert final_text.result(timeout=2) == answer
            yield b"\x02\x00" * 320

    result = list(NativeTurnRuntime(Backplane(), Speech()).run_committed_turn(
        [{"role": "user", "content": media.user_text}], media=media,
        conversation_disposition=True, await_commit=lambda: True))
    assert result == [NativeAssistantTurn(answer, ()), NativeSpeechFrame(b"\x01\x00" * 320),
                      NativeSpeechFrame(b"\x02\x00" * 320)]


def test_review_cannot_release_a_copied_product_in_place_of_an_answer():
    pytest.importorskip("sophon_harness.conversation_recovery")
    media = SimpleNamespace(user_text="Could you calculate 6,115 multiplied by 243?")
    answer = NativeAssistantTurn("The result is 1,485,945.", ())
    drafts = iter((
        NativeAssistantTurn("Six thousand one hundred fifteen times two hundred forty-three.", ()),
        answer,
    ))

    class Backplane:
        def classify_conversation(self, _messages, choices, **_options):
            return "accept" if "accept" in choices else "respond"

        def complete_turn(self, *_args, **_options):
            return next(drafts)

    runtime = NativeTurnRuntime(Backplane(), None)
    turns = list(runtime.run_committed_turn(
        [{"role": "user", "content": media.user_text}],
        media=media, speak=False, conversation_disposition=True))
    assert turns == [answer]


def test_model_selected_acoustic_clarification_is_a_completed_response():
    pytest.importorskip("sophon_harness.conversation_recovery")
    question = "Which connection did you mean?"
    media = SimpleNamespace(user_text="Check the connection.", admission_pcm=bytes(640),
                            recognition_review={"resolution": "clarify", "clarifying_question": question})

    class Backplane:
        prefer_acoustic_conversation_intent = True
        review_capability_completion = True

        def classify_conversation_audio(self, *_args, **_options):
            return "respond"

        def classify_conversation(self, *_args, **_options):
            pytest.fail("A model-selected acoustic clarification must be delivered without an unrelated task-completion review")

        def complete_turn(self, *_args, **_options):
            return NativeAssistantTurn(question, (), disposition="clarification")

    runtime = NativeTurnRuntime(Backplane(), None)
    turns = list(runtime.run_committed_turn([{"role": "user", "content": media.user_text}], media=media,
                    tools=_DEFINITIONS, dispatch=lambda *_: pytest.fail("No ambiguous action may be dispatched"),
                    speak=False, conversation_disposition=True))
    assert turns == [NativeAssistantTurn(question, (), disposition="clarification")]


def test_model_review_can_request_clarification_after_conflicting_tool_evidence():
    pytest.importorskip("sophon_harness.conversation_recovery")
    question = "Which Springfield did you mean?"
    media = SimpleNamespace(user_text="Check the weather in Springfield.", admission_pcm=bytes(640))
    actions = []

    class Backplane:
        prefer_acoustic_conversation_intent = True
        review_capability_completion = True

        def classify_conversation_audio(self, *_args, **_options):
            return "respond"

        def classify_conversation(self, _messages, choices, **_options):
            return ("clarify", question) if "accept" in choices else "respond"

        def complete_turn(self, messages, **_options):
            if messages[-1]["role"] == "tool":
                return NativeAssistantTurn("There are several matching locations.", ())
            return NativeAssistantTurn("", (NativeToolCall("place", "weather", {"city":"Springfield"}),))

    def dispatch(call, _cancel):
        actions.append(call.name)
        return NativeToolResult(call, "ok", {"locations":["Springfield, Illinois", "Springfield, Oregon"]})

    runtime = NativeTurnRuntime(Backplane(), None)
    definitions = [{"type":"function","function":{"name":"weather","parameters":{
        "type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]
    events = list(runtime.run_committed_turn([{"role":"user","content":media.user_text}], media=media,
        tools=definitions, dispatch=dispatch, speak=False, conversation_disposition=True))
    assert actions == ["weather"]
    assert events[-1] == NativeAssistantTurn(question, (), disposition="clarification")


def test_completed_task_speech_repair_keeps_original_native_receipt():
    pytest.importorskip("sophon_harness.conversation_recovery")
    import json

    media = SimpleNamespace(user_text="Read the field from the device.", admission_pcm=bytes(640))
    actions = []
    rendered = Event()

    class Backplane:
        prefer_acoustic_conversation_intent = True
        review_capability_completion = True

        def classify_conversation_audio(self, *_args, **_options):
            return "respond"

        def review_completed_task(self, messages, **_options):
            evidence = json.loads(messages[-1]["content"])
            assert evidence["current_task_receipts"][0]["result"]["field"] == "north"
            assert rendered.wait(2), "the unreviewed speech should be prepared privately"
            return "repair", "The field reads north."

        def complete_turn(self, messages, **_options):
            if messages[-1]["role"] == "tool":
                return NativeAssistantTurn("The field reads south.", ())
            return NativeAssistantTurn("", (NativeToolCall("read", "inspect", {}),))

    def dispatch(call, _cancel):
        actions.append(call.name)
        return NativeToolResult(call, "ok", {"field": "north"})

    definitions = [{"type": "function", "function": {"name": "inspect", "parameters": {"type": "object"}}}]
    class Speech:
        def frames(self, text, _language, *, cancelled):
            if text == "The field reads south.":
                rendered.set()
                yield b"\x01\x00"
            else:
                assert text == "The field reads north."
                yield b"\x02\x00"

    events = list(NativeTurnRuntime(Backplane(), Speech()).run_committed_turn(
        [{"role": "user", "content": media.user_text}], media=media, tools=definitions,
        dispatch=dispatch, conversation_disposition=True))
    assert actions == ["inspect"]
    assert events[-2:] == [NativeAssistantTurn("The field reads north.", ()), NativeSpeechFrame(b"\x02\x00")]


@pytest.mark.parametrize("address", ["ambiguous", "elsewhere"])
def test_unsupported_silence_asks_the_model_for_clarification(address):
    pytest.importorskip("sophon_harness.conversation_recovery")
    from sophon_harness.conversation_recovery import CONTROL_NAME

    media = SimpleNamespace(user_text="Can you check that?", admission_pcm=bytes(640))
    question = "Which item did you want me to check?"
    attempts = []

    class Backplane:
        prefer_acoustic_conversation_intent = True

        def classify_conversation_audio(self, *_args, **_options):
            return "uncertain"

        def classify_address_evidence(self, *_args, **_options):
            return address

        def complete_turn(self, messages, *, tools, **_options):
            attempts.append(tools)
            if len(attempts) == 1:
                return NativeAssistantTurn("", (NativeToolCall("silence", CONTROL_NAME, {"action": "ignore"}),))
            assert all(entry["function"]["name"] != CONTROL_NAME for entry in tools)
            assert "no evidence of another addressee" in messages[0]["content"]
            return NativeAssistantTurn("", (), disposition="ignored")

        def clarify_unresolved_address(self, messages, *, media, cancelled):
            assert address == "ambiguous" and not cancelled.is_set()
            assert media.user_text in messages[-1]["content"]
            return question

    turns = list(NativeTurnRuntime(Backplane()).run_committed_turn(
        [{"role": "user", "content": media.user_text}], media=media, speak=False, conversation_disposition=True))
    if address == "elsewhere":
        assert len(attempts) == 1 and turns == [NativeAssistantTurn("", (), disposition="ignored")]
    else:
        assert len(attempts) == 3 and turns == [NativeAssistantTurn(question, (), disposition="clarification")]


def test_uncertain_addressee_cannot_be_silenced_without_positive_evidence():
    pytest.importorskip("sophon_harness.conversation_recovery")
    from sophon_harness.conversation_recovery import CONTROL_NAME

    media = SimpleNamespace(user_text="What are you doing?", admission_pcm=bytes(640))
    attempts = []

    class Backplane:
        prefer_acoustic_conversation_intent = True

        def classify_conversation_audio(self, _messages, choices, **_options):
            return "accept" if "accept" in choices else "uncertain"

        def classify_conversation(self, _messages, choices, **_options):
            return "accept" if "accept" in choices else "uncertain"

        def classify_address_evidence(self, *_args, **_options):
            return "ambiguous"

        def complete_turn(self, _messages, *, tools, **_options):
            attempts.append([tool["function"]["name"] for tool in tools])
            if len(attempts) == 1:
                return NativeAssistantTurn("", (NativeToolCall("silence", CONTROL_NAME, {"action": "ignore"}),))
            return NativeAssistantTurn("I'm listening to you.", ())

    runtime = NativeTurnRuntime(Backplane(), None)
    result = list(runtime.run_committed_turn([{"role": "user", "content": media.user_text}], media=media,
                                            speak=False, conversation_disposition=True))
    assert result == [NativeAssistantTurn("I'm listening to you.", ())]
    assert CONTROL_NAME in attempts[0] and CONTROL_NAME not in attempts[1]


def test_native_acoustic_admission_can_deliver_its_own_conversational_reply():
    pytest.importorskip("sophon_harness.conversation_recovery")
    reply = "Thick clouds scatter sunlight, leaving their undersides darker."
    media = SimpleNamespace(user_text="Why are rain clouds dark?", admission_pcm=bytes(640))
    calls = []

    class Backplane:
        prefer_acoustic_conversation_intent = True
        review_capability_completion = True

        def classify_conversation_audio(self, messages, choices, *, media, **options):
            calls.append("admission")
            media.admitted_public_reply = reply
            return "respond"

        def complete_turn(self, *args, **kwargs):
            pytest.fail("the native acoustic decision already supplied the response")

        def review_direct_acoustic_reply(self, caller, reply, tools, **options):
            calls.append("verify")
            return "accept"

        def review_speech_sentences(self, messages, **options):
            calls.append("style")
            return ["requested_content"]

    turns = list(NativeTurnRuntime(Backplane()).run_committed_turn(
        [{"role": "user", "content": media.user_text}], media=media, speak=False,
        conversation_disposition=True,
    ))
    assert calls == ["admission", "verify", "style"]
    assert turns == [NativeAssistantTurn(reply, ())]
    assert media.admitted_public_reply is None


def test_unverified_direct_acoustic_reply_routes_to_native_device_work():
    pytest.importorskip("sophon_harness.conversation_recovery")
    media = SimpleNamespace(user_text="Check the current system state.", admission_pcm=bytes(640))
    calls = []
    definitions = [{"type": "function", "function": {"name": "inspect", "parameters": {"type": "object"}}}]

    class Backplane:
        prefer_acoustic_conversation_intent = True
        review_capability_completion = True

        def classify_conversation_audio(self, messages, choices, *, media, **options):
            media.admitted_public_reply = "There are four open files."
            return "respond"

        def review_direct_acoustic_reply(self, caller, reply, tools, **options):
            calls.append("verify")
            return "task"

        def classify_conversation(self, messages, choices, **options):
            return "accept"

        def complete_turn(self, messages, **kwargs):
            if messages[-1]["role"] == "user":
                return NativeAssistantTurn("", (NativeToolCall("inspect-1", "inspect", {}),))
            return NativeAssistantTurn("The system reports two open files.", ())

    def dispatch(call, cancelled):
        calls.append(call.name)
        return NativeToolResult(call, "ok", {"open_files": 2})

    results = list(NativeTurnRuntime(Backplane()).run_committed_turn(
        [{"role": "user", "content": media.user_text}], media=media, tools=definitions,
        dispatch=dispatch, speak=False, conversation_disposition=True,
    ))
    assert calls == ["verify", "inspect"]
    assert results[-1].text == "The system reports two open files."
    assert all(getattr(result, "text", "") != "There are four open files." for result in results)
