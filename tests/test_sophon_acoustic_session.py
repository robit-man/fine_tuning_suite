from hashlib import sha256
import json
import logging
from threading import Event
from types import SimpleNamespace

import pytest

from training_suite.models.acoustic_input import AUDIO_SAMPLE_RATE, qwen_pcm_embedder
from training_suite.sophon_acoustic_session import INPUT_FRAME_BYTES, AcousticTurnSession


@pytest.mark.parametrize("same_prefix", [True, False])
def test_voiced_preview_only_reuses_pcm_for_a_confirmed_sentence(same_prefix):
    from training_suite.models.native_turn import NativeAssistantTurn
    from training_suite.sophon_runtime import NativeSpeechFrame, NativeTurnRuntime

    first, changed = "The kettle is warm.", "The kettle is cold."
    final = first if same_prefix else changed
    prepared = Event()
    heard, rendered = [], []

    class Backplane:
        direct_acoustic_streaming = True
        private_acoustic_prefix_approval = True

        def complete_direct_acoustic_turn(self, _history, pcm, *_args, on_speech_prefix, on_speech_approved, **_options):
            heard.append(pcm)
            text = first if len(heard) == 1 else final
            on_speech_prefix(text)
            on_speech_approved()
            return NativeAssistantTurn(text, ())

    class Speech:
        def continuing_frames(self, text, complete, _language, *, cancelled):
            rendered.append(text)
            prepared.set()
            yield bytes([1 if text == first else 2, 0]) * 320
            while not cancelled.wait(.01):
                if complete.done():
                    assert complete.result() == text
                    return

    runtime = NativeTurnRuntime(Backplane(), Speech())
    messages = [{"role": "user", "content": ""}]
    frame = bytes(INPUT_FRAME_BYTES)
    with AcousticTurnSession(lambda *a, **kw: runtime.run_committed_turn(*a, conversation_disposition=True, **kw),
                             lambda pcm, _cancel: pcm) as session:
        session.append_audio(0, frame)
        preview = session.speech_stopped(messages, through_seq=0, preparing=True)
        assert prepared.wait(2)
        assert not session.commit(preview)
        session.append_audio(1, frame)
        generation = session.speech_stopped(messages, through_seq=1)
        assert session.receive(timeout=.05) is None
        assert not session.commit(preview)
        assert session.commit(generation)
        assert session.receive(timeout=2).event == NativeAssistantTurn(final, ())
        assert session.receive(timeout=2).event == NativeSpeechFrame(bytes([1 if same_prefix else 2, 0]) * 320)
        assert session.receive(timeout=2).event.status == "ok"
    assert heard == [frame, frame * 2]
    assert rendered == ([first] if same_prefix else [first, changed])


@pytest.mark.parametrize("verdict", ["speak", "quiet"])
@pytest.mark.parametrize("review_first", [False, True])
def test_native_commit_holds_private_pcm_until_the_whole_reply_is_reviewed(verdict, review_first):
    from training_suite.models.native_turn import NativeAssistantTurn
    from training_suite.sophon_runtime import NativeSpeechFrame, NativeTurnRuntime

    first = "The forecast is mild."
    final = first + " The printer order was approved."
    synthesized, reviewing, resolved = Event(), Event(), Event()

    class Backplane:
        direct_acoustic_streaming = True
        incremental_acoustic_speech = True
        private_acoustic_prefix_approval = True
        live_public_delivery_review = True

        def complete_direct_acoustic_turn(self, _history, _media, *_args, on_speech_prefix,
                                          on_speech_approved, **_options):
            on_speech_prefix(first)
            on_speech_approved()
            assert synthesized.wait(2)
            on_speech_prefix(final)
            return NativeAssistantTurn(final, ())

        def review_live_delivery(self, messages, **_options):
            assert json.loads(messages[-1]["content"])["proposed_speech"] == final
            reviewing.set()
            assert resolved.wait(2)
            return verdict

    class Speech:
        def continuing_frames(self, text, complete, _language, *, cancelled):
            assert text == first
            synthesized.set()
            yield bytes([1, 0]) * 320
            while not cancelled.wait(.01):
                if complete.done():
                    assert complete.result() == final
                    yield bytes([2, 0]) * 320
                    return

    runtime = NativeTurnRuntime(Backplane(), Speech())
    with AcousticTurnSession(lambda *a, **kw: runtime.run_committed_turn(*a, conversation_disposition=True, **kw),
                             lambda *_: SimpleNamespace(transcript_evidence="How's the weather?")) as session:
        session.append_audio(0, bytes(INPUT_FRAME_BYTES))
        generation = session.speech_stopped([{"role": "user", "content": ""}], through_seq=0)
        assert reviewing.wait(2) and synthesized.is_set()
        if review_first:
            resolved.set()
        else:
            assert session.commit(generation)
        assert session.receive(timeout=.05) is None
        if review_first:
            assert session.commit(generation)
        else:
            resolved.set()
        if verdict == "speak":
            assert session.receive(timeout=2).event == NativeAssistantTurn(final, ())
            assert session.receive(timeout=2).event == NativeSpeechFrame(bytes([1, 0]) * 320)
            assert session.receive(timeout=2).event == NativeSpeechFrame(bytes([2, 0]) * 320)
        else:
            assert session.receive(timeout=2).event == NativeAssistantTurn("", (), disposition="ignored")
        done = session.receive(timeout=2).event
        assert done.status == "ok"
        assert done.disposition == (None if verdict == "speak" else "ignored")


@pytest.mark.parametrize("two_layer", [False, True])
def test_acoustic_pcm_embedder_uses_the_connectors_expected_donor_tap(two_layer):
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    from training_suite.training.omni_encoder_bridge import BridgeOutput

    class Donor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj1 = torch.nn.Linear(1, 2, bias=False)
            self.proj2 = torch.nn.Linear(2, 3, bias=False)
            self.proj1.weight.data.fill_(2)
            self.proj2.weight.data.fill_(3)

        def forward(self, *, input_features, feature_lens, return_dict):
            assert feature_lens.tolist() == [2] and return_dict
            return self.proj2(self.proj1(input_features.t()))

    class Connector(torch.nn.Module):
        def __init__(self):
            super().__init__()
            if two_layer:
                self.input_projection = torch.nn.Linear(1, 2, bias=False)
                self.input_projection.weight.data.fill_(2)
            self.projection = torch.nn.Linear(2, 1, bias=False)
            self.projection.weight.data.fill_(1)

        def forward(self, features):
            assert torch.is_inference_mode_enabled()
            if two_layer:
                features = self.input_projection(features)
            return BridgeOutput(self.projection(features), torch.ones(features.shape[:2], dtype=torch.bool))

    def extract(waveforms, *, sampling_rate, **options):
        assert sampling_rate == AUDIO_SAMPLE_RATE and options["truncation"] is False
        wave = waveforms[0]
        assert wave.dtype == np.float32 and wave.shape == (640,)
        samples = torch.from_numpy(wave[::320].copy())
        return SimpleNamespace(input_features=samples.reshape(1, 1, -1), attention_mask=torch.ones((1, 2)))

    start = (-32_768).to_bytes(2, "little", signed=True)
    end = (16_384).to_bytes(2, "little", signed=True)
    pcm = (start * (INPUT_FRAME_BYTES // 2)) + (end * (INPUT_FRAME_BYTES // 2))
    cancelled = Event()
    embed = qwen_pcm_embedder(extract, Donor(), Connector())
    output = embed(pcm, cancelled)
    assert output.embeddings.tolist() == [[[-4.0], [2.0]]]
    assert output.attention_mask.tolist() == [[True, True]]
    cancelled.set()
    assert embed(pcm, cancelled) is None


def test_acoustic_buffer_can_retry_ingress_after_a_bounded_commit():
    staged = Event()
    messages = [{"role": "user", "content": "Fixture."}]

    def embed(pcm, _cancelled):
        staged.set()
        assert pcm == bytes(INPUT_FRAME_BYTES)
        return object()

    def run(_messages, *, media, cancelled, await_commit):
        if await_commit():
            assert media is not None and not cancelled.is_set()
        yield from ()

    frame = bytes(INPUT_FRAME_BYTES)
    with AcousticTurnSession(run, embed, max_input_frames=1) as session:
        with pytest.raises(ValueError, match="20 ms"):
            session.append_audio(8, frame[:-1])
        session.append_audio(8, frame)
        with pytest.raises(ValueError, match="contiguous"):
            session.append_audio(10, frame)
        with pytest.raises(BufferError, match="buffer is full"):
            session.append_audio(9, frame)
        with pytest.raises(ValueError, match="buffered audio frame"):
            session.speech_stopped(messages, through_seq=9)
        generation = session.speech_stopped(messages, through_seq=8)
        assert staged.wait(2) and session.commit(generation)
        session.append_audio(9, frame)
        assert session.receive(timeout=2).generation == generation

    with pytest.raises(RuntimeError, match="session is closed"):
        session.append_audio(10, frame)


def test_rolling_capture_keeps_frames_after_the_staged_boundary():
    messages = [{"role": "user", "content": ""}]
    frames = [bytes([n]) * INPUT_FRAME_BYTES for n in range(7)]
    with AcousticTurnSession(lambda *_a, **_k: iter(()), lambda *_: object(), max_input_frames=3) as session:
        for seq in range(4):
            session.append_audio(seq, frames[seq], rolling=True)
        assert session.input_span(1, 3) == b"".join(frames[1:4])
        generation = session.speech_stopped(messages, through_seq=2)
        session.append_audio(4, frames[4], rolling=True)
        assert session.commit(generation)
        assert session.input_span(3, 4) == b"".join(frames[3:5])
        session.append_audio(5, frames[5], rolling=True)
        session.append_audio(6, frames[6], rolling=True)
        assert session.input_span(4, 6) == b"".join(frames[4:7])


def test_trace_digests_only_the_committed_audio_snapshot(caplog):
    caplog.set_level(logging.INFO, logger="training_suite.sophon_acoustic_session.input_digest")
    messages = [{"role": "user", "content": ""}]
    frame, trailing = bytes(INPUT_FRAME_BYTES), b"\x12" * INPUT_FRAME_BYTES
    with AcousticTurnSession(lambda *_a, **_k: iter(()), lambda *_: object(), trace_input_digests=True) as session:
        session.append_audio(0, frame)
        discarded = session.speech_stopped(messages, through_seq=0)
        session.speech_started()
        assert not session.commit(discarded)
        session.append_audio(1, trailing)
        accepted = session.speech_stopped(messages, through_seq=0)
        assert session.commit(accepted)
    assert len(caplog.records) == 1
    trace = json.loads(caplog.records[0].message)
    assert trace.pop("session")
    assert trace == {"type": "trace.input.committed", "generation": accepted, "frames": 1,
                     "pcm_sha256": sha256(frame).hexdigest()}


def test_committed_pcm_trace_rejects_a_shared_directory(tmp_path):
    output = tmp_path / "shared"
    output.mkdir()
    output.chmod(0o755)
    with pytest.raises(ValueError, match="private output directory"):
        AcousticTurnSession(lambda *_a, **_k: iter(()), lambda *_: None, trace_input_pcm_dir=output)


def test_turn_timing_distinguishes_a_private_ready_draft_from_committed_pcm(caplog):
    from training_suite.models.native_turn import NativeAssistantTurn
    from training_suite.sophon_runtime import NativeSpeechFrame

    logger = "training_suite.sophon_acoustic_session.turn_timing"
    caplog.set_level(logging.INFO, logger=logger)

    def run(_messages, *, media, cancelled, await_commit):
        assert media is not None
        await_commit.trace_decode(0, {"prompt_tokens": 80, "generated_tokens": 32})
        if await_commit():
            assert not cancelled.is_set()
            yield NativeAssistantTurn("Private fixture phrase", ())
            yield NativeSpeechFrame(b"\0\0")
            yield NativeSpeechFrame(b"\0\1")
            yield NativeSpeechFrame(b"\0\2")

    with AcousticTurnSession(run, lambda *_: object(), trace_turn_timing=True) as session:
        session.append_audio(0, bytes(INPUT_FRAME_BYTES))
        generation = session.speech_stopped([{"role": "user", "content": ""}], through_seq=0)
        assert session.receive(timeout=0.02) is None
        assert session.commit(generation)
        for _ in range(5):
            assert session.receive(timeout=2).generation == generation
        assert session.playback_finished(generation)
        trace_id = session.turn_timing_trace_id
    traces = [json.loads(record.message) for record in caplog.records if record.name == logger]
    assert {row["session"] for row in traces} == {trace_id}
    assert {row["generation"] for row in traces} == {generation}
    decode = [row for row in traces if row["type"] == "trace.turn.decode"]
    assert decode == [{"type": "trace.turn.decode", "session": trace_id, "generation": generation,
                       "round": 0, "prompt_tokens": 80, "generated_tokens": 32}]
    phases = [row for row in traces if row["type"] == "trace.turn.timing"]
    assert all(set(row) == {"type", "session", "generation", "phase", "monotonic_ns"} for row in phases)
    assert "Private fixture phrase" not in str(traces)
    times = {row["phase"]: row["monotonic_ns"] for row in phases}
    assert len(times) == len(phases) == 10
    assert times["staged"] <= times["encode_start"] <= times["encode_end"] <= times["model_start"] <= times["reply_ready"]
    assert (times["committed"] <= times["first_reply"] <= times["first_public_text"]
            <= times["first_nonzero_pcm"] <= times["worker_done"])


def test_detached_interruption_uses_exact_audio_and_leaves_live_ring():
    captured = []

    def embed(pcm, _cancelled):
        captured.append(pcm)
        return object()

    messages = [{"role": "user", "content": ""}]
    frame, following = bytes(INPUT_FRAME_BYTES), b"\x12" * INPUT_FRAME_BYTES
    with AcousticTurnSession(lambda *_a, **_k: iter(()), embed) as session:
        session.append_audio(0, following)
        generation = session.speech_stopped_pcm(messages, frame)
        assert session.commit(generation)
        assert session.receive(timeout=2).generation == generation
        session.playback_finished(generation)
        generation = session.speech_stopped(messages, through_seq=0)
        assert session.commit(generation)
        assert session.receive(timeout=2).generation == generation
    assert captured == [frame, following]


def test_failed_operation_stays_failed_after_an_unrelated_success():
    from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall
    from training_suite.sophon_runtime import NativeToolResult, NativeTurnRuntime

    failed = NativeToolCall("one", "inspect", {"target": "unavailable"})
    unrelated = NativeToolCall("two", "inspect", {"target": "other"})
    repeated = NativeToolCall("three", "inspect", failed.arguments)
    fallback = NativeToolCall("four", "inspect", {"target": "replacement"})
    final = NativeAssistantTurn("The replacement is available.", ())
    drafts = iter([NativeAssistantTurn("", (call,)) for call in (failed, unrelated, repeated, fallback)] + [final])
    prompts = []

    class Backplane:
        def complete_turn(self, messages, **_options):
            prompts.append(messages)
            return next(drafts)

        def classify_conversation(self, _messages, choices, **_options):
            return "respond" if "respond" in choices else "accept"

    calls = []

    def dispatch(call, _cancelled):
        calls.append(call)
        if call == failed:
            return NativeToolResult(call, "error", {"retry_mode": "change_capability", "message": "Resource unavailable."})
        return NativeToolResult(call, "ok", {"available": True})

    tool = {"type": "function", "function": {"name": "inspect", "parameters": {
        "type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]}}}
    history = [{"role": "system", "content": "Answer spoken requests."},
               {"role": "user", "content": "An abandoned earlier request."},
               {"role": "assistant", "content": "That was yesterday."}, {"role": "user", "content": ""}]
    events = list(NativeTurnRuntime(Backplane()).run_committed_turn(
        history, media=SimpleNamespace(transcript_evidence="Inspect the current resource."),
        tools=[tool], dispatch=dispatch, speak=False, conversation_disposition=True, max_tool_rounds=None,
    ))
    assert calls == [failed, unrelated, fallback]
    assert "An abandoned earlier request." not in str(prompts[3])
    assert "Resource unavailable." in str(prompts[3])
    assert events[-1] == final


def test_repeated_failed_capability_can_use_an_available_alternative():
    from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall
    from training_suite.sophon_runtime import NativeToolResult, NativeTurnRuntime

    failed = NativeToolCall("first", "fetch", {"source": "missing"})
    repeated = [NativeToolCall(identifier, failed.name, failed.arguments) for identifier in ("second", "third")]
    search = NativeToolCall("search", "search", {"source": "current index"})
    corrected = NativeToolCall("corrected", "fetch", {"source": "found"})
    final = NativeAssistantTurn("I found and opened the resource.", ())
    drafts = iter([NativeAssistantTurn("", (call,)) for call in (failed, *repeated, search, corrected)] + [final])
    menus = []
    calls = []

    class Backplane:
        def complete_turn(self, _messages, *, tools, **_options):
            menus.append([tool["function"]["name"] for tool in tools])
            return next(drafts)

        def classify_conversation(self, _messages, choices, **_options):
            return "respond" if "respond" in choices else "accept"

    def dispatch(call, _cancelled):
        calls.append(call)
        if call == failed:
            return NativeToolResult(call, "error", {
                "retry_mode": "change_capability", "alternative_tools": ["search"],
                "message": "This source does not exist.",
            })
        return NativeToolResult(call, "ok", {"source": "found"})

    tools = [{"type": "function", "function": {"name": name, "parameters": {
        "type": "object", "properties": {"source": {"type": "string"}}, "required": ["source"],
    }}} for name in ("fetch", "search")]
    events = list(NativeTurnRuntime(Backplane()).run_committed_turn(
        [{"role": "system", "content": "Answer spoken requests."}, {"role": "user", "content": ""}],
        media=SimpleNamespace(transcript_evidence="Find and open the current resource."),
        tools=tools, dispatch=dispatch, speak=False, conversation_disposition=True, max_tool_rounds=None,
    ))
    assert menus[1:5] == [["fetch", "search"], ["fetch", "search"], ["search"], ["fetch", "search"]]
    assert calls == [failed, search, corrected]
    assert events[-1] == final


def test_task_progress_reminders_ride_existing_tool_continuations():
    from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall
    from training_suite.sophon_runtime import NativeSpeechFrame, NativeToolResult, NativeTurnRuntime

    final = "All six records are checked."
    calls = [NativeToolCall(str(index), "inspect", {"record": index}) for index in range(6)]
    drafts = iter([NativeAssistantTurn("", (call,)) for call in calls] + [NativeAssistantTurn(final, ())])
    reminders = []
    prompts = []
    spoken = []
    dispatched = []

    class Backplane:
        stable_native_prefix = True

        def complete_turn(self, messages, **_options):
            prompts.append(messages)
            return next(drafts)

        def classify_conversation(self, _messages, choices, **_options):
            return "respond" if "respond" in choices else "accept"

    class Speech:
        def frames(self, text, _language, *, cancelled):
            spoken.append(text)
            yield bytes([1, 0]) * 4

    def dispatch(call, _cancelled):
        dispatched.append(call)
        return NativeToolResult(call, "ok", {"checked": call.arguments["record"]})

    def observe(**event):
        if event["event"] == "task_progress_reminder":
            reminders.append(event["count"])

    tool = {"type": "function", "function": {"name": "inspect", "parameters": {
        "type": "object", "properties": {"record": {"type": "integer"}}, "required": ["record"],
    }}}
    events = list(NativeTurnRuntime(Backplane(), Speech()).run_committed_turn(
        [{"role": "system", "content": "Answer spoken requests."}, {"role": "user", "content": ""}],
        media=SimpleNamespace(transcript_evidence="Check these records and report the result."),
        tools=[tool], dispatch=dispatch, speak=True, conversation_disposition=True, max_tool_rounds=None,
        activity_observer=observe,
    ))
    assert reminders == [1]
    assert len(prompts) == 7
    assert "share one short sentence" in prompts[5][-1]["content"]
    assert "share one short sentence" not in prompts[6][-1]["content"]
    assert dispatched == calls
    assert spoken == [final]
    assert events[-1] == NativeSpeechFrame(bytes([1, 0]) * 4)


@pytest.mark.parametrize("accepted", [True, False])
@pytest.mark.parametrize("action", ["start", "update"])
def test_admitted_task_controls_close_only_when_the_worker_accepts_them(accepted, action):
    from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall
    from training_suite.sophon_runtime import NativeToolResult, NativeTurnRuntime

    arguments = {"action": action}
    if action == "update":
        arguments["task_id"] = "test-task"
    start = NativeToolCall("start", "background_task", arguments)
    final = "I queued the build." if accepted else "The worker did not accept the build."
    if accepted and action == "update":
        final = "I sent the change to the worker. The build is still running."
    premature = "The build is complete."
    drafts = [NativeAssistantTurn("", (start,))]
    if accepted:
        drafts.append(NativeAssistantTurn(premature, ()))
    drafts.append(NativeAssistantTurn(final, ()))
    drafts = iter(drafts)
    menus = []
    calls = []
    review_phases = []

    class Backplane:
        live_public_delivery_review = True

        def complete_turn(self, _messages, *, tools, **_options):
            menus.append([tool["function"]["name"] for tool in tools])
            return next(drafts)

        def review_live_address(self, _messages, **_options):
            return "addressed"

        def review_live_delivery(self, messages, **_options):
            evidence = json.loads(messages[-1]["content"])
            review_phases.append(evidence["phase"])
            if evidence["phase"] == "task_handoff":
                receipt = evidence["accepted_task_control"]
                assert receipt["action"] == action and receipt["receipt"]["accepted"] is True
                assert "remaining work" in messages[0]["content"]
                if evidence["proposed_speech"] == premature:
                    return "revise"
            return "speak"

        def classify_conversation(self, _messages, choices, **_options):
            return "respond" if "respond" in choices else "accept"

    class Speech:
        def frames(self, _text, _language, *, cancelled):
            yield b"\x01\x00"

    def dispatch(call, _cancelled):
        calls.append(call)
        data = {"accepted": accepted}
        if accepted:
            data.update({"task_id": "test-task"} if action == "start" else {"task": {"task_id": "test-task"}})
        return NativeToolResult(call, "ok", data)

    tools = [
        {"type": "function", "function": {"name": "background_task", "parameters": {
            "type": "object", "properties": {"action": {"type": "string"}, "task_id": {"type": "string"}},
            "required": ["action"],
        }}},
        {"type": "function", "function": {"name": "shell", "parameters": {"type": "object"}}},
    ]
    events = list(NativeTurnRuntime(Backplane(), Speech()).run_committed_turn(
        [{"role": "user", "content": ""}],
        media=SimpleNamespace(transcript_evidence="Run the build as a background task."),
        tools=tools, dispatch=dispatch, speak=True, conversation_disposition=True, max_tool_rounds=None,
    ))
    assert calls == [start]
    assert review_phases == ["admitted_task_control"] + (
        ["task_handoff", "task_handoff"] if accepted else ["task_continuation"]
    )
    assert "shell" in menus[0]
    assert not menus[1] if accepted else "shell" in menus[1]
    assert [event.text for event in events if isinstance(event, NativeAssistantTurn)] == ["", final]


@pytest.mark.parametrize("held_verdicts", [("revise", "revise"), ("quiet",)])
@pytest.mark.parametrize("prefaces", [True, False])
def test_held_public_closeout_continues_committed_task_with_receipts(held_verdicts, prefaces):
    from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall
    from training_suite.sophon_runtime import NativeSpeechFrame, NativeToolResult, NativeTurnRuntime

    action = NativeToolCall("one", "inspect", {})
    final = NativeAssistantTurn("The current file contains two records.", ())
    held = [NativeAssistantTurn("I still need to look.", ()) for _ in held_verdicts]
    drafts = iter([NativeAssistantTurn("", (action,)), *held, final])
    calls = []
    spoken = []
    prompts = []

    class Backplane:
        live_public_delivery_review = True

        def complete_turn(self, messages, **_options):
            prompts.append(messages)
            return next(drafts)

        def review_live_delivery(self, _messages, **_options):
            return next(verdicts)

        def classify_conversation(self, _messages, choices, **_options):
            return "respond" if "respond" in choices else "accept"

    class Speech:
        def frames(self, text, _language, *, cancelled):
            spoken.append(text)
            yield bytes([2 if text == final.text else 1, 0]) * 4

    def dispatch(call, _cancelled):
        calls.append(call)
        return NativeToolResult(call, "ok", {"records": 2})

    verdicts = iter(("act", *held_verdicts, "speak"))
    tool = {"type": "function", "function": {"name": "inspect", "parameters": {"type": "object"}}}
    events = list(NativeTurnRuntime(Backplane(), Speech(), speak_tool_prefaces=prefaces).run_committed_turn(
        [{"role": "system", "content": "Answer requests."}, {"role": "user", "content": ""}],
        media=SimpleNamespace(transcript_evidence="Inspect the current file and tell me what it contains."),
        tools=[tool], dispatch=dispatch, conversation_disposition=True, max_tool_rounds=None,
    ))
    assert calls == [action]
    assert final in events
    assert final.text in spoken
    assert [event.pcm for event in events if isinstance(event, NativeSpeechFrame)] == [bytes([2, 0]) * 4]
    assert "proposed closeout was held" in str(prompts[-1])
    assert '"records": 2' in str(prompts[-1])


def test_continuation_review_uses_committed_receipts_and_its_own_policy():
    from training_suite.sophon_public_delivery import public_delivery_prompt

    history = [
        {"role": "system", "content": "Answer spoken requests."},
        {"role": "user", "content": "Open the verified report."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "one", "function": {"name": "inspect", "arguments": {"path": "report.html"}}},
        ]},
        {"role": "tool", "name": "inspect", "tool_call_id": "one", "content": json.dumps({
            "status": "ok", "data": {"path": "report.html", "stdout": "verified " * 500},
        })},
    ]
    intake = public_delivery_prompt(history, 1, "Open the verified report.", "", (), "initial_reply")
    continuation = public_delivery_prompt(history, 1, "Open the verified report.", "", (), "task_continuation")
    assert "quiet" in intake[0]["content"]
    assert "quiet" not in continuation[0]["content"]
    receipt = json.loads(continuation[-1]["content"])["current_tool_results"][0]
    assert receipt["call"] == {"path": "report.html"}
    assert receipt["status"] == "ok"
    assert receipt["result"]["path"] == "report.html"
    assert len(receipt["result"]["stdout"]) < 250
