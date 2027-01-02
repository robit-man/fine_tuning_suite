"""Regression checks for native multimodal prefill and cached rotary positions."""

from threading import Event
from types import SimpleNamespace

import pytest

from training_suite.models import qwen4_video_backplane
from training_suite.models.native_turn import NativeAssistantFormatError
from training_suite.models.qwen4_audio_backplane import (
    Qwen4AudioBackplane, Qwen4AudioInput, Qwen4SystemPrefixCache, _AssistantCodecTokenizer,
)
from training_suite.training.feature_alignment import fit_affine_ridge


torch = pytest.importorskip("torch")


@pytest.mark.parametrize(("body", "expected"), [
    (
        "\n<function=terminal_session>\n<parameter=action>read\n</parameter>\n"
        "<parameter=handle>\nterminal-one\n</parameter>\n</function>\n",
        "\n<function=terminal_session>\n<parameter=action>\nread\n</parameter>\n"
        "<parameter=handle>\nterminal-one\n</parameter>\n</function>\n",
    ),
    (
        "\n<function=shell>\n<parameter=command>\n  echo hello\n  echo world\n</parameter>\n</function>\n",
        "\n<function=shell>\n<parameter=command>\n  echo hello\n  echo world\n</parameter>\n</function>\n",
    ),
    (
        "\n<function=terminal_session>\n<parameter=action>read\n"
        "<parameter=handle>\nterminal-one\n</parameter>\n</function>\n",
        "\n<function=terminal_session>\n<parameter=action>read\n"
        "<parameter=handle>\nterminal-one\n</parameter>\n</function>\n",
    ),
])
def test_assistant_codec_accepts_inline_parameter_values_without_reencoding(body, expected):
    ids = [51, 52]

    def decode(actual):
        assert actual is ids
        return body

    tokenizer = _AssistantCodecTokenizer(SimpleNamespace(decode=decode))
    assert tokenizer.decode(ids) == expected


def test_qwen4_system_prefix_hit_preserves_projected_suffix_and_snapshot():
    class NativeCache:
        def __init__(self):
            self.length = 0
            self.state = torch.zeros(1)

        def get_seq_length(self):
            return self.length

    class Model:
        config = SimpleNamespace(model_type="qwen4_moe_text", ple_layer_ids=[0], hidden_size=2,
                                 max_position_embeddings=4096)

        def get_input_embeddings(self):
            return table

        def __call__(self, *, cache=None, input_ids=None, inputs_embeds=None, ple_input_ids=None, **options):
            state = NativeCache() if cache is None else cache
            source = input_ids if inputs_embeds is None else ple_input_ids
            if inputs_embeds is not None:
                assert inputs_embeds.shape == (1, 2, 2)
                assert inputs_embeds[0, 0].tolist() == [99, 99]
            state.length += source.shape[1]
            state.state.add_(source.sum())
            return SimpleNamespace(cache=state, logits=state.state.clone())

    table = torch.nn.Embedding(32, 2)
    tokenizer = SimpleNamespace(tokenize_segment=lambda tag, **_: [17] if tag == "<|audio_pad|>" else [24])
    backplane = Qwen4AudioBackplane(Model(), tokenizer, None, None)
    snapshot = Qwen4SystemPrefixCache()
    ids = torch.ones(1, 1026, dtype=torch.long)
    embeds = torch.full((1, 1026, 2), 99.)
    packed = Qwen4AudioInput(ids, embeds, system_prefix_tokens=1024)

    first, reused, built = backplane._prefill_with_system_cache(packed, snapshot)
    assert (reused, built) == (0, 1024)
    assert first.cache.get_seq_length() == 1026
    second, reused, built = backplane._prefill_with_system_cache(packed, snapshot)
    assert (reused, built) == (1024, 0)
    assert torch.equal(first.logits, second.logits)
    assert snapshot.state.get_seq_length() == 1024 and snapshot.state.state.item() == 1024

    warmed = Qwen4SystemPrefixCache()
    assert backplane.warm_system_prefix(Qwen4AudioInput(ids, system_prefix_tokens=1024), warmed) == 1024
    warm_reply, reused, built = backplane._prefill_with_system_cache(packed, warmed)
    assert (reused, built) == (1024, 0)
    assert torch.equal(first.logits, warm_reply.logits)

    changed = ids.clone()
    changed[0, 30] = 3
    # A temporary tool catalog can change the leading tokens. The subsequent
    # conversational turn must still reuse its exact original warmed snapshot.
    transient, reused, built = backplane._prefill_with_system_cache(
        Qwen4AudioInput(changed, system_prefix_tokens=1024), warmed, retain_existing_prefix=True,
    )
    assert (reused, built) == (0, 0)
    assert transient.logits.item() == first.logits.item() + 2
    next_reply, reused, built = backplane._prefill_with_system_cache(packed, warmed)
    assert (reused, built) == (1024, 0)
    assert torch.equal(next_reply.logits, first.logits)
    third, reused, built = backplane._prefill_with_system_cache(
        Qwen4AudioInput(changed, embeds, system_prefix_tokens=1024), snapshot,
    )
    assert (reused, built) == (0, 1024)
    assert third.logits.item() == first.logits.item() + 2

    # A task round with the exact prewarmed tool catalog can reuse its own
    # state without disturbing the conversational prefix or the acoustic tail.
    warmed.task_prefix = snapshot
    followup, reused, built = backplane._prefill_with_system_cache(
        Qwen4AudioInput(changed, embeds, system_prefix_tokens=1024), warmed, retain_existing_prefix=True,
    )
    assert (reused, built) == (1024, 0)
    assert torch.equal(followup.logits, third.logits)
    assert snapshot.state.get_seq_length() == warmed.state.get_seq_length() == 1024
    changed[0, 31] = 4
    _, reused, built = backplane._prefill_with_system_cache(
        Qwen4AudioInput(changed, system_prefix_tokens=1024), warmed, retain_existing_prefix=True,
    )
    assert (reused, built) == (0, 0)


@pytest.mark.parametrize(("visible", "expected"), [
    ("An eclipse happens when the Moon blocks the light of the Sun. The sky darkens.",
     "An eclipse happens when the Moon blocks the light of the Sun."),
    ("Here are a few practical steps to grow mint in a pot:\n\n1. ", None),
    ("Here are a few practical steps to grow mint in a pot:\n\n1. Find a pot with drainage. ", None),
])
def test_progressive_prefix_never_begins_a_second_unfinished_talker_segment(visible, expected):
    backplane = object.__new__(Qwen4AudioBackplane)
    backplane.tokenizer = object()
    backplane.parse_assistant_ids = lambda *_: {"content": visible, "tool_calls": []}
    assert backplane._speakable_sentence([]) == expected


def test_native_qwen4_stream_starts_with_complete_sentence_and_finishes_decode():
    backplane = object.__new__(Qwen4AudioBackplane)
    backplane.thinking_budget = backplane.sampling = None
    backplane.incremental_acoustic_speech = True
    sentence = "The garden is quiet and full of sunlight."
    reply = sentence + " The leaves are still."
    backplane.tokenizer = SimpleNamespace(decode=lambda *_args, **_options: reply)
    backplane.pack = lambda *_args, **_options: None
    partial = {1: "The gard", 2: "The garden ", 3: sentence + " ", 4: reply}
    backplane.parse_assistant_ids = lambda tokens, _: {"content": partial[tokens[-1]], "tool_calls": []}

    def generate(_packed, *, observe, **_options):
        for index in range(1, 5):
            assert observe(list(range(1, index + 1))) is False
        return [1, 2, 3, 4], True

    backplane.generate_token_ids = generate
    published = []
    turn = backplane.complete_turn([{"role": "user", "content": "Describe the garden."}], max_new_tokens=8,
                                   cancelled=Event(), on_speech_prefix=published.append)
    assert published == [sentence]
    assert turn.text == reply


@pytest.mark.parametrize("decision", ["reply", "tool", "ignore", "echo", "unconfirmed_repeat",
                                      "late_echo", "unrecognized_tool"])
def test_qwen4_private_direct_completion_keeps_disposition_and_native_actions(decision):
    from concurrent.futures import Future
    from training_suite.models.native_turn import NativeAssistantTurn, NativeToolCall

    backplane = object.__new__(Qwen4AudioBackplane)
    prepared, approved = [], []
    tool = {"type": "function", "function": {"name": "inspect", "parameters": {"type": "object"}}}
    caller = "Could you describe the garden?"
    media = SimpleNamespace(transcript_evidence=caller)
    if decision in {"late_echo", "unrecognized_tool"}:
        media = SimpleNamespace(transcript_evidence=None, transcript_future=Future())

    def complete(prompt, *, media, tools, audio_index, on_speech_prefix, **_options):
        assert audio_index == 1 and "participant in a live conversation" in prompt[0]["content"]
        assert tool in tools and any(entry["function"]["name"] == "conversation_disposition" for entry in tools)
        if decision == "unrecognized_tool":
            media.transcript_future.set_result(None)
        if decision in {"tool", "unrecognized_tool"}:
            return NativeAssistantTurn("", (NativeToolCall("call", "inspect", {}),))
        if decision == "ignore":
            return NativeAssistantTurn("", (NativeToolCall("control", "conversation_disposition", {"action": "ignore"}),))
        if decision == "late_echo":
            media.transcript_future.set_result(caller)
        if decision in {"echo", "late_echo"}:
            on_speech_prefix("Could you describe")
            return NativeAssistantTurn(caller, ())
        if decision == "unconfirmed_repeat":
            return NativeAssistantTurn("", (NativeToolCall(
                "control", "conversation_disposition", {"action": "repeat", "text": caller}),))
        on_speech_prefix("The garden")
        return NativeAssistantTurn("The garden is quiet.", ())

    backplane.complete_turn = complete
    turn = backplane.complete_direct_acoustic_turn([{"role": "system", "content": "Speak naturally."},
                                                   {"role": "user", "content": ""}],
                                                  media, [tool], 1, 32, Event(),
                                                  on_speech_prefix=prepared.append,
                                                  on_speech_approved=lambda: approved.append(True))
    assert approved == ([True] if decision == "reply" else [])
    if decision in {"echo", "unconfirmed_repeat", "late_echo", "unrecognized_tool"}:
        assert turn is None
        if decision == "late_echo":
            assert media.transcript_evidence == caller
    elif decision == "tool":
        assert turn.calls[0].name == "inspect"
    elif decision == "ignore":
        assert turn.disposition == "ignored"
    else:
        assert turn.text == "The garden is quiet."


def test_qwen4_private_draft_does_not_wait_for_or_approve_unfinished_recognition():
    from concurrent.futures import Future
    from training_suite.models.native_turn import NativeAssistantTurn

    backplane = object.__new__(Qwen4AudioBackplane)
    draft = NativeAssistantTurn("The garden is quiet.", ())
    backplane.complete_turn = lambda *_args, **_options: draft
    media = SimpleNamespace(transcript_future=Future())
    result = backplane.complete_direct_acoustic_turn(
        [{"role": "system", "content": "Speak naturally."}, {"role": "user", "content": ""}],
        media, [], 1, 32, Event(), defer_reference_review=True,
        on_speech_approved=lambda: pytest.fail("A private reply cannot be released before recognition"),
    )
    assert result == draft and not media.transcript_future.done()


def test_qwen4_classifies_a_completed_invalid_native_block_for_recovery():
    backplane = object.__new__(Qwen4AudioBackplane)
    backplane.thinking_budget = backplane.sampling = None
    backplane.tokenizer = SimpleNamespace(decode=lambda *_args, **_options: "malformed native block")
    backplane.pack = lambda *_args, **_options: None
    backplane.generate_token_ids = lambda *_args, **_options: ([9], True)

    def invalid_block(*args):
        raise ValueError("invalid tool-call function/parameter markup")

    backplane.parse_assistant_ids = invalid_block
    with pytest.raises(NativeAssistantFormatError):
        backplane.complete_turn([{"role": "user", "content": "Read this aloud."}], max_new_tokens=8, cancelled=Event())


def test_direct_acoustic_runtime_instructions_belong_to_the_system_role():
    pytest.importorskip("sophon_harness")
    from training_suite.sophon_speculative_response import LIVE_AUDIO_INSTRUCTION

    backplane = object.__new__(Qwen4AudioBackplane)
    backplane.native_duplex = True
    heard = {"role": "user", "content": "Is this the right garden?"}
    prompt, _, index = backplane.direct_acoustic_prompt(
        [{"role": "system", "content": "Speak naturally."}, heard], [], 1,
    )
    assert index == 1 and prompt[index] == heard
    assert LIVE_AUDIO_INSTRUCTION in prompt[0]["content"]


def test_projected_prefill_and_cache_keep_separate_token_and_rotary_positions():
    class RecordingModel:
        config = SimpleNamespace(model_type="qwen4_moe_text", ple_layer_ids=[0], hidden_size=2,
                                 max_position_embeddings=64)
        generation_config = SimpleNamespace(eos_token_id=3)

        def __init__(self):
            self.calls = []
            self.cache = object()

        def get_input_embeddings(self):
            return torch.nn.Embedding(32, 2)

        def __call__(self, **options):
            self.calls.append(options)
            score = torch.zeros(1, 1, 4)
            score[0, 0, 3 if len(self.calls) == 3 else 2] = 1
            return SimpleNamespace(logits=score, cache=self.cache)

    model = RecordingModel()
    tokenizer = SimpleNamespace(tokenize_segment=lambda segment, **_: [17] if segment == "<|audio_pad|>" else [24])
    backplane = Qwen4AudioBackplane(model, tokenizer, None, None)
    ids = torch.tensor([[1, 12, 12, 12, 12, 2]])
    positions = torch.tensor([[[0, 1, 1, 1, 1, 3]],
                              [[0, 1, 1, 2, 2, 3]],
                              [[0, 1, 2, 1, 2, 3]]])
    packed = Qwen4AudioInput(ids, torch.zeros(1, 6, 2), position_ids=positions,
                             rope_delta=torch.tensor([[-2]]))
    assert backplane.generate_token_ids(packed, max_new_tokens=5, cancelled=Event()) == ([2, 2], True)
    prefill, first_decode, second_decode = model.calls
    assert prefill["ple_input_ids"] is ids
    assert prefill["position_ids"] is positions
    assert first_decode["cache"] is second_decode["cache"] is model.cache
    assert first_decode["position_ids"].item() == 4
    assert second_decode["position_ids"].item() == 5


@pytest.mark.parametrize("effort, thinking", [(None, False), ("off", False), ("low", True)])
def test_qwen4_native_reasoning_control_sets_prompt_and_generated_body(effort, thinking):
    table = torch.nn.Embedding(32, 2)
    model = SimpleNamespace(
        config=SimpleNamespace(model_type="qwen4_moe_text", ple_layer_ids=[0], hidden_size=2,
                               max_position_embeddings=64),
        get_input_embeddings=lambda: table, generation_config=SimpleNamespace(eos_token_id=3),
    )
    tokenizer = SimpleNamespace(tokenize_segment=lambda segment, **_: [17] if segment == "<|audio_pad|>" else [24])
    expected_options = {"enable_thinking": thinking}
    if effort is not None:
        expected_options["reasoning_effort"] = effort

    def render(_messages, _tools, *, add_generation_prompt, **options):
        assert add_generation_prompt and options == expected_options
        return [1, 24] if thinking else [1, 24, 25]

    encoder = SimpleNamespace(render_tokens=render)
    backplane = Qwen4AudioBackplane(model, tokenizer, encoder, None, reasoning_effort=effort)
    backplane.prefill = lambda _: SimpleNamespace(logits=torch.tensor([[[0., 0., 0., 1.]]]))
    packed = backplane.pack([{"role": "user", "content": "Test."}])
    assert backplane.generate_token_ids(packed, max_new_tokens=2, cancelled=Event()) == (
        [24] if thinking else [], True,
    )


@pytest.mark.parametrize("thinking", [False, True])
def test_qwen4_defers_eos_only_inside_a_native_block(thinking):
    ids = {"<|audio_pad|>": 17, "<think>": 24, "</think>": 25, "<tool_call>": 26, "</tool_call>": 27}
    tokenizer = SimpleNamespace(tokenize_segment=lambda key, **_: [ids[key]])
    table = torch.nn.Embedding(32, 2)
    opener, closer = (24, 25) if thinking else (26, 27)

    def logits(values):
        scores = torch.full((1, 1, 32), -torch.inf)
        for token_id, score in values.items():
            scores[0, 0, token_id] = score
        return SimpleNamespace(logits=scores, cache=None)

    class Model:
        config = SimpleNamespace(model_type="qwen4_moe_text", ple_layer_ids=[0], hidden_size=2,
                                 max_position_embeddings=64)
        generation_config = SimpleNamespace(eos_token_id=[3, 4])

        def get_input_embeddings(self):
            return table

        def __call__(self, **options):
            token = options["input_ids"].item()
            by_token = {1: {20 if thinking else opener: 3}, opener: {20: 3},
                        20: {3: 9, 4: 8, closer: 4}, closer: {4: 9}}
            return logits(by_token[token])

    backplane = Qwen4AudioBackplane(Model(), tokenizer, None, None, think=thinking, defer_eos_in_native_blocks=True)
    packed = Qwen4AudioInput(torch.tensor([[1]]))
    traces = []
    generation = backplane.generate_token_ids(packed, max_new_tokens=5, cancelled=Event(), trace_decode=traces.append)
    assert generation == ([opener, 20, closer], True)
    assert generation == backplane.generate_token_ids(packed, max_new_tokens=5, cancelled=Event())
    timing, = traces
    assert timing["prompt_tokens"] == 1
    assert timing["generated_tokens"] == (2 if thinking else 3)
    assert timing["reasoning_tokens"] == (1 if thinking else None)
    assert timing["stop_reason"] == "eos"
    assert timing["prefill_started_ns"] <= timing["first_token_ns"] <= timing["decode_finished_ns"]
    if thinking:
        assert timing["first_token_ns"] <= timing["reasoning_closed_ns"] <= timing["decode_finished_ns"]
        traces.clear()
        generation = backplane.generate_token_ids(packed, max_new_tokens=1, cancelled=Event(), trace_decode=traces.append)
        assert generation == ([opener, 20], False)
        assert traces[0]["stop_reason"] == "budget"
        assert traces[0]["reasoning_closed_ns"] is None and traces[0]["reasoning_tokens"] == 1
    else:
        assert timing["reasoning_closed_ns"] is None
    backplane.defer_eos_in_native_blocks = False
    assert backplane.generate_token_ids(packed, max_new_tokens=5, cancelled=Event()) == ([opener, 20], True)


def test_affine_alignment_handles_nonaligned_feature_width_and_unseen_rows():
    source = torch.tensor([[[0., 0.], [1., 0.]], [[0., 1.], [1., 1.]]])
    expected_weight = torch.tensor([[1., 2., 3.], [-1., -2., 1.]])
    expected_bias = torch.tensor([4., 5., 6.])
    weight, bias = fit_affine_ridge(source, source @ expected_weight + expected_bias, relative_penalty=1e-6)
    test = torch.tensor([[.2, .7], [-.2, 1.3]])
    torch.testing.assert_close(test @ weight + bias, test @ expected_weight + expected_bias)


def test_video_only_tool_continuation_keeps_current_clip(monkeypatch):
    backplane = object.__new__(qwen4_video_backplane.Qwen4VideoBackplane)
    encoded = object(), object()
    clip = {"type": "video", "frames": [object()], "fps": 2}
    calls = []
    backplane._current_visual = backplane._visual_features = None
    backplane.geometry = backplane.formatter = None

    def encode(frames):
        calls.append(frames)
        return encoded

    def pack_rows(_backplane, _geometry, _formatter, messages, rows, grid, fps, **options):
        assert (rows, grid) == encoded and fps == 2 and options["audio"] is None
        return messages

    monkeypatch.setattr(qwen4_video_backplane, "pack_video_rows", pack_rows)
    backplane.encode_video = encode
    user = {"role": "user", "content": [{"type": "text", "text": "Read this sign"}, clip]}
    tool_message = {"role": "tool", "content": "A real result"}
    assert backplane.pack([user])[0]["content"][-1] == {"type": "video"}
    assert backplane.pack([user, {"role": "assistant", "content": ""}, tool_message])[-1] == tool_message
    assert calls == [clip["frames"]]
    with pytest.raises(ValueError, match="current user turn"):
        backplane.pack([user, tool_message, {"role": "user", "content": "A new turn"}])


def test_video_answer_labels_follow_expanded_native_media_prefix():
    prefix = [1, 6, 7, 8, 9, 3]
    table = torch.nn.Embedding(20, 2).requires_grad_(False)
    table.register_forward_hook(lambda *_args: _args[-1].requires_grad_())
    encoder = SimpleNamespace(render_tokens=lambda *args, **options: prefix.copy(),
                              render_tokens_and_labels=lambda *args, **options: (prefix + [4, 5], [-100] * 6 + [4, 5]))
    tokenizer = SimpleNamespace(tokenize_segment=lambda text, **opts: [7, 8, 9] if text.startswith("<|") else [10, 7, 8, 9])
    backplane = SimpleNamespace(encoder=encoder, tokenizer=tokenizer,
                                thinking_controls=lambda: {"enable_thinking": False},
                                audio_token_id=6,
                                model=SimpleNamespace(get_input_embeddings=lambda: table),
                                signature=SimpleNamespace(hidden_width=2, context_limit=32))
    formatter = SimpleNamespace(video_processor=SimpleNamespace(merge_size=2, temporal_patch_size=2),
                                replace_video_token=lambda *args: "native timestamped expansion")
    geometry = SimpleNamespace(get_rope_index=lambda ids, *args, **opts: (ids.clone(), None))
    rows = torch.randn(1, 2, requires_grad=True)
    audio = torch.randn(2, 2, requires_grad=True)
    packed = qwen4_video_backplane.pack_video_rows(backplane, geometry, formatter, [], rows,
                                                   torch.tensor([[1, 2, 2]]), 2, audio=audio, response="Test answer")
    assert packed.input_ids.tolist() == [[1, 6, 6, 10, 7, 8, 9, 3, 4, 5]]
    assert packed.labels.tolist() == [[-100] * 8 + [4, 5]]
    torch.testing.assert_close(packed.inputs_embeds[0, 1:3], audio)
    torch.testing.assert_close(packed.inputs_embeds[0, 5:6], rows)
    packed.inputs_embeds.sum().backward()
    torch.testing.assert_close(rows.grad, torch.ones_like(rows))
    torch.testing.assert_close(audio.grad, torch.ones_like(audio))


def test_image_media_type_and_embeddings_survive_acoustic_tool_continuation():
    table = torch.nn.Embedding(32, 2).requires_grad_(False)
    image = {"type": "image", "image": object()}
    pixels = torch.tensor([[2., 3.], [4., 5.]])
    acoustic = torch.tensor([[[7., 8.]]])
    seen = []

    def encode(still):
        seen.append(still)
        return pixels, torch.tensor([[1, 2, 4]])

    def rope(ids, modalities, *, image_grid_thw):
        assert modalities.tolist() == [[0, 0, 0, 1, 1, 0, 0]]
        assert image_grid_thw.tolist() == [[1, 2, 4]]
        return ids.expand(3, -1, -1), torch.tensor([[-1]])

    tokenizer = SimpleNamespace(tokenize_segment=lambda key, **_: {
        "<|audio_pad|>": [6], "<think>": [24], "<|vision_start|><|image_pad|><|vision_end|>": [7, 8, 9],
        "<|image_pad|><|image_pad|>": [8, 8],
    }[key])
    model = SimpleNamespace(config=SimpleNamespace(model_type="qwen4_moe_text", ple_layer_ids=[0], hidden_size=2,
                                                     max_position_embeddings=32), get_input_embeddings=lambda: table)
    formatter = SimpleNamespace(image_processor=SimpleNamespace(merge_size=2),
                                replace_image_token=lambda *_: "<|image_pad|><|image_pad|>")
    encoder = SimpleNamespace(render_tokens=lambda *_args, **_options: [1, 6, 7, 8, 9, 3])
    backplane = qwen4_video_backplane.Qwen4VideoBackplane(
        model, tokenizer, encoder, None, geometry=SimpleNamespace(get_rope_index=rope), formatter=formatter,
        encode_video=None, encode_image=encode,
    )
    media = SimpleNamespace(embeddings=acoustic, attention_mask=torch.tensor([[True]]))
    user = {"role": "user", "content": [image]}
    for history in ([user], [user, {"role": "assistant", "content": ""}, {"role": "tool", "content": "Verified"}]):
        packed = backplane.pack(history, media, audio_index=0)
        assert isinstance(packed, Qwen4AudioInput)
        assert not isinstance(packed, qwen4_video_backplane.Qwen4LayerwiseVideoInput)
        assert packed.input_ids.tolist() == [[1, 6, 7, 8, 8, 9, 3]]
        assert packed.rope_delta.item() == -1
        torch.testing.assert_close(packed.inputs_embeds[:, 1:2], acoustic)
        torch.testing.assert_close(packed.inputs_embeds[0, 3:5], pixels)
    assert seen == [image["image"]]


def test_retained_video_and_current_image_pack_in_native_order_without_reencoding():
    tokens = {"<|audio_pad|>": [6], "<think>": [24], "<|vision_start|><|image_pad|><|vision_end|>": [7, 8, 9],
              "<|vision_start|><|video_pad|><|vision_end|>": [7, 10, 9], "image rows": [8, 8],
              "timestamped video": [11, 7, 10, 9, 12, 7, 10, 9]}
    marker = {"audio": [6], "image": [7, 8, 9], "video": [7, 10, 9]}
    table = torch.nn.Embedding(32, 2)
    tokenizer = SimpleNamespace(tokenize_segment=lambda text, **_: tokens[text])
    model = SimpleNamespace(config=SimpleNamespace(model_type="qwen4_moe_text", ple_layer_ids=[0], hidden_size=2,
                                                     max_position_embeddings=64), get_input_embeddings=lambda: table)
    formatter = SimpleNamespace(image_processor=SimpleNamespace(merge_size=2),
                                video_processor=SimpleNamespace(merge_size=2, temporal_patch_size=2),
                                replace_image_token=lambda *_: "image rows", replace_video_token=lambda *_: "timestamped video")

    def render(messages, *_args, **_options):
        ids = [1]
        for message in messages:
            if isinstance(message["content"], list):
                for part in message["content"]:
                    ids.extend(marker.get(part["type"], []))
            ids.append(3)
        return ids

    vision_calls = []
    picture_rows = torch.tensor([[4., 5.], [6., 7.]])
    clip_rows = torch.tensor([[21., 22.], [23., 24.]])
    clip_taps = tuple(clip_rows + delta for delta in (10, 20, 30))

    def rope(ids, modality, *, image_grid_thw, video_grid_thw):
        assert image_grid_thw.tolist() == [[1, 2, 4]] and video_grid_thw.tolist() == [[2, 2, 2]]
        assert modality[0, [5, 9, 14, 15]].tolist() == [2, 2, 1, 1]
        return ids.expand(3, -1, -1), torch.tensor([[-2]])

    def encode_image(image):
        vision_calls.append(image)
        return picture_rows, torch.tensor([[1, 2, 4]])

    def unexpected_video(_frames):
        pytest.fail("a projected historical clip must not run through the vision tower again")

    backplane = qwen4_video_backplane.Qwen4VideoBackplane(
        model, tokenizer, SimpleNamespace(render_tokens=render), None,
        geometry=SimpleNamespace(get_rope_index=rope), formatter=formatter,
        encode_video=unexpected_video, encode_image=encode_image,
    )
    old = qwen4_video_backplane.ProjectedVisual("video", qwen4_video_backplane.LayerwiseVideoRows(clip_rows, clip_taps),
                                               torch.tensor([[2, 2, 2]]), 2., 3)
    earlier_audio = torch.tensor([[31., 32.], [33., 34.]])
    current_audio = torch.tensor([[[41., 42.]]])
    first = {"role": "user", "content": [{"type": "video", "_projected_visual": old}], "_projected_audio": earlier_audio}
    still = object()
    latest = {"role": "user", "content": [{"type": "image", "image": still}]}
    media = SimpleNamespace(embeddings=current_audio, attention_mask=torch.tensor([[True]]))
    for _ in range(2):
        packed = backplane.pack([first, latest], media, audio_index=1)
        assert packed.input_ids.tolist() == [[1, 6, 6, 11, 7, 10, 9, 12, 7, 10, 9, 3, 6, 7, 8, 8, 9, 3]]
        torch.testing.assert_close(packed.inputs_embeds[0, [1, 2, 5, 9, 12, 14, 15]],
                                   torch.cat((earlier_audio, clip_rows, current_audio[0], picture_rows)))
        assert packed.visual_positions.tolist() == [5, 9]
        for actual, expected in zip(packed.layer_residuals, clip_taps, strict=True):
            torch.testing.assert_close(actual, expected)
    assert vision_calls == [still]
    cached = backplane.conversation_visual(latest).for_history()
    assert cached.kind == "image" and cached.rows.device.type == "cpu"
    cached_latest = {"role": "user", "content": [{"type": "image", "_projected_visual": cached}],
                     "_projected_audio": current_audio[0]}
    next_packed = backplane.pack([first, cached_latest, {"role": "user", "content": "Compare the two scenes."}])
    assert next_packed.input_ids[0, :-1].tolist() == packed.input_ids[0].tolist()
    assert vision_calls == [still]


def test_omni_deepstack_projection_preserves_the_pooler_and_order_of_native_taps():
    rows = torch.arange(6).reshape(3, 2)
    output = SimpleNamespace(pooler_output=rows, deepstack_features=[rows + delta for delta in (10, 20, 30)])
    assert qwen4_video_backplane.vision_feature_rows(output) is rows
    combined = qwen4_video_backplane.vision_feature_rows(output, deepstack_count=3)
    for tap, expected in zip(combined.split(2, dim=-1), [rows, *output.deepstack_features], strict=True):
        torch.testing.assert_close(tap, expected)
    output.deepstack_features[-1] = rows[:2]
    with pytest.raises(ValueError, match="misaligned deepstack"):
        qwen4_video_backplane.vision_feature_rows(output, deepstack_count=3)


@pytest.mark.parametrize("size", [128, 256, 384])
def test_native_video_raster_reaches_processor_without_a_second_resize(size):
    from PIL import Image

    patches = torch.ones((1, 2))
    grid = torch.tensor([[1, size // 16, size // 16]])
    seen = []

    def process(*, videos, do_sample_frames, do_resize, return_tensors):
        seen.append(videos[0].shape)
        assert not do_sample_frames and not do_resize and return_tensors == "pt"
        return {"video_grid_thw": grid, "pixel_values_videos": patches}

    def vision(values, *, grid_thw):
        assert values.dtype == torch.bfloat16
        assert torch.equal(grid_thw, grid)
        return SimpleNamespace(pooler_output=values)

    frames = [Image.new("RGB", (256, 256)) for _ in range(2)]
    encode = qwen4_video_backplane.bind_video_encoder(vision, process, "cpu", frame_size=size)
    rows, actual = encode(frames)
    assert rows.shape == patches.shape
    assert torch.equal(actual, grid)
    assert seen == [(2, size, size, 3)]
