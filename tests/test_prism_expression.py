from collections import Counter
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import wave

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/phosphor-prism"))

from capture_prism_expression_preferences import (  # noqa: E402
    REVIEW_SCHEMA,
    SCHEMA,
    digest,
    load_reviewed_preferences,
    scheduled_acoustic_examples,
)
from fit_prism_receipt_adapter import (  # noqa: E402
    ACOUSTIC_CYCLE,
    answer_logits,
    balanced_expression_cycle,
    cache_acoustic_target,
    expression_eval,
    expression_sampling_kind,
    group_first_expression_indices,
    pin_expression_indices,
    instruction_echo_contrast,
    pin_non_expression_indices,
    reply_contrast,
    transcript_teacher_target,
)
import prepare_prism_expression_curriculum as curriculum  # noqa: E402
from prism_expression_fit_data import ExpressionExample, load_examples  # noqa: E402
from training_suite.models.qwen4_audio_backplane import Qwen4AudioInput  # noqa: E402


def test_split_caller_render_preserves_every_word_and_a_fixed_boundary(tmp_path, monkeypatch):
    words = {"Read this with unease.": b"\x01\x00", "Someone is behind the gate.": b"\x02\x00",
             "Give feedback.": b"\x03\x00"}
    heard = []

    def render(_worker, text, language, *, sample_rate):
        assert (language, sample_rate) == ("en", 16_000)
        heard.append(text)
        return words[text]

    monkeypatch.setattr(curriculum, "render_sophon_pcm16", render)
    path = tmp_path / "request.wav"
    quote = "Someone is behind the gate."
    digest = curriculum.write_request(None, f"Read this with unease. {quote}", path, quote=quote)
    assert heard == ["Read this with unease.", quote]
    assert digest == sha256(path.read_bytes()).hexdigest()
    with wave.open(str(path), "rb") as audio:
        assert audio.readframes(audio.getnframes()) == b"\x01\x00" + bytes(2 * 1280) + b"\x02\x00"
    heard.clear()
    curriculum.write_request(None, f"Read this with unease. {quote} Give feedback.", path, quote=quote)
    assert heard == ["Read this with unease.", quote, "Give feedback."]
    with wave.open(str(path), "rb") as audio:
        pause = bytes(2 * 1280)
        assert audio.readframes(audio.getnframes()) == pause.join(words[text] for text in heard)
    heard.clear()
    curriculum.write_request(None, f"{quote} Give feedback.", path, quote=quote)
    assert heard == [quote, "Give feedback."]
    with pytest.raises(ValueError, match="exact scene quote once"):
        curriculum.write_request(None, f"{quote} Give feedback. {quote}", path, quote=quote)


def test_grouped_validation_reports_samples_on_its_own_clock(monkeypatch, capsys):
    import fit_prism_receipt_adapter as fit

    monkeypatch.setattr(fit, "loss", lambda model, sample: sample)
    value, groups = fit.mixed_validation(None, {"typed": [1.0] * 7, "expression": [3.0] * 3}, update=144)
    assert value == 2.0
    assert groups == {"typed": 1.0, "expression": 3.0}
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert events == [{"phase": "validation", "update": 144, "done": done, "total": 10} for done in (0, 8, 10)]


@pytest.mark.parametrize("text_diagnostic", [False, True])
def test_paired_native_evaluation_uses_the_same_inputs_and_tools_from_parent_through_candidate(tmp_path, monkeypatch,
                                                                                            text_diagnostic):
    import eval_prism_expression_adapter as evaluate
    from training_suite import sophon_harness_session

    case = ExpressionExample("test-reading", "holdout", "neutral", 0, "input", b"pcm",
                             "Read this aloud. The latch clicked.", "The latch clicked.", "The latch clicked.")
    role_case = replace(case, name="test-quotation-perform", task="conversational_reply", role_contrast="test-quotation")
    tools = [{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}]
    tool_context = tmp_path / "tool-context.json"
    tool_context.write_text(json.dumps({"expression_tool_definitions": tools}))
    candidate = tmp_path / "adapter"
    candidate.write_bytes(b"candidate")
    candidate_digest = sha256(candidate.read_bytes()).hexdigest()
    profile = {"model": tmp_path, "qwen4": {"adapter": {"sha256": "parent-sha"}},
               "phosphor_harness": {}, "system_prompt": "Read aloud.", "max_new_tokens": 20}
    out = tmp_path / "report"
    monkeypatch.setattr(sys, "argv", [
        "eval_prism_expression_adapter.py", "--profile", str(tool_context), "--adapter", str(candidate),
        "--adapter-sha256", candidate_digest, "--base-renders", str(tool_context), "--base-screen", str(tool_context),
        "--pinned-tool-context", str(tool_context), "--cuda-memory-limit-mib", "10",
        *(["--transcript-only", "--role-contrast-only"] if text_diagnostic else ["--exact-transcript-control"]),
        "--out", str(out),
    ])
    monkeypatch.setattr(evaluate, "read_profile", lambda _: profile)
    monkeypatch.setattr(evaluate, "paired_corpus", lambda _: [case, role_case] if text_diagnostic else [case])
    monkeypatch.setattr(sophon_harness_session, "phosphor_live_prompt", lambda text: f"Voice session. {text}")

    response_model = object()
    state = "parent"
    calls = []
    projected_audio = object()

    def complete_turn(messages, *, media, tools, **_):
        calls.append((state, messages[0]["content"], messages[-1]["content"], media, tools))
        answer = "Have you heard the latch?" if state == "parent" else case.response
        return SimpleNamespace(text=answer, calls=())

    def load_profile(settings, memory):
        assert settings["qwen4"]["adapter"]["sha256"] == "parent-sha"
        metadata = {"native_attention_adapter_targets": ["layer"], "native_attention_adapter_sha256": "parent-sha"}
        return SimpleNamespace(model=response_model, complete_turn=complete_turn), lambda pcm, event: projected_audio, metadata

    def install_candidate(model, root, path, digest, *, replace_targets):
        nonlocal state
        assert model is response_model
        assert digest == candidate_digest and replace_targets == ["layer"]
        state = "candidate"

    monkeypatch.setattr(evaluate, "load_acoustic_stack", load_profile)
    monkeypatch.setattr(evaluate, "load_attention_adapter", install_candidate)
    evaluate.main()

    summary = json.loads((out / "summary.json").read_text())
    journal = [json.loads(line) for line in (out / "expression-attempts.jsonl").read_text().splitlines()]
    assert summary["conditions"]["expression_attempts"] == len(journal)
    assert summary["conditions"]["sha256"]["parent_adapter"] == "parent-sha"
    if text_diagnostic:
        assert [arm for arm, *_ in calls] == ["parent", "candidate"]
        assert all(content == role_case.request and media is None and definitions == tools
                   for _, _, content, media, definitions in calls)
        assert [(item["id"], item["lane"]) for item in journal] == [(role_case.name, "transcript")] * 2
        assert summary["frozen"] is None and summary["adapted"] is None
        assert summary["exact_transcript_control"]["adapted"]["role_contrast"]["verbatim_performances"] == 1
        return
    assert [arm for arm, *_ in calls] == ["parent", "parent", "candidate", "candidate"]
    assert calls[0][1:] == calls[2][1:] and calls[1][1:] == calls[3][1:]
    assert calls[0][3] is projected_audio and calls[0][4] == tools
    assert calls[1][2] == case.request and calls[1][3] is None
    assert [(row["arm"], row["lane"]) for row in journal] == [
        ("frozen", "audio"), ("frozen", "transcript"), ("adapted", "audio"), ("adapted", "transcript"),
    ]
    assert summary["frozen"]["exact_words"] == 0 and summary["adapted"]["exact_words"] == 1


def test_first_checkpoint_snapshot_requires_completed_validation_and_preserves_its_bytes(tmp_path):
    from safetensors.numpy import save_file
    import numpy as np
    from snapshot_prism_checkpoint import digest, snapshot

    fit = tmp_path / "fit"
    fit.mkdir()
    recipe = fit / "recipe.json"
    recipe.write_text(json.dumps({"updates": 12, "profile_sha256": "parent"}))
    artifact = fit / "attention.safetensors"
    weights = {"adapter": np.ones(1, dtype=np.float32)}
    metadata = {"recipe_sha256": digest(recipe)}
    save_file(weights, artifact, metadata=metadata)
    steps = fit / "steps.jsonl"
    steps.write_text('{"step": 3}\n{"step": 4')
    first = tmp_path / "first"
    assert snapshot(fit, first, 4) is None
    assert not first.exists()
    steps.write_text('{"step": 3}\n{"step": 4, "validation_loss": 0.3, "validation_groups": {"typed": 0.3}}\n')
    receipt = snapshot(fit, first, 4)
    assert receipt["update"] == 4 and receipt["parent_profile_sha256"] == "parent"
    assert receipt["adapter_sha256"] == digest(first / artifact.name)

    save_file(weights, artifact, metadata={**metadata, "checkpoint_update": "8"})
    assert digest(first / artifact.name) != digest(artifact)
    with pytest.raises(ValueError, match="different validation update"):
        snapshot(fit, tmp_path / "wrong-update", 4)
    save_file(weights, artifact, metadata=metadata)
    with steps.open("a") as stream:
        stream.write('{"step": 7}\n')
    with pytest.raises(ValueError, match="could already have replaced"):
        snapshot(fit, tmp_path / "too-late", 4)
    save_file(weights, artifact, metadata={**metadata, "checkpoint_update": "4"})
    assert snapshot(fit, tmp_path / "explicit-update", 4)["update"] == 4


def test_finished_snapshot_seals_the_selected_update_and_checks_its_digest(tmp_path):
    import numpy as np
    from safetensors.numpy import save_file

    from snapshot_prism_checkpoint import digest, snapshot_best

    fit = tmp_path / "fit"
    fit.mkdir()
    recipe = fit / "recipe.json"
    recipe.write_text(json.dumps({"updates": 12, "profile_sha256": "parent"}))
    validations = [{"step": step, "validation_loss": loss, "validation_groups": {"typed": loss}}
                   for step, loss in ((4, .4), (8, .2), (12, .3))]
    (fit / "steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in validations))
    artifact = fit / "attention.safetensors"
    weights = {"adapter": np.ones(1, dtype=np.float32)}
    metadata = {"recipe_sha256": digest(recipe), "checkpoint_update": "8"}
    save_file(weights, artifact, metadata=metadata)
    selected = tmp_path / "selected"
    assert snapshot_best(fit, selected) is None

    summary = fit / "summary.json"
    completed = {"completed_updates": 12, "recipe_sha256": digest(recipe), "best_validation_loss": .2,
                 "adapter_sha256": digest(artifact)}
    summary.write_text(json.dumps({**completed, "completed_updates": 8}))
    with pytest.raises(ValueError, match="completed fit"):
        snapshot_best(fit, selected)
    summary.write_text(json.dumps(completed))
    receipt = snapshot_best(fit, selected)
    assert receipt["update"] == 8
    assert receipt["validation"] == validations[1]
    assert receipt["adapter_sha256"] == digest(selected / artifact.name)
    assert receipt["completed_fit"] == {"updates": 12, "summary_sha256": digest(summary),
                                        "adapter_sha256": digest(artifact)}

    save_file({"adapter": weights["adapter"] + 1}, artifact, metadata=metadata)
    with pytest.raises(ValueError, match="digest differs"):
        snapshot_best(fit, tmp_path / "changed")
    assert not (tmp_path / "changed").exists()


def test_role_contrast_admission_preserves_both_roles_and_their_split(tmp_path, monkeypatch):
    examples = curriculum.load_role_contrasts(ROOT / "experiments/phosphor-prism/quotation_role_scenes.json")
    scene_ids = {"quote-low-tide", "quote-bakery-kettle", "quote-loose-bicycle-chain", "quote-square-lights"}
    examples = [example for example in examples if example.role_contrast in scene_ids]
    assert len(examples) == 8

    def request(_worker, _text, path):
        with wave.open(str(path), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            audio.writeframes(sha256(path.name.encode()).digest())
        return sha256(path.read_bytes()).hexdigest()

    def response(worker, text, path):
        return {"file": path.name, "text": text, "waveform_sha256": request(worker, text, path)}

    monkeypatch.setattr(curriculum, "write_request", request)
    monkeypatch.setattr(curriculum, "render", response)
    renders = tmp_path / "renders"
    curriculum.prepare(None, renders, "voice", examples, (0, 2, 4), {})
    manifest = renders / "summary.json"
    report = json.loads(manifest.read_text())
    screen = {"curriculum": {"groups": [
        {"id": group["id"], "split": group["split"], "style": group["style"], "input_sha256": group["request_sha256"],
         "request": {"expected": group["spoken_request"], "wer": int(group["id"] == "quote-low-tide-review")},
         "targets": {level: {"expected": group["verbatim"], "wer": 0, "audio_sha256": asset["waveform_sha256"]}
                     for level, asset in group["variants"].items()}}
        for group in report["groups"]
    ]}}
    receipt = tmp_path / "screen.json"
    receipt.write_text(json.dumps(screen))
    admitted = load_examples(manifest, receipt)
    assert {example.name for example in admitted["train"]} == {"quote-bakery-kettle-perform", "quote-bakery-kettle-review"}
    examples = [example for example in admitted["train"] if example.level == 0]
    replies = iter((SimpleNamespace(calls=(), text=examples[0].response),
                    SimpleNamespace(calls=(SimpleNamespace(name="web_search"),), text="")))
    backplane = SimpleNamespace(complete_turn=lambda *args, **kwargs: next(replies))
    evaluation = expression_eval(backplane, {"system_prompt": "Reply.", "max_new_tokens": 32}, examples,
                                 {example.input_sha256: None for example in examples}, tmp_path / "evaluation.json")
    assert evaluation["role_contrast"] == {
        "scenes": 1, "perform_cases": 1, "verbatim_performances": 1, "review_cases": 1,
        "speakable_replies_to_review_requests": 0, "turns_with_unrequested_tools": 1,
    }
    report["groups"][1]["split"] = screen["curriculum"]["groups"][1]["split"] = "holdout"
    manifest.write_text(json.dumps(report))
    receipt.write_text(json.dumps(screen))
    with pytest.raises(ValueError, match="role contrast crosses splits"):
        load_examples(manifest, receipt)


def test_transcript_teacher_masks_disagreement_and_rejects_token_drift():
    logits = torch.tensor([[3.0, 0.0, -1.0], [0.0, 2.0, 3.0], [1.0, 0.0, 4.0]])
    labels = torch.tensor([0, 1, 2])
    positions, logp = transcript_teacher_target(logits, labels, labels.clone())
    assert positions.tolist() == [0, 2]
    torch.testing.assert_close(logp, logits[[0, 2]].log_softmax(-1))
    with pytest.raises(ValueError, match="answer tokens differ"):
        transcript_teacher_target(logits, labels, labels.flip(0))
    with pytest.raises(ValueError, match="nonfinite"):
        transcript_teacher_target(logits.fill_(float("nan")), labels, labels)


def test_host_acoustic_cache_preserves_tokens_embeddings_and_loss_inputs():
    embeddings = torch.randn(1, 4, 3, requires_grad=True)
    ids = torch.tensor([[2, 3, 4, 5]])
    labels = torch.tensor([[-100, -100, 4, 5]])
    packed = Qwen4AudioInput(ids, embeddings, labels)
    sample = cache_acoustic_target(packed)
    torch.testing.assert_close(sample.inputs_embeds, embeddings)
    assert sample.inputs_embeds.device.type == "cpu" and not sample.inputs_embeds.requires_grad

    class Model:
        def get_input_embeddings(self):
            return SimpleNamespace(weight=torch.empty(1))

        def __call__(self, inputs_embeds, ple_input_ids, use_cache, logits_to_keep):
            torch.testing.assert_close(inputs_embeds, embeddings)
            torch.testing.assert_close(ple_input_ids, ids)
            assert not use_cache and logits_to_keep.tolist() == [1, 2]
            return SimpleNamespace(logits=torch.zeros(1, 2, 6))

    logits, targets = answer_logits(SimpleNamespace(model=Model()), sample)
    assert logits.shape == (2, 6) and targets.tolist() == [4, 5]


def test_conversational_reply_cannot_change_the_fixed_word_gate(tmp_path):
    fixed = ExpressionExample("reading", "holdout", "neutral", 0, "a", b"",
                              "Say these words.", "It is blue.", "It is blue.")
    conversation = replace(fixed, name="conversation", task="conversational_reply")
    backplane = SimpleNamespace(complete_turn=lambda *a, **kw: SimpleNamespace(calls=(), text="It is blue."))
    report = expression_eval(backplane, {"system_prompt": "Reply.", "max_new_tokens": 32},
                             [fixed, conversation], {"a": None}, tmp_path / "evaluation.json")
    assert report["cases"] == 2
    assert report["fixed_word_cases"] == report["exact_words_and_cues"] == 1
    assert report["conversational_cases"] == 1
    assert report["rows"][1]["wer"] == 0


def test_reply_contrast_keeps_only_the_earliest_divergent_tokens():
    shared = torch.tensor([[2, 3, 4, 5]])
    positive_ids = torch.cat((shared, torch.tensor([[9, 12, 13]])), dim=1)
    negative_ids = torch.cat((shared, torch.tensor([[10, 14, 15]])), dim=1)
    positive = Qwen4AudioInput(positive_ids, labels=torch.tensor([[-100, -100, -100, 5, 9, 12, 13]]))
    negative = Qwen4AudioInput(negative_ids, labels=torch.tensor([[-100, -100, -100, 5, 10, 14, 15]]))
    direct, echo = reply_contrast(positive, negative, tokens=2)
    assert direct.labels.tolist() == [[-100, -100, -100, -100, 9, 12, -100]]
    assert echo.labels.tolist() == [[-100, -100, -100, -100, 10, 14, -100]]
    assert direct.input_ids is positive_ids
    with pytest.raises(ValueError, match="different prefixes"):
        reply_contrast(positive, replace(negative, input_ids=negative_ids + 1), tokens=2)


def test_quotation_training_alternatives_use_only_the_other_role_from_the_same_scene():
    from fit_prism_receipt_adapter import opposite_role_replies

    first = ExpressionExample("gate-perform", "train", "neutral", 0, "first", b"pcm", "Say this. Close the gate.",
                              "Close the gate.", "Close the gate.", "conversational_reply", "gate")
    review = replace(first, name="gate-review", input_sha256="second", request="What kind of line is this? Close the gate.",
                     verbatim="It gives an instruction.", response="It gives an instruction.")
    retake = replace(first, level=2, response="[breath] Close the gate.")
    assert opposite_role_replies([first, review, retake]) == {
        "gate-perform": "It gives an instruction.", "gate-review": "Close the gate.",
    }
    with pytest.raises(ValueError, match="training recordings"):
        opposite_role_replies([first, replace(review, split="holdout")])
    with pytest.raises(ValueError, match="two distinct responses"):
        opposite_role_replies([first])


def test_quotation_transcript_training_keeps_tools_and_applies_the_role_contrast(monkeypatch):
    import fit_prism_receipt_adapter as fitter

    sample = ExpressionExample("scene-perform", "train", "neutral", 0, "sample", b"pcm",
                               "Read the line. The door closed.", "The door closed.", "[quiet] The door closed.",
                               "conversational_reply", "scene")
    tools = [{"type": "function", "function": {"name": "lookup"}}]
    captured = []
    answers = {sample.response: [8, 11, 19, 20], sample.verbatim: [11, 19, 20],
               "It sets a mood.": [11, 25, 34]}

    def pack(_backplane, prompt, item, supplied, *, response=None):
        answer = item.response if response is None else response
        assert prompt == "Read naturally." and item is sample and supplied is tools
        captured.append(answer)
        labels = torch.tensor(answers[answer])
        return torch.cat((torch.tensor([1, 2, 3]), labels))[None, :], torch.arange(2, 2 + len(labels)), labels

    monkeypatch.setattr(fitter, "pack_expression_transcript", pack)
    result = fitter.expression_transcript_target(
        object(), "Read naturally.", sample, tools, "expression_text/controls", "It sets a mood.", tokens=1,
    )
    direct, opposite = result.contrast

    assert result.no_tool_target and result.role_preference
    assert captured == [sample.response, sample.verbatim, "It sets a mood."]
    assert result.sample[2].tolist() == [8, 11, 19, 20]
    assert direct[1].tolist() == opposite[1].tolist() == [3]
    assert direct[2].tolist() == [19] and opposite[2].tolist() == [25]
    assert direct[0][:, :4].tolist() == opposite[0][:, :4].tolist()


def test_quotation_transcript_replay_retains_the_native_tools_and_answer(monkeypatch):
    import fit_prism_receipt_adapter as fitter

    sample = ExpressionExample("perform", "train", "neutral", 0, "sample", b"pcm", "Say this aloud. The gate closed.",
                               "The gate closed.", "The gate closed.")
    tools = [{"type": "function", "function": {"name": "lookup"}}]
    staged = object()

    def capture(_backplane, messages, supplied, name):
        assert supplied is tools and name == sample.name
        assert messages[-2:] == [{"role": "user", "content": sample.request},
                                {"role": "assistant", "content": sample.response}]
        return staged

    monkeypatch.setattr(fitter, "pack_text_history", capture)
    assert fitter.pack_expression_transcript(None, "Voice session.", sample, tools) is staged


def test_instruction_echo_contrast_uses_the_identical_acoustic_and_tool_prefix():
    messages = [
        {"role": "system", "content": "Answer the caller clearly.\n\nFollow the requested speaking style."},
        {"role": "user", "content": ""},
    ]
    media, schemas = object(), object()

    def packed(target):
        ids = torch.tensor([[2, 3, 4, *target]])
        return Qwen4AudioInput(ids, ids[..., None].float(), labels=torch.tensor([[-100, -100, -100, *target]]))

    def pack(prompt, audio, *, tools, response):
        assert prompt is messages and audio is media and tools is schemas
        assert response == "Follow the requested speaking style."
        return packed([8, 9, 10, 11, 12])

    direct, echo = instruction_echo_contrast(SimpleNamespace(pack=pack), messages, media,
                                            packed([5, 6, 7]), schemas, section=1, tokens=2)
    assert direct.input_ids.tolist() == [[2, 3, 4, 5, 6]]
    assert echo.input_ids.tolist() == [[2, 3, 4, 8, 9]]
    assert echo.labels.tolist() == [[-100, -100, -100, 8, 9]]
    assert torch.equal(direct.inputs_embeds[:, :3], echo.inputs_embeds[:, :3])


def test_preference_capture_only_admits_the_pinned_acoustic_train_slots():
    sample = ExpressionExample("scene", "train", "fear", 0, "recording", b"",
                               "React quietly.", "Stay close.", "Stay close.", "conversational_reply")
    schedule = {"updates": 4, "expression_slots": [
        {"step": 1, "bucket": "expression/fear_dialogue", "case": ["scene", 0], "recording_sha256": "recording"},
        {"step": 2, "bucket": "expression_tools/fear", "case": ["scene", 0], "recording_sha256": "recording"},
        {"step": 3, "bucket": "expression_text/fear", "case": ["scene", 0], "recording_sha256": "recording"},
        {"step": 4, "bucket": "expression/fear_dialogue", "case": ["scene", 0], "recording_sha256": "recording"},
    ]}
    assert scheduled_acoustic_examples([sample], schedule) == [(sample, False, [1, 4]), (sample, True, [2])]
    with pytest.raises(ValueError, match="screened training"):
        scheduled_acoustic_examples([replace(sample, split="holdout")], schedule)

    reading = replace(sample, task="fixed_reading")
    with pytest.raises(ValueError, match="schema-visible replay"):
        scheduled_acoustic_examples([reading], schedule)
    reading_schedule = {**schedule, "expression_slots": [row for row in schedule["expression_slots"]
                                                         if row["step"] != 2]}
    assert scheduled_acoustic_examples([reading], reading_schedule) == [(reading, False, [1, 4])]
    assert scheduled_acoustic_examples([reading], reading_schedule, tool_reading=True) == [(reading, True, [1, 4])]


def test_reviewed_native_tool_alternative_preserves_calls_and_training_identity(tmp_path):
    sample = ExpressionExample("scene", "train", "anger", 2, "recording", b"",
                               "Respond firmly.", "Please stop.", "Please stop.", "conversational_reply")
    pins = {"profile_sha256": "a", "expression_render_sha256": "b", "expression_screen_sha256": "c"}
    definitions = [{"type": "function", "function": {"name": "lookup_site"}}]
    recipe = {**pins, "expression_tool_definitions": definitions}
    capture = tmp_path / "observations.json"
    capture.write_text(json.dumps({
        "schema": SCHEMA, "split": "train", "pins": pins, "schema_definitions": definitions,
        "observations": [{"id": sample.name, "delivery_level": sample.level, "recording_sha256": sample.input_sha256,
                          "task": sample.task, "style": sample.style, "request": sample.request, "target": sample.response,
                          "status": "ok", "terminated": True, "public_text": "", "with_tools": True,
                          "proposed_calls": [{"name": "lookup_site", "arguments": {"name": "the journal"}}]}],
    }))
    review = tmp_path / "review.json"
    review.write_text(json.dumps({"schema": REVIEW_SCHEMA, "capture": {"path": capture.name, "sha256": digest(capture)},
                                  "selected": [{"observation": 0, "reason": "unrequested_tool"}]}))
    reviewed, source = load_reviewed_preferences(review, digest(review), [sample], recipe)
    assert source == digest(capture)
    call = reviewed["scene", 2, "recording", True]["tool_calls"][0]
    assert call["function"] == {"name": "lookup_site", "arguments": {"name": "the journal"}}
    assert load_reviewed_preferences(review, digest(review), [sample], recipe)[0] == reviewed
    with pytest.raises(ValueError, match="context changed"):
        load_reviewed_preferences(review, digest(review), [sample], {**recipe, "profile_sha256": "changed"})
    with pytest.raises(ValueError, match="screened training example"):
        load_reviewed_preferences(review, digest(review), [replace(sample, split="holdout")], recipe)


def test_balanced_cue_fit_retains_every_replay_lane_and_allocates_fear_and_anger():
    prior = ACOUSTIC_CYCLE + ("expression", "expression_tools") * 3 + ("expression_text",) * 2
    balanced = balanced_expression_cycle(prior)
    assert tuple(step.split("/")[0] for step in balanced) == prior * 6
    counts = Counter(balanced)
    assert [counts[f"expression/{affect}_reading"] for affect in ("fear", "anger")] == [5, 4]
    assert [counts[f"expression/{affect}_dialogue"] for affect in ("fear", "anger")] == [3, 3]
    assert all(counts[f"expression_tools/{bucket}"] == 6 for bucket in ("fear", "anger", "controls"))
    assert all(counts[f"expression_text/{bucket}"] == 4 for bucket in ("fear", "anger", "controls"))

    reading = SimpleNamespace(style="fear", task="fixed_reading")
    dialogue = SimpleNamespace(style="anger", task="conversational_reply")
    neutral = SimpleNamespace(style="neutral", task="fixed_reading")
    assert expression_sampling_kind("expression", reading) == "expression/fear_reading"
    assert expression_sampling_kind("expression", dialogue) == "expression/anger_dialogue"
    assert expression_sampling_kind("expression_tools", dialogue) == "expression_tools/anger"
    assert expression_sampling_kind("expression_text", neutral) == "expression_text/controls"


def test_recording_first_keeps_non_expression_samples_and_visits_each_voice_variant():
    def target(kind, recording=None):
        return SimpleNamespace(target_kind=kind, expression_recording=recording)

    train = [target("typed"), target("expression/fear_dialogue", "audio-a"),
             target("expression/fear_dialogue", "audio-a"), target("expression/fear_dialogue", "audio-b"),
             target("weather_first"), target("expression_tools/fear", "audio-a"),
             target("expression_tools/fear", "audio-c")]
    sampled = [0, 1, 5, 4, 2, 1, 0, 3, 6]
    actual = group_first_expression_indices(train, sampled, 4721)
    assert actual == group_first_expression_indices(train, sampled, 4721)
    assert [train[i].target_kind for i in actual] == [train[i].target_kind for i in sampled]
    assert [actual[i] for i in (0, 3, 6)] == [0, 4, 0]
    dialogue = [actual[i] for i in (1, 4, 5, 7)]
    assert [train[i].expression_recording for i in dialogue].count("audio-a") == 2
    assert len({train[i].expression_recording for i in dialogue[:2]}) == 2
    assert len({train[i].expression_recording for i in dialogue[2:]}) == 2
    assert {i for i in dialogue if train[i].expression_recording == "audio-a"} == {1, 2}
    assert {actual[2], actual[8]} == {5, 6}


def test_expression_corpus_growth_can_keep_identical_replay_indices():
    typed = SimpleNamespace(target_kind="typed", expression_recording=None)
    acoustic = SimpleNamespace(target_kind="weather_first", expression_recording=None)
    expression = SimpleNamespace(target_kind="expression/fear_dialogue", expression_recording="new-prompt")
    train = [typed, typed, acoustic, expression]
    reference = {"updates": 3, "fixed_non_expression_slots": [[1, 0], [2, 2]]}
    assert pin_non_expression_indices(train, [1, 2, 3], reference) == [0, 2, 3]
    with pytest.raises(ValueError, match="different replay lane"):
        pin_non_expression_indices(train, [1, 2, 3],
                                   {"updates": 3, "fixed_non_expression_slots": [[1, 2], [2, 2]]})


def test_role_pair_priority_aligns_roles_in_the_first_pass_without_changing_lanes():
    train = [SimpleNamespace(target_kind="typed", expression_recording=None, expression_role_pair=None)]
    for bucket, role in (("fear", "perform"), ("controls", "review")):
        for scene in (None, "one", "two"):
            train.append(SimpleNamespace(target_kind=f"expression_tools/{bucket}",
                                         expression_recording=f"{role}-{scene}", expression_role_pair=scene))
    indices = [0, 1, 4] * 6
    selected = group_first_expression_indices(train, indices, 4721, role_pairs_first=True)
    assert selected == group_first_expression_indices(train, indices, 4721, role_pairs_first=True)
    assert selected[::3] == [0] * 6
    assert [train[i].target_kind for i in selected] == [train[i].target_kind for i in indices]
    perform = [train[i].expression_role_pair for i in selected[1::3]]
    review = [train[i].expression_role_pair for i in selected[2::3]]
    assert perform[:2] == review[:2]
    for roles in (perform, review):
        assert set(roles[:2]) == {"one", "two"}
        assert roles[2] is None
        assert set(roles[3:6]) == {"one", "two", None}


def test_pinned_expression_case_preserves_replay_and_requires_matching_training_identity():
    replay = SimpleNamespace(target_kind="typed", expression_recording=None)
    fear = SimpleNamespace(target_kind="expression_text/fear", expression_recording="fear",
                           expression_case=("fear", 2))
    scene_text = SimpleNamespace(target_kind="expression_text/controls", expression_recording="scene",
                                 expression_case=("scene-perform", 0))
    scene_audio = SimpleNamespace(target_kind="expression_tools/controls", expression_recording="scene",
                                  expression_case=("scene-perform", 0))
    train = [replay, fear, scene_text, scene_audio]
    override = {"step": 2, "lane": "expression_text", "case": ["scene-perform", 0], "recording_sha256": "scene"}
    assert pin_expression_indices(train, [0, 1, 3], [override]) == [0, 2, 3]
    with pytest.raises(ValueError, match="repeated expression override step"):
        pin_expression_indices(train, [0, 2, 3], [override, override])
    for invalid in ({"step": 1}, {"lane": "expression_tools"}, {"recording_sha256": "unregistered"}):
        with pytest.raises(ValueError, match="does not match a training case"):
            pin_expression_indices(train, [0, 1, 3], [{**override, **invalid}])


def test_contextual_affect_loader_requires_pinned_words_and_complete_control_coverage(tmp_path):
    from prism_expression_fit_data import load_affect_selection_examples
    from training_suite.sophon_affect import GRADES, STYLES, split_affect

    audio = tmp_path / "requests"
    audio.mkdir()
    controls = [(style, grade) for style in STYLES for grade in GRADES] + [("neutral", "none")]
    registration, records, words, cases = [], [], [], []
    partitions = {"fit": controls, "internal-calibration": [("neutral", "none")], "separate-validation": controls}
    for partition_index, (partition, values) in enumerate(partitions.items()):
        for index, (style, grade) in enumerate(values):
            name = f"{partition}-{index}"
            path = audio / (name + ".wav")
            with wave.open(str(path), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(16000)
                out.writeframes((partition_index * 100 + index).to_bytes(2, "little"))
            request, plain = f"Request {name}.", f"Response {name}."
            response = plain if style == "neutral" else f"[affect={style}:{grade}] {plain}"
            registration.append({"id": name, "partition": partition, "style": style, "grade": grade,
                                 "request": request, "spoken_reply": plain, "response": response, "mode": "reading"})
            records.append({"id": name, "request": request, "status": "captured", "file": str(path), "sha256": digest(path)})
            words.append({"id": name, "reference": request, "input_sha256": digest(path), "word_error_rate": 0})
            cases.append({"id": name, "waveform_sha256": digest(path)})

    def write(name, data):
        path = tmp_path / name
        path.write_text(json.dumps(data))
        return path

    registration_path = write("registration.json", {"rows": registration})
    requests_path = write("requests.json", {"rows": records, "registration_sha256": digest(registration_path)})
    catalog_path = write("whisper-input.json", {"cases": cases})
    whisper_path = write("whisper.json", {"catalog_sha256": digest(catalog_path), "rows": words})
    admission_path = write("lexical-admission.json", {"accepted": [row["id"] for row in words], "rejected": []})
    files = [registration_path, requests_path, catalog_path, whisper_path, admission_path]
    evidence = tmp_path / "lexical-evidence.sha256"
    evidence.write_text("".join(f"{digest(path)}  {path}\n" for path in files))
    splits = load_affect_selection_examples(tmp_path, digest(evidence))
    assert {name: len(rows) for name, rows in splits.items()} == {"train": 37, "validation": 1, "holdout": 37}
    expressive = splits["train"][0]
    assert expressive.affect_enabled and "[affect=joy:light]" in expressive.messages("Speak naturally.")[0]["content"]
    assert "[affect=STYLE:GRADE]" not in expressive.messages("Speak naturally.")[0]["content"]
    assert split_affect(expressive.response)[0].style == "anger"
    assert split_affect(splits["holdout"][-1].response)[0] is None
    # A missed style in the held-out split must be retained and repaired before fitting.
    words[-2]["word_error_rate"] = 0.5
    write("whisper.json", {"catalog_sha256": digest(catalog_path), "rows": words})
    write("lexical-admission.json", {"accepted": [row["id"] for row in words if row["word_error_rate"] == 0],
                                    "rejected": [words[-2]["id"]]})
    evidence.write_text("".join(f"{digest(path)}  {path}\n" for path in files))
    with pytest.raises(ValueError, match="lacks admitted delivery controls"):
        load_affect_selection_examples(tmp_path, digest(evidence))


def test_balanced_learned_affects_keep_action_replay_and_cover_all_styles_and_grades():
    from fit_prism_receipt_adapter import balanced_affect_selection_cycle, affect_selection_bucket
    from training_suite.sophon_affect import STYLES, GRADES

    examples = [ExpressionExample(f"{style}-{grade}", "train", style, 2, "audio", b"", "Request", "Words.",
                                  f"[affect={style}:{grade}] Words.", "fixed_reading" if grade == "strong" else "conversational_reply", affect_enabled=True)
                for style in STYLES for grade in GRADES]
    examples.append(ExpressionExample("neutral", "train", "neutral", 2, "audio", b"", "Request", "Words.",
                                      "Words.", "conversational_reply", affect_enabled=True))
    base = ACOUSTIC_CYCLE + ("expression", "expression_tools") * 3 + ("expression_text",) * 2
    cycle = balanced_affect_selection_cycle(base, examples, 7, include_reading_tools=True)
    assert len(cycle) % len(base) == 0
    assert [category.split("/")[0] for category in cycle] == list(base) * (len(cycle) // len(base))
    for lane in ("expression", "expression_tools", "expression_text"):
        expected = {affect_selection_bucket(lane, sample) for sample in examples}
        assert {category for category in cycle if category.startswith(lane + "/")} == expected
