from collections import Counter
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/phosphor-prism"))

from fit_prism_receipt_adapter import (  # noqa: E402
    ACOUSTIC_CYCLE,
    balanced_expression_cycle,
    expression_eval,
    expression_sampling_kind,
    group_first_expression_indices,
    pin_non_expression_indices,
    reply_contrast,
)
from prism_expression_fit_data import ExpressionExample  # noqa: E402
from training_suite.models.qwen4_audio_backplane import Qwen4AudioInput  # noqa: E402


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
