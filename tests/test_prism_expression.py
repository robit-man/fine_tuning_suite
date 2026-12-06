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
