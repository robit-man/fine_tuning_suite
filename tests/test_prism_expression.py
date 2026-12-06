from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
pytest.importorskip("safetensors")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/phosphor-prism"))

from fit_prism_receipt_adapter import expression_eval  # noqa: E402
from prism_expression_fit_data import ExpressionExample  # noqa: E402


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
