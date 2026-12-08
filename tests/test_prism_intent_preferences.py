import importlib
from pathlib import Path

import pytest


def test_public_preference_training_drops_only_padding_and_masks_reasoning(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"))
    fitter = importlib.import_module("fit_prism_intent_preferences")
    pair = {"id": "development", "group": "development", "split": "train", "preferred_intent": "action",
            "typed_prefix_ids": [10, 11], "chosen": {"suffix_ids": [12, 13, 14, 15], "public_labels": [-100, 13, 14, -100]}}
    sample = fitter.expand_preference(pair, "chosen")
    assert sample["input_ids"] == [10, 11, 12, 13, 14]
    assert sample["assistant_target_start"] == 3
    assert fitter.count_tokens(sample) == 2

    pair["chosen"]["public_labels"][0] = 12
    with pytest.raises(ValueError, match="unmasked native thinking"):
        fitter.expand_preference(pair, "chosen")
    with pytest.raises(ValueError, match="contiguous native supervision"):
        fitter.combine_target([10], [11, 12, 13, 14], [-100, 12, -100, 14], "broken")
