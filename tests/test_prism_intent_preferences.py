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


def test_acoustic_preference_masks_caller_frames_and_preserves_public_labels(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"))
    fitter = importlib.import_module("fit_prism_intent_preferences")
    acoustic = importlib.import_module("prism_spoken_intent_fit_data")
    from training_suite.models.qwen4_audio_backplane import Qwen4AudioInput

    pair = {
        "id": "quoted-action", "group": "development", "split": "train", "preferred_intent": "non_action",
        "acoustic_prefix_ids": [10, 17, 11],
        "chosen": {"suffix_ids": [12, 13, 14, 15], "public_labels": [-100, 13, 14, -100]},
    }
    row = fitter.expand_preference(pair, "chosen", acoustic=True)
    packed = Qwen4AudioInput(
        torch.tensor([[10, 17, 17, 17, 11, 12, 13, 14, 15]]), torch.randn(1, 9, 2),
        torch.tensor([[-100, -100, -100, -100, -100, 12, 13, 14, -100]]),
    )
    target = acoustic.public_acoustic_target(17, packed, row)
    assert target.input_ids.tolist() == [[10, 17, 17, 17, 11, 12, 13, 14]]
    assert target.labels.tolist() == [[-100, -100, -100, -100, -100, -100, 13, 14]]
    assert torch.equal(target.inputs_embeds, packed.inputs_embeds[:, :8])
    assert packed.labels[0, 5] == 12

    packed.labels[0, -1] = 15
    with pytest.raises(ValueError, match="changed the public preference target"):
        acoustic.public_acoustic_target(17, packed, row)


def test_spoken_intent_word_screen_preserves_negation_and_number_signs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"))
    acoustic = importlib.import_module("prism_spoken_intent_fit_data")
    from transformers.models.whisper.english_normalizer import EnglishNumberNormalizer

    normalize = EnglishNumberNormalizer()
    request = acoustic.number_normalized_tokens("Add thirty-seven to twenty-six.", normalize)
    assert request == acoustic.number_normalized_tokens("Add 37 to 26.", normalize)
    assert request != acoustic.number_normalized_tokens("Do not add 37 to 26.", normalize)
    assert acoustic.number_normalized_tokens("minus twenty-three", normalize) == ["-23"]
    assert acoustic.number_normalized_tokens("twenty-three", normalize) == ["23"]
