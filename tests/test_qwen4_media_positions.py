"""Regression checks for native multimodal prefill and cached rotary positions."""

from threading import Event
from types import SimpleNamespace

import pytest

from training_suite.models.qwen4_audio_backplane import Qwen4AudioBackplane, Qwen4AudioInput
from training_suite.training.feature_alignment import fit_affine_ridge


torch = pytest.importorskip("torch")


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


def test_affine_alignment_handles_nonaligned_feature_width_and_unseen_rows():
    source = torch.tensor([[[0., 0.], [1., 0.]], [[0., 1.], [1., 1.]]])
    expected_weight = torch.tensor([[1., 2., 3.], [-1., -2., 1.]])
    expected_bias = torch.tensor([4., 5., 6.])
    weight, bias = fit_affine_ridge(source, source @ expected_weight + expected_bias, relative_penalty=1e-6)
    test = torch.tensor([[.2, .7], [-.2, 1.3]])
    torch.testing.assert_close(test @ weight + bias, test @ expected_weight + expected_bias)
