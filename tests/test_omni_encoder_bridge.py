from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from types import SimpleNamespace

import pytest
from test_omni import OMNI_CONFIG, ORNITH_CONFIG, QWEN38_CONFIG

from training_suite.training.omni_encoder_bridge import (
    BRIDGE_SCHEMA,
    EncoderBridgeConfig,
    Qwen3AFinalProjectorConfig,
    audio_output_length,
    build_bridge_manifest,
    map_audio_gguf_tensor_name,
)


@pytest.mark.parametrize("pre_proj1", [False, True])
def test_concurrent_audio_encodings_capture_only_their_projector_input(pre_proj1):
    torch = pytest.importorskip("torch")
    from training_suite.training.omni_encoder_bridge import capture_audio_projector_input

    barrier = Barrier(2, timeout=3)

    class Encoder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.proj1 = torch.nn.Identity()
            self.proj2 = torch.nn.Identity()

        def forward(self, input_features, feature_lens, return_dict):
            barrier.wait()
            result = self.proj2(self.proj1(input_features))
            barrier.wait()
            return result

    encoder = Encoder()
    inputs = [torch.tensor([[index]]) for index in range(2)]
    with ThreadPoolExecutor(max_workers=2) as executor:
        calls = [executor.submit(capture_audio_projector_input, encoder, input_features=features,
                                 feature_lens=None, pre_proj1=pre_proj1) for features in inputs]
        assert all(call.result(timeout=5) is features for call, features in zip(calls, inputs))


def test_two_layer_native_projector_preserves_initial_projection_and_reloads(tmp_path):
    torch = pytest.importorskip("torch")
    from training_suite.training.omni_encoder_bridge import (
        Qwen3AFinalProjectorBridge, Qwen3ATwoLayerProjectorBridge,
        load_bridge_checkpoint, save_bridge_checkpoint,
    )

    donor = torch.nn.Linear(4, 6)
    final = Qwen3AFinalProjectorBridge(Qwen3AFinalProjectorConfig(source_width=6, target_width=8))
    expanded = Qwen3ATwoLayerProjectorBridge.from_final_projection(final, donor)
    features = torch.randn(1, 3, 4)
    mask = torch.tensor([[True, True, False]])
    expected = final(torch.nn.functional.gelu(donor(features)), mask)
    torch.testing.assert_close(expanded(features, mask).embeddings, expected.embeddings)
    expanded(features, mask).embeddings.sum().backward()
    assert expanded.input_projection.weight.grad is not None
    assert expanded.projection.weight.grad is not None
    save_bridge_checkpoint(tmp_path, expanded, manifest={})
    loaded = load_bridge_checkpoint(tmp_path, device="cpu", dtype=torch.float32)
    assert isinstance(loaded, Qwen3ATwoLayerProjectorBridge)
    assert loaded.config.to_dict()["architecture"] == "qwen3a-two-layer-projector"
    torch.testing.assert_close(loaded(features, mask).embeddings, expected.embeddings)


def test_qwen38_audio_bridge_manifest_preserves_the_language_trunk() -> None:
    manifest = build_bridge_manifest(
        text_config=QWEN38_CONFIG,
        omni_config=OMNI_CONFIG,
        target_source="manitcor/Qwen3.8-27B-Obliterated-E03",
    )

    assert manifest["schema"] == BRIDGE_SCHEMA
    assert manifest["target_language"]["frozen"] is True
    assert manifest["target_language"]["text_only_bypass"] is True
    assert "proj2" in manifest["omni_encoder"]["feature_entrypoint"]
    assert manifest["omni_encoder"]["thinker_required_after_export"] is False
    assert manifest["bridge"]["source_width"] == 1280
    assert manifest["bridge"]["target_width"] == 5120
    assert manifest["bridge"]["architecture"] == "qwen3a-final-projector"
    assert manifest["bridge"]["trainable_parameters"] == 6_558_720
    assert manifest["native_vision"]["policy"] == "retain-target-native-path"


def test_ornith_bridge_is_the_smaller_fallback() -> None:
    manifest = build_bridge_manifest(
        text_config=ORNITH_CONFIG,
        omni_config=OMNI_CONFIG,
        target_source="deepreinforce-ai/Ornith-1.5-9B",
    )

    assert manifest["bridge"]["target_width"] == 4096
    assert manifest["bridge"]["trainable_parameters"] == 5_246_976


@pytest.mark.parametrize(
    ("input_frames", "output_tokens"),
    ((0, 0), (1, 1), (8, 1), (9, 2), (99, 13), (100, 13), (101, 14), (200, 26)),
)
def test_audio_output_length_matches_qwen3_omni_deepstack(
    input_frames: int,
    output_tokens: int,
) -> None:
    assert audio_output_length(input_frames) == output_tokens


def test_bridge_rejects_non_audio_stage_one() -> None:
    with pytest.raises(ValueError, match="audio only"):
        EncoderBridgeConfig(source_width=2048, target_width=5120, modality="video")


def test_deployable_bridge_matches_qwen3a_final_projector_shape() -> None:
    config = Qwen3AFinalProjectorConfig(source_width=1280, target_width=5120)

    assert config.trainable_parameters == 6_558_720
    assert config.to_dict()["gguf_weight"] == "mm.a.mlp.2.weight"


def test_deployable_bridge_preserves_sequence_length() -> None:
    torch = pytest.importorskip("torch")
    from training_suite.training.omni_encoder_bridge import Qwen3AFinalProjectorBridge

    bridge = Qwen3AFinalProjectorBridge(
        Qwen3AFinalProjectorConfig(source_width=4, target_width=6)
    )
    output = bridge(
        torch.randn(2, 3, 4),
        torch.tensor([[1, 1, 1], [1, 0, 0]]),
    )

    assert output.embeddings.shape == (2, 3, 6)
    assert output.attention_mask.tolist() == [[True, True, True], [True, False, False]]
    assert torch.count_nonzero(output.embeddings[1, 1:]) == 0


@pytest.mark.parametrize(
    ("gguf_name", "transformers_name"),
    (
        ("a.conv2d.1.weight", "conv2d1.weight"),
        ("a.blk.7.attn_q.weight", "layers.7.self_attn.q_proj.weight"),
        ("a.blk.31.ffn_down.bias", "layers.31.fc2.bias"),
        ("a.blk.0.ln2.weight", "layers.0.final_layer_norm.weight"),
        ("a.post_ln.bias", "ln_post.bias"),
        ("mm.a.mlp.1.weight", "proj1.weight"),
        ("mm.a.mlp.2.bias", "proj2.bias"),
        ("a.position_embd.weight", None),
        ("v.blk.0.attn_q.weight", None),
    ),
)
def test_audio_projector_tensor_mapping(
    gguf_name: str,
    transformers_name: str | None,
) -> None:
    assert map_audio_gguf_tensor_name(gguf_name) == transformers_name


def test_torch_bridge_places_end_boundary_after_each_real_sequence() -> None:
    torch = pytest.importorskip("torch")
    from training_suite.training.omni_encoder_bridge import OmniAudioSequenceBridge

    config = EncoderBridgeConfig(source_width=4, target_width=6)
    bridge = OmniAudioSequenceBridge(config)
    features = torch.randn(2, 3, 4)
    mask = torch.tensor([[1, 1, 1], [1, 0, 0]])

    output = bridge(features, mask)

    assert output.embeddings.shape == (2, 5, 6)
    assert output.attention_mask.tolist() == [
        [True, True, True, True, True],
        [True, True, True, False, False],
    ]
    assert torch.equal(output.embeddings[1, 2], bridge.audio_end)
    assert torch.count_nonzero(output.embeddings[1, 3:]) == 0
    assert sum(parameter.numel() for parameter in bridge.parameters()) == config.trainable_parameters


def test_flat_audio_features_are_rebatched_with_the_reference_lengths() -> None:
    torch = pytest.importorskip("torch")
    from training_suite.training.omni_encoder_bridge import (
        omni_audio_output_lengths,
        pad_flat_audio_features,
    )

    frame_lengths = torch.tensor([9, 100])
    output_lengths = omni_audio_output_lengths(frame_lengths)
    flat = torch.arange(15 * 4, dtype=torch.float32).reshape(15, 4)

    padded = pad_flat_audio_features(flat, output_lengths)

    assert output_lengths.tolist() == [2, 13]
    assert padded.embeddings.shape == (2, 13, 4)
    assert padded.attention_mask.sum(dim=1).tolist() == [2, 13]


def test_padded_audio_features_are_packed_for_the_omni_encoder() -> None:
    torch = pytest.importorskip("torch")
    from training_suite.training.omni_encoder_bridge import pack_audio_feature_batch

    features = torch.arange(2 * 3 * 5, dtype=torch.float32).reshape(2, 3, 5)
    mask = torch.tensor(
        [[1, 1, 1, 1, 1], [1, 1, 0, 0, 0]],
        dtype=torch.long,
    )

    packed, lengths = pack_audio_feature_batch(features, mask)

    assert packed.shape == (3, 7)
    assert lengths.tolist() == [5, 2]
    assert torch.equal(packed[:, :5], features[0])
    assert torch.equal(packed[:, 5:], features[1, :, :2])


def test_checkpoint_contains_only_the_compact_bridge(tmp_path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from training_suite.training.omni_encoder_bridge import (
        OmniAudioSequenceBridge,
        load_bridge_checkpoint,
        save_bridge_checkpoint,
    )

    config = EncoderBridgeConfig(source_width=4, target_width=6)
    bridge = OmniAudioSequenceBridge(config)
    report = save_bridge_checkpoint(tmp_path, bridge)
    restored = load_bridge_checkpoint(tmp_path)

    assert report["frozen_model_weights_included"] is False
    assert report["state_tensors"] == len(bridge.state_dict())
    assert restored.config == config
    for name, value in bridge.state_dict().items():
        assert torch.equal(value, restored.state_dict()[name])


@pytest.mark.parametrize("mode", ["regular", "paired", "selective", "native_paired"])
def test_stage_one_wrapper_freezes_both_large_models_and_trains_bridge_only(mode) -> None:
    torch = pytest.importorskip("torch")
    from torch import nn
    from torch.nn import functional

    from training_suite.training.omni_encoder_bridge import (
        FrozenOmniAudioLanguageAdapter,
        OmniAudioSequenceBridge,
    )

    class FakeOmni(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.encoder_scale = nn.Parameter(torch.ones(1))

        def get_audio_features(self, **_kwargs):
            values = torch.arange(12, dtype=torch.float32).reshape(3, 4)
            return SimpleNamespace(last_hidden_state=values * self.encoder_scale)

    class FakeLanguage(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embeddings = nn.Embedding(32, 6)
            self.head = nn.Linear(6, 32, bias=False)

        def get_input_embeddings(self):
            return self.embeddings

        def forward(self, *, inputs_embeds=None, input_ids=None, attention_mask, labels=None, use_cache, logits_to_keep=None):
            assert use_cache is False
            assert attention_mask.dtype == torch.bool
            logits = self.head(inputs_embeds if input_ids is None else self.embeddings(input_ids))
            if logits_to_keep is not None:
                logits = logits.index_select(1, logits_to_keep)
            if labels is None:
                return SimpleNamespace(logits=logits)
            loss = functional.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]),
                labels[:, 1:].reshape(-1),
                ignore_index=-100,
            )
            return SimpleNamespace(loss=loss, logits=logits)

    bridge = OmniAudioSequenceBridge(EncoderBridgeConfig(source_width=4, target_width=6))
    adapter = FrozenOmniAudioLanguageAdapter(FakeOmni(), FakeLanguage(), bridge)
    reference = {"reference_input_ids": torch.tensor([[1, 2, 9, 4, 5], [0, 0, 0, 0, 0]]),
                 "reference_attention_mask": torch.tensor([[1, 1, 1, 1, 1], [1, 0, 0, 0, 0]], dtype=torch.bool),
                 "reference_labels": torch.tensor([[-100, -100, -100, -100, 5], [-100] * 5])} if mode in {"paired", "native_paired"} else {}
    batch = dict(
        input_features=torch.zeros(2, 4, 9),
        feature_attention_mask=torch.tensor(
            [[1] * 9, [1] + [0] * 8],
            dtype=torch.long,
        ),
        prefix_input_ids=torch.tensor([[1, 2], [3, 0]]),
        prefix_attention_mask=torch.tensor([[1, 1], [1, 0]]),
        suffix_input_ids=torch.tensor([[4, 5], [6, 7]]),
        suffix_attention_mask=torch.tensor([[1, 1], [1, 1]]),
        suffix_labels=torch.tensor([[4, 5], [6, 7]]),
        **reference,
    )
    result = adapter(**batch, selective_logits=mode in {"selective", "native_paired"})
    loss = result.loss
    if mode == "selective":
        assert torch.allclose(loss, adapter(**batch).loss)
    if mode == "native_paired":
        full = adapter(**batch)
        assert torch.allclose(loss, full.loss)
        assert torch.allclose(result.paired_text_loss, full.paired_text_loss)
    if mode in {"paired", "native_paired"}:
        assert torch.isfinite(result.paired_text_loss)
        loss = loss + result.paired_text_loss
    loss.backward()

    assert all(parameter.grad is None for parameter in adapter.omni_audio_encoder.parameters())
    assert all(parameter.grad is None for parameter in adapter.language_model.parameters())
    assert all(parameter.grad is not None for parameter in adapter.bridge.parameters())


def test_native_qwen35_prefix_cache_preserves_supervised_loss_and_bridge_gradient():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers.models.qwen3_5")
    from torch import nn
    from training_suite.training.omni_encoder_bridge import FrozenOmniAudioLanguageAdapter, OmniAudioSequenceBridge

    class Acoustic(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.ones(1))

        def get_audio_features(self, **_kwargs):
            return SimpleNamespace(last_hidden_state=torch.arange(8, dtype=torch.float32).reshape(2, 4) * self.scale)

    torch.manual_seed(42)
    config = transformers.Qwen3_5TextConfig(vocab_size=64, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_num_key_heads=2, linear_num_value_heads=2, linear_key_head_dim=16, linear_value_head_dim=16,
        linear_conv_kernel_dim=4, layer_types=["linear_attention", "full_attention"], pad_token_id=0)
    language = transformers.Qwen3_5ForCausalLM(config)
    bridge = OmniAudioSequenceBridge(EncoderBridgeConfig(source_width=4, target_width=64))
    adapter = FrozenOmniAudioLanguageAdapter(Acoustic(), language, bridge)
    batch = {"input_features": torch.zeros(1, 128, 9), "feature_attention_mask": torch.ones(1, 9, dtype=torch.bool),
             "prefix_input_ids": torch.randint(2, 64, (1, 96)), "prefix_attention_mask": torch.ones(1, 96, dtype=torch.bool),
             "suffix_input_ids": torch.tensor([[4, 5, 6]]), "suffix_attention_mask": torch.ones(1, 3, dtype=torch.bool),
             "suffix_labels": torch.tensor([[-100, 5, 6]])}
    before = adapter(**batch, selective_logits=True)
    gradients = torch.autograd.grad(before.loss, tuple(bridge.parameters()))
    adapter.native_prefix_cache_enabled = True
    with torch.autograd.graph.allow_mutation_on_saved_tensors():
        after = adapter(**batch, selective_logits=True)
        cached_gradients = torch.autograd.grad(after.loss, tuple(bridge.parameters()))
    assert len(adapter._native_prefix_cache[0]) == 64
    assert torch.allclose(before.logits, after.logits, atol=1e-5, rtol=1e-5)
    assert torch.allclose(before.loss, after.loss, atol=1e-6)
    assert all(torch.allclose(a, b, atol=1e-6, rtol=1e-5) for a, b in zip(gradients, cached_gradients))
