"""Use the existing Qwen3A tower and connector with native microphone PCM."""

from __future__ import annotations

from collections.abc import Callable
from threading import Event
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from training_suite.training.omni_encoder_bridge import BridgeOutput

AUDIO_SAMPLE_RATE = 16_000


def encode_qwen_waveform(waveform, extractor, encoder, *, pre_proj1: bool = False):
    """Capture the frozen donor features used by the affine or two-layer connector."""
    from training_suite.training.omni_encoder_bridge import (
        capture_audio_final_projector_input,
        pack_audio_feature_batch,
    )

    if waveform.ndim != 1 or not waveform.size:
        raise ValueError("expected a nonempty mono waveform")
    inputs = extractor(
        [waveform], sampling_rate=AUDIO_SAMPLE_RATE, return_tensors="pt", return_attention_mask=True,
        truncation=False, padding=True,
    )
    parameter = next(encoder.parameters())
    features, lengths = pack_audio_feature_batch(
        inputs.input_features.to(parameter.device, dtype=parameter.dtype),
        inputs.attention_mask.to(parameter.device),
    )
    if not pre_proj1:
        return capture_audio_final_projector_input(encoder, input_features=features, feature_lens=lengths)

    captured = []
    hook = encoder.proj1.register_forward_pre_hook(lambda _module, args: captured.append(args[0]))
    try:
        encoder(input_features=features, feature_lens=lengths, return_dict=True)
    finally:
        hook.remove()
    if len(captured) != 1:
        raise RuntimeError("donor did not execute the pretrained first projection exactly once")
    return captured[0]


def qwen_pcm_embedder(extractor, encoder, connector) -> Callable[[bytes, Event], BridgeOutput | None]:
    """Adapt a loaded Qwen3A extractor, encoder, and connector to the session."""
    import numpy as np
    import torch

    pre_proj1 = hasattr(connector, "input_projection")

    @torch.inference_mode()
    def embed(pcm: bytes, cancelled: Event) -> BridgeOutput | None:
        if cancelled.is_set():
            return None
        waveform = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32_768
        features = encode_qwen_waveform(waveform, extractor, encoder, pre_proj1=pre_proj1)
        if cancelled.is_set():
            return None
        parameter = next(connector.parameters())
        features = features.unsqueeze(0).to(device=parameter.device, dtype=parameter.dtype)
        return connector(features)

    return embed
