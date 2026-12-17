"""The local retention component must preserve the frozen mapper and its clock."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments' / 'sophon-voice'))

from native_paired_pitch_streaming import fixed_causal_frames, receptive_frames
from native_pitch_retention import NativePitchRetention


def test_retention_preserves_zero_and_uses_only_causal_frames():
    torch.manual_seed(18)
    model = NativePitchRetention().eval()
    mel = torch.randn(1, 80, 32)
    pitch = torch.rand(1, 1, 32) * 12
    voice = torch.rand(1, 1, 32)
    command = torch.full_like(pitch, 4.)
    with torch.no_grad():
        assert torch.equal(model(mel, pitch, voice, command), model.base(mel, pitch, voice, command))
        torch.nn.init.normal_(model.output.weight, std=0.01)
        full = fixed_causal_frames(model, (mel, pitch, voice, command), receptive_frames(model))
        prefix = fixed_causal_frames(model, (mel[..., :20], pitch[..., :20], voice[..., :20], command[..., :20]), receptive_frames(model))
        assert torch.equal(full[..., :20], prefix)
        assert torch.equal(model(mel, pitch, voice, torch.zeros_like(command)), mel)
        assert all(not parameter.requires_grad for parameter in model.base.parameters())
