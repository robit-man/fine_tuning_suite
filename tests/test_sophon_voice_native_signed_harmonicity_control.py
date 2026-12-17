"""Reflect the learned response while retaining native signed endpoints."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments' / 'sophon-voice'))
from native_harmonicity_control import HarmonicityControl, streaming_harmonicity_control
from native_signed_harmonicity_control import SignedHarmonicityControl


def test_signed_control_preserves_negative_warm_start_and_reflects_positive():
    torch.manual_seed(42)
    old = HarmonicityControl(hidden=16).eval()
    with torch.no_grad():
        old.output.weight.normal_(0., .02)
        old.output.bias.normal_(0., .02)
    new = SignedHarmonicityControl(hidden=16).eval()
    new.load_negative_response(old.state_dict())
    mel = torch.randn(1, 80, 24)
    pitch = torch.full((1, 1, 24), 18.)
    voice = torch.ones_like(pitch)
    command = torch.full_like(pitch, 4.)
    old_negative, old_noise = streaming_harmonicity_control(old, mel, pitch, voice, -command)
    negative, negative_noise = streaming_harmonicity_control(new, mel, pitch, voice, -command)
    positive, positive_noise = streaming_harmonicity_control(new, mel, pitch, voice, command)
    torch.testing.assert_close(negative, old_negative, atol=5e-7, rtol=1e-6)
    torch.testing.assert_close(negative_noise, old_noise)
    torch.testing.assert_close(positive - mel, mel - negative, atol=5e-7, rtol=1e-6)
    assert torch.equal(positive_noise, -negative_noise)
    zero, noise = streaming_harmonicity_control(new, mel, pitch, voice, torch.zeros_like(command))
    assert torch.equal(zero, mel) and not noise.any()
