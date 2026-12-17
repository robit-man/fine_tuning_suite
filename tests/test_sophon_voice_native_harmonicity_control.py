"""The learned HNR control preserves native zero and causal endpoints."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments' / 'sophon-voice'))
from native_harmonicity_control import HarmonicityControl, streaming_harmonicity_control


def test_harmonicity_controls_are_causal_and_zero_is_exact():
    torch.manual_seed(27)
    model = HarmonicityControl(hidden=16).eval()
    mel = torch.randn(1, 80, 24)
    pitch = torch.full((1, 1, 24), 18.)
    voice = torch.ones_like(pitch)
    command = torch.full_like(pitch, 4.)
    changed, noise = streaming_harmonicity_control(model, mel, pitch, voice, command)
    assert torch.equal(changed, mel)
    torch.testing.assert_close(noise, torch.full((24,), -10.))
    with torch.no_grad():
        model.output.weight.normal_(0., .02)
    full, gain = streaming_harmonicity_control(model, mel, pitch, voice, command)
    partial, partial_gain = streaming_harmonicity_control(model, mel[..., :19], pitch[..., :19], voice[..., :19], command[..., :19])
    torch.testing.assert_close(full[..., :19], partial, atol=0., rtol=0.)
    torch.testing.assert_close(gain[:19], partial_gain, atol=0., rtol=0.)
    zero, zero_gain = streaming_harmonicity_control(model, mel, pitch, voice, torch.zeros_like(command))
    assert torch.equal(zero, mel) and not zero_gain.any()
    unvoiced, unvoiced_gain = streaming_harmonicity_control(model, mel, pitch, torch.zeros_like(voice), command)
    assert torch.equal(unvoiced, mel) and not unvoiced_gain.any()
