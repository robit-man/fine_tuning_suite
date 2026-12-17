"""Continuous phase residual controls retain unvoiced samples and PCM headroom."""

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments' / 'sophon-voice'))
from native_waveform_hnr_projection import (HOP, PERIODS, WaveformHNRProjection, apply_projection,
                                            phase_residuals, projection_controls, smooth_headroom)


def test_phase_projection_preserves_unvoiced_and_exact_zero():
    length = 40 * HOP
    time = np.arange(length) / 24000.
    waveform = (.7 * np.sin(2 * np.pi * 200. * time)).astype(np.float32)
    f0 = np.full(length // 120, 200., np.float32)
    f0[:10] = 0.
    f0[-10:] = 0.
    residuals, supported = phase_residuals(waveform, f0)
    assert residuals.shape == supported.shape == (len(PERIODS), length)
    assert np.all(residuals[~supported] == 0.)
    assert np.abs(residuals).max() < 1e-5
    model = WaveformHNRProjection(4, hidden=16).eval()
    features = torch.zeros(1, 4, length // HOP)
    command = torch.zeros(1, 1, length // HOP)
    controls = projection_controls(model, features, command)
    pcm = torch.from_numpy(waveform)
    assert torch.equal(apply_projection(pcm, torch.from_numpy(residuals), controls, command), pcm)


def test_projection_caps_headroom_and_control_prefix_without_touching_inactive_samples():
    pcm = torch.tensor([-.99, .99, .25, -.25, 32767. / 32768., -1.])
    delta = torch.tensor([-3., 3., 0., 0., 1., -1.], requires_grad=True)
    bounded = smooth_headroom(pcm, delta)
    assert bounded.min() >= -1. and bounded.max() <= 32767. / 32768.
    assert torch.equal(bounded[2:], pcm[2:])
    assert torch.isfinite(torch.autograd.grad(bounded.sum(), delta)[0]).all()
    torch.manual_seed(6)
    model = WaveformHNRProjection(4, hidden=16).eval()
    with torch.no_grad():
        model.output.weight.normal_(0., .02)
    features = torch.randn(1, 4, 31)
    command = torch.full((1, 1, 31), 4.)
    command[..., :4] = 0.
    controls = projection_controls(model, features, command)
    prefix = projection_controls(model, features[..., :23], command[..., :23])
    assert torch.equal(controls[..., :23], prefix)
    pcm = torch.randn(31 * HOP).clamp(-.8, .8)
    residual = torch.randn(3, len(pcm)) * .1
    output = apply_projection(pcm, residual, controls, command)
    assert torch.equal(output[:4 * HOP], pcm[:4 * HOP])
    assert torch.equal(output[:23 * HOP], apply_projection(pcm[:23 * HOP], residual[:, :23 * HOP], prefix, command[..., :23]))
