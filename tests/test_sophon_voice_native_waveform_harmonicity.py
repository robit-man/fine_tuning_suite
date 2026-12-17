"""Physical HNR initialization keeps a differentiable signed response."""

import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments' / 'sophon-voice'))
from native_waveform_harmonicity import HarmonicityReadout


def test_harmonicity_uses_taper_corrected_autocorrelation_and_has_gradient():
    pitches = torch.tensor([90., 150., 300.])
    lags = (24000. / pitches[:, None]) * torch.tensor([.5, .9, 1., 1.1, 2.])
    extractor = SimpleNamespace(window=torch.hann_window(1920, periodic=False), lags=lags)
    model = HarmonicityReadout(extractor)
    features = torch.zeros(2, 22, len(pitches))
    features[0, 18] = .8 * model.overlap
    features[1, 18] = .2 * model.overlap
    features.requires_grad_(True)
    logits = torch.zeros(2, len(pitches))
    result = model(features, logits)
    torch.testing.assert_close(result, torch.tensor([6.0206, -6.0206]), rtol=1e-5, atol=1e-5)
    gradient, = torch.autograd.grad(result.sum(), features)
    assert torch.isfinite(gradient).all() and (gradient[:, 18] > 0).all()
