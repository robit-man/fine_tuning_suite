"""Differentiable harmonic-to-noise readout of actual 80 ms PCM evidence."""

import torch
from torch import nn


class HarmonicityReadout(nn.Module):
    """Estimate measured harmonicity in dB from pitch-conditioned PCM features.

    The physical reference corrects the tapered autocorrelation for window
    overlap. A learned residual models the difference from the independently
    measured harmonicity, including uncertain pitch and spectral evidence.
    """

    def __init__(self, feature_extractor):
        super().__init__()
        window = feature_extractor.window.detach().float()
        size = 2 * window.numel()
        spectrum = torch.fft.rfft(window, n=size)
        overlap = torch.fft.irfft(spectrum.abs().square(), n=size)
        overlap = overlap / overlap[0]
        lags = feature_extractor.lags[:, 2].detach().float()
        lower = lags.floor().long()
        correction = torch.lerp(overlap[lower], overlap[lower + 1], lags - lower)
        self.register_buffer('overlap', correction.clamp_min(.05))
        self.local = nn.Sequential(
            nn.Conv1d(22, 48, 3, padding=1), nn.SiLU(),
            nn.Conv1d(48, 48, 3, padding=1), nn.SiLU(),
        )
        self.residual = nn.Sequential(
            nn.Linear(48 * 3 + 22 + 3, 96), nn.SiLU(),
            nn.Linear(96, 48), nn.SiLU(), nn.Linear(48, 1),
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def physical(self, features, pitch_logits):
        """Taper-corrected periodic autocorrelation with bounded log odds."""
        posterior = pitch_logits.softmax(-1)
        correlation = (features[:, 18] / self.overlap).clamp(-1., 1.)
        periodicity = (correlation * posterior).sum(-1).clamp(.01, .995)
        return 10. * torch.log10(periodicity / (1. - periodicity))

    def forward(self, features, pitch_logits):
        posterior = pitch_logits.softmax(-1)
        hidden = self.local(features)
        weighted = (posterior[:, None] * hidden).sum(-1)
        raw = (posterior[:, None] * features).sum(-1)
        physical = self.physical(features, pitch_logits)
        entropy = -(posterior * posterior.clamp_min(1e-10).log()).sum(-1)
        scalars = torch.stack((physical / 20., posterior.amax(-1), entropy), dim=-1)
        evidence = torch.cat((weighted, hidden.mean(-1), hidden.amax(-1), raw, scalars), dim=-1)
        return physical + self.residual(evidence).squeeze(-1)
