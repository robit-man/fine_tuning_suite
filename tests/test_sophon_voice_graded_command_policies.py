"""The learned grade controls must preserve streaming prefixes and zero strength."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments' / 'sophon-voice'))

from native_graded_harmonicity_policy import GradeHarmonicityPolicy
from native_graded_pitch_policy import GradePitchPolicy
from native_paired_pitch_streaming import fixed_causal_frames


def test_grade_controls_preserve_causal_prefix_and_zero_strength():
    torch.manual_seed(17)
    mean = torch.zeros(30)
    scale = torch.ones(30)
    features = torch.randn(1, 30, 37)
    features[:, -1] = 0.5
    models = (
        GradePitchPolicy(mean, scale, 12, hidden=24),
        GradeHarmonicityPolicy(mean, scale, 12, [-8, -4, -2, 0, 2, 4, 8], hidden=24),
    )
    with torch.no_grad():
        for model in models:
            # Exercise the acoustic branch with nonzero learned coefficients.
            torch.nn.init.normal_(model.acoustic[-1].weight, std=0.1)
            model.eval()
            full = fixed_causal_frames(model, (features,), model.history)
            for stop in (1, 7, 17, 36):
                prefix = fixed_causal_frames(model, (features[..., :stop],), model.history)
                assert torch.equal(prefix, full[..., :stop])
            neutral = features.clone()
            neutral[:, -1] = 0
            assert torch.count_nonzero(fixed_causal_frames(model, (neutral,), model.history)) == 0
            assert full.abs().max() <= 8
