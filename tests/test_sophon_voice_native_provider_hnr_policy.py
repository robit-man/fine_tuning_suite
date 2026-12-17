"""A provider HNR policy compensates native drift and preserves zero cue."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments' / 'sophon-voice'))
from native_provider_hnr_policy import ProviderHarmonicityPolicy


def test_native_offset_requires_voiced_support_and_nonzero_strength():
    model = ProviderHarmonicityPolicy(torch.zeros(8), torch.ones(8), cue_channels=2)
    values = torch.zeros(1, 8, 3)
    values[:, 2] = 15.
    values[:, 3] = 11.
    values[:, 4:6] = 1.
    values[:, -1] = torch.tensor([1., .5, 0.])
    assert torch.equal(model(values), torch.tensor([[[4., 4., 0.]]]))
    values[:, 4] = 0.
    assert not model(values).any()
