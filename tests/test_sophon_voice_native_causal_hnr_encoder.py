"""The pre-vocoder HNR/support estimator has a fixed native causal clock."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments' / 'sophon-voice'))
from native_causal_hnr_encoder import CausalHarmonicityEncoder
from native_paired_pitch_streaming import fixed_causal_frames, receptive_frames


def test_mel_hnr_prediction_preserves_exact_streaming_prefix():
    torch.manual_seed(17)
    model = CausalHarmonicityEncoder(hidden=16).eval()
    mel = torch.randn(1, 80, 25)
    with torch.no_grad():
        model.output.weight.normal_(0., .02)
        full = fixed_causal_frames(model, (mel,), receptive_frames(model))
        prefix = fixed_causal_frames(model, (mel[..., :19],), receptive_frames(model))
    assert full.shape == (1, 2, 25)
    assert torch.isfinite(full).all()
    assert torch.equal(prefix, full[..., :19])
