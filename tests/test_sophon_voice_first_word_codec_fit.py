from pathlib import Path
import sys

import pytest
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
import fit_talker_code_targets as targets


def test_first_word_weights_resolve_a_conflicting_shared_logit(monkeypatch):
    def paired_logits(_adapter, frames, _count):
        logit = frames[0, 0]
        return torch.stack((logit, -logit)).expand(2, -1), None, None

    monkeypatch.setattr(targets, "emit", paired_logits)
    origin = torch.zeros(1, 1)
    scale = torch.ones_like(origin)
    reference = torch.tensor([0, 1])
    uniform = targets.fit(None, origin, scale, reference, None, 4, .05, 0.)
    weighted = targets.fit(None, origin, scale, reference, None, 4, .05, 0.,
                           code_weights=torch.tensor([4., 1.]))

    assert torch.equal(uniform, origin)
    assert weighted[0, 0] > 0
    with pytest.raises(ValueError, match="finite positive"):
        targets.fit(None, origin, scale, reference, None, 4, .05, 0., code_weights=torch.tensor([1., 0.]))
