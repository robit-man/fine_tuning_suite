from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("target_start", [1, 3, 5])
def test_target_projection_preserves_causal_loss_and_gradient(monkeypatch, target_start):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"))
    from fit_ornith_speech_acts import assistant_target_loss

    class CausalModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(12, 8)
            self.projection = torch.nn.Linear(8, 12)

        def forward(self, input_ids, *, labels=None, logits_to_keep=0, use_cache=False):
            states = self.embedding(input_ids).cumsum(dim=1)
            selected = states if isinstance(logits_to_keep, int) else states[:, logits_to_keep]
            logits = self.projection(selected)
            if labels is None:
                return SimpleNamespace(logits=logits)
            loss = torch.nn.functional.cross_entropy(logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
            return SimpleNamespace(loss=loss)

    model = CausalModel()
    tokens = torch.tensor([[1, 3, 5, 2, 11, 7]])
    full = assistant_target_loss(model, tokens, target_start)
    projected = assistant_target_loss(model, tokens, target_start, target_logits_only=True)
    torch.testing.assert_close(full, projected)
    full_gradients = torch.autograd.grad(full, tuple(model.parameters()))
    projected_gradients = torch.autograd.grad(projected, tuple(model.parameters()))
    torch.testing.assert_close(full_gradients, projected_gradients)
