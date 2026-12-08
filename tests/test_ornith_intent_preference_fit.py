import importlib
from pathlib import Path

import pytest
import torch
from torch.nn.functional import softplus


EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"


@pytest.mark.parametrize("normalize", [False, True])
def test_separate_backward_matches_joint_preference_gradient(monkeypatch, normalize):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    fitter = importlib.import_module("fit_ornith_intent_preferences")
    chosen = {"id": "action", "input_ids": [1, 2, 3, 4, 5], "assistant_target_start": 2}
    rejected = {"id": "action/rejected", "input_ids": [1, 2, 6, 7, 8, 9, 10], "assistant_target_start": 2}
    references = {"action": 1.3, "action/rejected": 2.0}
    beta, weight, scale = 0.3, 0.5, 0.25
    initial = torch.tensor([1.8, 2.2], dtype=torch.float64)
    expected = initial.clone().requires_grad_()
    chosen_length, rejected_length = (1, 1) if normalize else (3, 5)
    advantage = (references["action"] - expected[0]) * chosen_length
    advantage -= (references["action/rejected"] - expected[1]) * rejected_length
    pair_loss = softplus(-beta * advantage)
    (scale * (expected[0] + weight * pair_loss)).backward()

    actual = initial.clone().requires_grad_()
    objective = fitter.preference_backward({"action": (chosen, rejected)}, references, beta, weight, normalize=normalize)
    indices = {"action": 0, "action/rejected": 1}
    chosen_loss, preference_loss = objective(chosen, lambda target: actual[indices[target["id"]]], scale)
    assert chosen_loss == pytest.approx(initial[0].item())
    assert preference_loss == pytest.approx(pair_loss.item())
    torch.testing.assert_close(actual.grad, expected.grad)


def test_rehearsal_target_has_only_the_supervised_loss(monkeypatch):
    monkeypatch.syspath_prepend(str(EXPERIMENT))
    fitter = importlib.import_module("fit_ornith_intent_preferences")
    value = torch.tensor(2.0, requires_grad=True)
    objective = fitter.preference_backward({}, {}, 0.3, 0.5, normalize=True)
    assert objective({"id": "tool-rehearsal"}, lambda _: value, 0.25) == (2.0, None)
    assert value.grad.item() == pytest.approx(0.25)
