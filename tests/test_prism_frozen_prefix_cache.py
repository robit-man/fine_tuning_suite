from types import SimpleNamespace
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments' / 'phosphor-prism'))
from prism_frozen_prefix_cache import FrozenPrefixCache


class Layer(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 4)
        self.calls = 0

    def forward(self, hidden_states, **kwargs):
        self.calls += 1
        return torch.tanh(self.linear(hidden_states)) + hidden_states


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList(Layer() for _ in range(4))
        self.embedding = nn.Embedding(8, 4)
        self.config = SimpleNamespace(output_router_logits=False)
        self.eval().requires_grad_(False)
        self.model.layers[-1].requires_grad_(True)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, input_ids, use_cache=False, logits_to_keep=None):
        hidden = self.embedding(input_ids)
        for layer in self.model.layers:
            hidden = layer(hidden, cache=None, ple_input_ids=input_ids)
        return SimpleNamespace(logits=hidden[:, logits_to_keep])


def test_frozen_prefix_reuses_exact_hidden_and_tail_gradient():
    model = Model()
    sample = object()
    inputs = {'input_ids': torch.tensor([[1, 2, 3]])}
    positions = torch.tensor([0, 2])
    original = model(**inputs, logits_to_keep=positions).logits
    original.sum().backward()
    expected = [p.grad.clone() for p in model.model.layers[-1].parameters()]
    model.zero_grad(set_to_none=True)
    cache = FrozenPrefixCache(model, depth=1, max_mib=1)
    with torch.no_grad():
        initial = cache.forward(sample, inputs, positions)
    assert cache.verified and torch.equal(initial, original)
    calls = [layer.calls for layer in model.model.layers[:3]]
    repeated = cache.forward(sample, inputs, positions)
    assert torch.equal(repeated, original)
    repeated.sum().backward()
    assert all(torch.equal(w, p.grad) for w, p in zip(expected, model.model.layers[-1].parameters()))
    assert calls == [layer.calls for layer in model.model.layers[:3]]
    assert cache.stats()['hits'] == 2
