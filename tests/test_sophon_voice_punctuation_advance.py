from types import SimpleNamespace

import torch

from training_suite.training.sophon_voice.pause_advance import PREVIOUS_FRAME_RANK, PROJECTION_SEED
from training_suite.training.sophon_voice.punctuation_advance import (
    PunctuationAdvance,
    punctuation_suffix,
    transfer_to_next,
)


class Tokenizer:
    tokens = {1: "words", 2: ".", 3: " [event]", 4: '"', 5: "<|im_end|>", 6: " café"}

    def id_to_token(self, token):
        return self.tokens[token]

    def decode(self, tokens, *, skip_special_tokens):
        return "".join(self.tokens[token] for token in tokens)


def test_punctuation_suffix_preserves_requested_terminal_event():
    tokenizer = Tokenizer()
    assert punctuation_suffix([1, 3, 6, 2, 4, 5], tokenizer, 3) == (3, 4)
    assert punctuation_suffix([1, 2, 3, 2, 5], tokenizer, 3) == ()
    assert punctuation_suffix([1, 6, 5], tokenizer, 3) == ()


def test_transfer_leaves_stock_exact_at_zero_and_preserves_skip_probability():
    logits = torch.tensor([[2., 0., -1.]])
    assert torch.equal(transfer_to_next(logits, torch.tensor([0.])), logits)
    stock, changed = logits.softmax(-1), transfer_to_next(logits, torch.tensor([.5])).softmax(-1)
    assert torch.allclose(changed[:, 0], .5 * stock[:, 0])
    assert torch.allclose(changed[:, 1], stock[:, 1] + .5 * stock[:, 0])
    assert torch.allclose(changed[:, 2], stock[:, 2])


def test_fitted_gate_waits_for_final_punctuation_in_complete_text():
    state = SimpleNamespace(pos=torch.tensor([2]), n=torch.tensor([3]), cur=torch.tensor([0]),
                            fprev=torch.zeros(1, 2), Smax=8)
    receipt = {"model": {"weights": [0.] * (PREVIOUS_FRAME_RANK + 1), "bias": 8., "threshold": .9,
                         "projection": {"rank": PREVIOUS_FRAME_RANK, "seed": PROJECTION_SEED, "width": 2}}}
    gate = PunctuationAdvance(state, receipt, Tokenizer(), 3, 1.)
    gate.load_tokens([1, 2, 5])
    stock = torch.tensor([[2., 0., -1.]])
    assert torch.equal(gate(None, None, stock), stock)
    state.cur.fill_(1)
    state.n.fill_(1000003)
    assert torch.equal(gate(None, None, stock), stock)
    state.n.fill_(3)
    assert gate(None, None, stock).argmax().item() == 1
