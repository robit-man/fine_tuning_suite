from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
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


def test_archived_punctuation_scores_follow_native_dwell(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
    from audit_graded_punctuation import archived_punctuation_scores

    state = SimpleNamespace(pos=torch.tensor([0]), n=torch.tensor([3]), cur=torch.tensor([0]),
                            fprev=torch.zeros(1, 2), Smax=8)
    model = {"weights": [1., *([0.] * PREVIOUS_FRAME_RANK)], "bias": 1.8, "threshold": .9,
             "projection": {"rank": PREVIOUS_FRAME_RANK, "seed": PROJECTION_SEED, "width": 2}}
    gate = PunctuationAdvance(state, {"model": model}, Tokenizer(), 3, 1.)
    gate.load_tokens([1, 2, 5])
    cursors = np.asarray([0, 0, 1, 1, 1, 2])
    frames = np.zeros((len(cursors), 2), dtype=np.float32)
    stock = torch.tensor([[2., 0., -1.]])
    observed = []
    for position, cursor in enumerate(cursors):
        state.pos.fill_(position)
        state.cur.fill_(int(cursor))
        gate(None, None, stock)
        if gate.applied.item():
            observed.append(position)
    indices, scores = archived_punctuation_scores(frames, cursors, (1,), gate.frame_weights.numpy(), 1., 1.8)
    assert indices[scores >= gate.threshold].tolist() == observed == [3, 4]


@pytest.mark.parametrize("readiness", [False, True])
def test_stream_terminal_gate_clears_between_final_and_partial_text(monkeypatch, readiness):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
    from stream_punctuation_advance import TERMINAL_SCHEMAS, attach_punctuation_advance
    from training_suite.training.sophon_voice.terminal_readiness import FEATURES

    class Core:
        def __init__(self):
            self.eng = SimpleNamespace(pos=torch.tensor([2]), n=torch.tensor([3]), cur=torch.tensor([1]),
                                       fprev=torch.zeros(1, 2), Smax=8)
            self.m = SimpleNamespace(adv=torch.nn.Identity())
            self.IM = 5

    class FG:
        @staticmethod
        def prep(model, tokenizer, texts, languages, conds=None):
            return texts

    class Session:
        lang = "en"
        final = True

        def refresh(self, core, slot, cursor=0):
            return FG.prep(core.m, Tokenizer(), ["words."], [self.lang], [{"ids": [1, 2, 5]}])

    upstream = SimpleNamespace(Core=Core, FG=FG, Session=Session, S=SimpleNamespace(P_ID=3))
    if readiness:
        receipt = {"schema": TERMINAL_SCHEMAS[1], "kind": "terminal_readiness_v1", "model": {
            "weights": [0.] * len(FEATURES), "features": list(FEATURES), "bias": 8., "cutoff": 2., "width": 2,
        }}
    else:
        receipt = {"schema": TERMINAL_SCHEMAS[0], "model": {
            "weights": [0.] * (PREVIOUS_FRAME_RANK + 1), "bias": 8., "threshold": .9,
            "projection": {"rank": PREVIOUS_FRAME_RANK, "seed": PROJECTION_SEED, "width": 2},
        }}
    attach_punctuation_advance(upstream, receipt, Tokenizer(), 1.)
    core, session = Core(), Session()
    stock = torch.tensor([[2., 0., -1.]])
    session.refresh(core, 0)
    assert core.m.adv(stock).argmax().item() == 1
    session.final = False
    session.refresh(core, 0)
    assert torch.equal(core.m.adv(stock), stock)
