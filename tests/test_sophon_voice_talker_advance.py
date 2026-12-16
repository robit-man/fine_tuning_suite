from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch

from training_suite.training.sophon_voice.advance import MAX_TRANSPORT, transport_logits


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
from trace_talker_advance import restore_first_lexical_position


@pytest.mark.parametrize(
    ("signed", "neighbor"),
    [(1., [.0, .2, .8]), (-1., [.5, .5, .0])],
)
def test_advance_transport_preserves_probability_at_the_edges(signed, neighbor):
    original = torch.tensor([[.2, .3, .5]])
    hidden = torch.zeros((1, 2))
    weight = torch.tensor([.0, .0, signed])
    observed = transport_logits(hidden, original.log(), weight).softmax(-1)
    expected = original.lerp(torch.tensor([neighbor]), MAX_TRANSPORT)
    torch.testing.assert_close(observed, expected)


def test_advance_transport_returns_original_logits_at_zero_control_and_terminal_scale():
    original = torch.tensor([[.6, 1.1, -.8], [.4, 1., -.5]], dtype=torch.bfloat16)
    hidden = torch.zeros((2, 2))
    assert torch.equal(transport_logits(hidden, original, torch.zeros(3)), original.float())
    assert torch.equal(transport_logits(hidden, original, torch.ones(3), scale=torch.zeros(2)), original.float())


@pytest.mark.parametrize(
    ("before", "after", "fraction", "skip_only", "changed"),
    [(0, 0, .8, True, False), (0, 1, 1.8, True, False), (0, 1, 1.8, False, True),
     (0, 1, 1.0, False, False), (0, 2, 2.1, True, True), (0, 3, 3.2, True, True),
     (1, 2, 2.1, True, False)],
)
def test_progress_reset_changes_only_scheduler_state_at_the_first_handoff(before, after, fraction, skip_only, changed):
    engine = SimpleNamespace(
        B=1, cur=torch.tensor([after]), cf=torch.tensor([fraction]), lastc=torch.tensor([after]),
        stall=torch.tensor([2]), tend=torch.tensor([25]), pos=torch.tensor([20]),
        fprev=torch.tensor([[-.2, 1.1]]), fout=torch.tensor([[.4, -.9]]),
    )
    protected = (engine.pos.clone(), engine.fprev.clone(), engine.fout.clone())
    frame = {"cursor": before, "next_cursor": after, "next_progress": fraction, "emitted": True, "limit": 4}
    assert restore_first_lexical_position(engine, frame, skip_only=skip_only) is changed
    assert int(engine.cur[0]) == int(engine.lastc[0]) == (1 if changed else after)
    assert float(engine.cf[0]) == pytest.approx(1 if changed else fraction)
    assert int(engine.stall[0]) == (0 if changed else 2)
    assert int(engine.tend[0]) == (10 ** 9 if changed and after == 3 else 25)
    assert all(torch.equal(original, current) for original, current in zip(protected, (engine.pos, engine.fprev,
                                                                                        engine.fout)))
