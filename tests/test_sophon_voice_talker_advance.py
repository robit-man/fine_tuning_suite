from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
from trace_talker_advance import restore_first_lexical_position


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
