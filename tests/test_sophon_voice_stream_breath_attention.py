from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
from stream_breath_attention import attach_breath_attention


@pytest.mark.parametrize("mask_cross", [False, True])
def test_breath_history_masks_only_the_completed_prefix_and_restores_on_slot_reuse(mask_cross):
    class Engine:
        B, Tmax = 1, 8

        def __init__(self):
            self.pos = torch.tensor([0])
            self.arT = torch.arange(self.Tmax)
            self.mpad = torch.zeros(1, 5, dtype=torch.bool)

        def reset_slot(self, slot):
            self.pos[slot] = 0

    class Session:
        loaded, loaded_final, talk_done = -1, False, False

        def refresh(self, core, slot, _cursor):
            if self.loaded != self.version:
                self.loaded = self.version
                upstream.FG.prep(None, None, ["Sure."], ["en"], [options])
                core.eng.mpad[slot].zero_()

    options = {"ids": [12, 13, 14], "evv": torch.tensor([[1.], [0.], [0.]])}
    upstream = SimpleNamespace(
        EVTOK=True, Session=Session, S=SimpleNamespace(P_ID=12), MK=SimpleNamespace(PT={"[breath]": 1}),
        FG=SimpleNamespace(Engine=Engine, prep=lambda *_: [(None, 3, 1, None)]),
    )
    attach_breath_attention(upstream, initial_segment=lambda _: True, reencode=False,
                            mask_cross=mask_cross, mask_history=True)
    engine = Engine()
    core = SimpleNamespace(eng=engine)
    session = Session()
    session.text, session.version = "[breath] Sure.", 0
    session.refresh(core, 0, 0)
    assert engine.arT.tolist() == list(range(8))

    engine.pos[0] = 2
    session.refresh(core, 0, 1)
    assert engine.arT.tolist() == [8, 8, 2, 3, 4, 5, 6, 7]
    assert bool(engine.mpad[0, 1]) is mask_cross

    session.version = 1
    engine.pos[0] = 4
    session.refresh(core, 0, 2)
    assert engine.arT.tolist() == [8, 8, 2, 3, 4, 5, 6, 7]
    assert bool(engine.mpad[0, 1]) is mask_cross

    engine.reset_slot(0)
    next_session = Session()
    next_session.text, next_session.version = "[gasp] Sure.", 0
    next_session.refresh(core, 0, 0)
    engine.pos[0] = 2
    next_session.refresh(core, 0, 1)
    assert engine.arT.tolist() == list(range(8))
    assert not engine.mpad.any()
