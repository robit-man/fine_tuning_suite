import sys
from pathlib import Path
from types import SimpleNamespace

from safetensors.torch import save_file
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
from render_talker_lexical_handoff import matched_frames
from stream_talker_lexical_handoff import attach_lexical_handoff


def test_matching_lexical_frames_keeps_breath_and_tail_intact():
    plain = torch.tensor([[1.], [3.], [5.], [7.], [9.], [11.]])
    cued = torch.full((7, 1), 100.0)
    plain_clock = {"token_ids": [10, 11, 12, 13, 99], "pre_step_cursors": [0, 0, 1, 2, 3, 4]}
    cued_clock = {"token_ids": [42, 10, 11, 12, 13, 99], "pre_step_cursors": [0, 0, 1, 2, 3, 4, 5]}
    migrated, mask = matched_frames(plain, cued, plain_clock, cued_clock, 42)
    assert mask.tolist() == [False, False, True, True, True, False, False]
    assert migrated.flatten().tolist() == [100, 100, 2, 5, 7, 100, 100]
    assert cued.eq(100).all()


def test_missing_first_lexical_slot_has_no_admitted_target():
    plain = torch.ones((3, 1))
    cued = torch.zeros((4, 1))
    plain_clock = {"token_ids": [10, 11, 99], "pre_step_cursors": [0, 1, 2]}
    cued_clock = {"token_ids": [42, 10, 11, 99], "pre_step_cursors": [0, 0, 2, 3]}
    assert matched_frames(plain, cued, plain_clock, cued_clock, 42) is None


def test_slot_reuse_clears_opening_breath_gate_before_aliased_gasp(tmp_path):
    class Core:
        def __init__(self):
            self.eng = SimpleNamespace(fout=torch.zeros(1, 2), done=torch.zeros(1, dtype=torch.bool),
                                       cur=torch.zeros(1, dtype=torch.long), n=torch.tensor([5]))
            self.m = SimpleNamespace(bos=torch.zeros(2), fm=SimpleNamespace(
                sample=lambda hidden, temp, residual: torch.zeros_like(hidden)))

    class Session:
        def __init__(self, text):
            self.text = text
            self.loaded = -1

        def refresh(self, core, slot, cursor):
            upstream.FG.prep(None, None, [self.text], ["en"], [{"evv": torch.ones(1, 2), "ids": [42]}])
            self.loaded = 1

    upstream = SimpleNamespace(Core=Core, Session=Session, EVTOK=True, S=SimpleNamespace(P_ID=42),
                               MK=SimpleNamespace(PT={"[breath]": 1}),
                               FG=SimpleNamespace(prep=lambda *args: None))
    weights = tmp_path / "handoff.safetensors"
    save_file({"down": torch.ones(1, 2), "up": torch.ones(2, 1)}, weights)
    attach_lexical_handoff(upstream, weights, initial_segment=lambda _: True)
    core = upstream.Core()
    session = upstream.Session("[breath] Please open it.")
    session.refresh(core, 0, 0)
    hidden = torch.ones(1, 2)
    assert not core.m.fm.sample(hidden, 0, None).any()
    core.eng.cur.fill_(1)
    assert core.m.fm.sample(hidden, 0, None).eq(2).all()
    upstream.Session("[gasp] Please open it.").refresh(core, 0, 0)
    assert not core.m.fm.sample(hidden, 0, None).any()
