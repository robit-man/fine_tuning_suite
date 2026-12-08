from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
from stream_breath_lead import attach_breath_lead


@pytest.mark.parametrize(("initial", "raw", "compiled", "folded"), [
    (True, "[breath] Sure. [sigh]", "Sure.", True),
    (True, "[gasp] Sure. [sigh]", "Sure.", False),
    (False, "[breath] Sure. [sigh]", "Sure.", False),
    (True, "[breath]", "。", False),
])
def test_opening_condition_keeps_native_later_events_and_refresh_coordinates(initial, raw, compiled, folded):
    calls = []
    events = torch.tensor([[1., 0.], [0., 0.], [0., 1.], [0., 0.]])
    options = {"ids": [10, 11, 10, 12], "evv": events, "lead": None}

    class Session:
        loaded = -1

        def refresh(self, core, slot, _cursor):
            self.loaded += 1
            self.ntok = 3
            upstream.FG.prep(None, None, [self.compiled], ["en"], [options])
            core.eng.slim[slot].copy_(torch.tensor([20, 19, 8, 4, 20]))

    upstream = SimpleNamespace(EVTOK=True, EVCAP_LEAD=17., Session=Session,
                               S=SimpleNamespace(P_ID=10), MK=SimpleNamespace(PT={"[breath]": 1}),
                               FG=SimpleNamespace(prep=lambda *args: calls.append(args[-1][0])))
    core = SimpleNamespace(eng=SimpleNamespace(slim=torch.zeros(1, 5, dtype=torch.int32), stall_n=20))
    session = Session()
    session.text, session.compiled = raw, compiled
    attach_breath_lead(upstream, initial_segment=lambda _: initial)

    for position in (0, 1):
        session.refresh(core, 0, position)
        actual = calls[-1]
        if folded:
            assert actual["ids"] == [11, 10, 12] and session.ntok == 2
            assert torch.equal(actual["evv"], events[1:])
            assert torch.equal(actual["lead"], events[0])
            assert core.eng.slim[0].tolist() == [17, 8, 4, 20, 20]
        else:
            assert actual is options and session.ntok == 3

    if not folded and raw == "[breath]":
        session.text, session.compiled = "[breath] Later.", "Later."
        session.refresh(core, 0, 1)
        assert calls[-1] is options and session.ntok == 3


def test_local_condition_preserves_punctuation_stress_and_later_events():
    compiled_events = torch.tensor([[1., 0., 0.], [0., 0., 0.], [0., 0., 1.], [0., 1., 0.], [0., 0., 0.]])
    options = {"ids": [10, 14, 11, 10, 12], "evv": compiled_events.clone(), "lead": None}
    calls = []

    class Session:
        loaded = -1
        text = "[breath] … <strong>Sure</strong> [sigh]."

        def refresh(self, core, slot, _cursor):
            self.loaded += 1
            self.ntok = 4
            tokenizer = SimpleNamespace(decode=lambda ids: {14: "…", 11: "Sure"}[ids[0]])
            upstream.FG.prep(None, tokenizer, ["… Sure."], ["en"], [options])
            core.eng.slim[slot].copy_(torch.tensor([20, 19, 16, 8, 4, 20]))

    upstream = SimpleNamespace(EVTOK=True, EVCAP_LEAD=19., Session=Session,
                               S=SimpleNamespace(P_ID=10), MK=SimpleNamespace(PT={"[breath]": 1}),
                               FG=SimpleNamespace(prep=lambda *args: calls.append(args[-1][0])))
    core = SimpleNamespace(eng=SimpleNamespace(slim=torch.zeros(1, 6, dtype=torch.int32), stall_n=20))
    attach_breath_lead(upstream, initial_segment=lambda _: True, local_conditioning=True)
    session = Session()
    session.refresh(core, 0, 0)

    expected = compiled_events[1:].clone()
    expected[1, 0] = 1.
    assert calls[-1]["ids"] == [14, 11, 10, 12] and session.ntok == 3
    assert calls[-1]["lead"] is None
    assert torch.equal(calls[-1]["evv"], expected)
    assert torch.equal(options["evv"], compiled_events)
    assert core.eng.slim[0].tolist() == [19, 16, 8, 4, 20, 20]
