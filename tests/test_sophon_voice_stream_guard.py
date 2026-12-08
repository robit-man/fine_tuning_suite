import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch


SOURCE = Path(__file__).resolve().parents[1] / "experiments/sophon-voice/stream_stop_guard.py"
SPEC = importlib.util.spec_from_file_location("sophon_stream_stop_guard", SOURCE)
GUARD = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(GUARD)


@pytest.mark.parametrize(("tokens", "expected"), [
    (["for", " good", ".", "<|im_end|>"], (1, 3)),
    (["拿", "伞", "！", "<|im_end|>"], (1, 3)),
    (["go", "…", "?", "<|im_end|>"], (0, 3)),
    (["good", ".", "<|quad_start|>", "<|im_end|>"], None),
    (["good", "<|quad_start|>", ".", "<|im_end|>"], None),
    (["we", "go.", "<|im_end|>"], None),
    (["…", "?", "<|im_end|>"], None),
    (["we", "go", "."], None),
])
def test_guard_keeps_terminal_events_in_original_talker_control(tokens, expected):
    assert GUARD.terminal_suffix(tokens) == expected


def test_native_streaming_breath_strength_requires_literal_breath_in_the_opening_segment():
    conditions = [{"ids": [99, 8], "evv": torch.tensor([[1., 0., 1.], [0., 0., 1.]])}]

    def prepare(model, tokenizer, lines, languages, conds=None):
        return conds

    class Session:
        def __init__(self, text):
            self.text = text

        def refresh(self, core, slot, cursor=0):
            return upstream.FG.prep(None, None, ["Hello"], ["en"], conditions)

    class NativeReply:
        def _emit_after_gap(self, pcm):
            pass

    upstream = SimpleNamespace(EVTOK=True, Session=Session, FG=SimpleNamespace(prep=prepare),
                               S=SimpleNamespace(P_ID=99), MK=SimpleNamespace(PT={"[breath]": 1, "[gasp]": 1}))
    GUARD.attach_breath_strength(upstream, 50)
    initial, continuation = Session(" [breath] Hello."), Session("[breath] Hello.")
    initial.emit = list().append
    continuation.emit = NativeReply()._emit_after_gap
    gasp = Session("[gasp] Hello.")
    gasp.emit = list().append
    assert initial.refresh(None, 0)[0]["evv"][0, 0] == .5
    assert continuation.refresh(None, 0) is conditions
    assert gasp.refresh(None, 0) is conditions
    assert upstream.FG.prep(None, None, ["Hello"], ["en"], conditions) is conditions


@pytest.mark.parametrize(("leave_first_block", "first_frames", "second_frames"), [(False, 14, 14), (True, 16, 12)])
def test_native_breath_timing_only_edits_committed_opening_mels(
    monkeypatch, leave_first_block, first_frames, second_frames,
):
    monkeypatch.syspath_prepend(str(SOURCE.parent))
    tensors = torch.arange(16, dtype=torch.float32).reshape(1, 1, 16)

    class Render:
        def __init__(self, core, language):
            pass

        def after_mel(self, mel, final):
            return mel

    class Session:
        def __init__(self, leading_cue=0, continuation=False, tag="[breath]"):
            self.loaded = -1
            self.text = f"{tag} Hi."
            self.R = upstream.Render(None, "en")
            self.emit = self._emit_after_gap if continuation else list().append
            self.conditions = [{"ids": [99, 8], "evv": torch.eye(2).roll(leading_cue, 1)}]

        def _emit_after_gap(self, pcm):
            pass

        def refresh(self, core, slot, cursor=0):
            if self.loaded < 0:
                upstream.FG.prep(None, None, ["Hi"], ["en"], self.conditions)
                self.loaded = 0

    upstream = SimpleNamespace(EVTOK=True, Session=Session, Render=Render,
                               FG=SimpleNamespace(prep=lambda *_: None),
                               MK=SimpleNamespace(PT={"[breath]": 1}), S=SimpleNamespace(P_ID=99))
    GUARD.attach_breath_timing(upstream, .8, leave_first_block=leave_first_block)
    first = Session()
    first.refresh(None, 0, 0)
    shortened = first.R.after_mel(tensors, False)
    assert shortened.shape[-1] == first_frames
    assert torch.equal(shortened[..., -3:], tensors[..., -3:])
    first.refresh(None, 0, 1)
    first.refresh(None, 0, 0)
    assert first.R.after_mel(tensors, False) is tensors

    full = Session()
    full.refresh(None, 0, 0)
    assert full.R.after_mel(tensors, False).shape[-1] == first_frames
    assert full.R.after_mel(tensors, False).shape[-1] == second_frames
    assert full.R.after_mel(tensors, False) is tensors
    for session, final in ((Session(continuation=True), False), (Session(leading_cue=1), False),
                           (Session(tag="[gasp]"), False), (Session(), True)):
        session.refresh(None, 0, 0)
        assert session.R.after_mel(tensors, final) is tensors
