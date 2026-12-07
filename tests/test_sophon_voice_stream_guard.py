import importlib.util
from pathlib import Path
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


def test_native_streaming_breath_strength_only_applies_before_the_reply_continues():
    conditions = [{"ids": [99, 8], "evv": torch.tensor([[1., 0., 1.], [0., 0., 1.]])}]

    def prepare(model, tokenizer, lines, languages, conds=None):
        return conds

    class Session:
        def refresh(self, core, slot, cursor=0):
            return upstream.FG.prep(None, None, ["Hello"], ["en"], conditions)

    class NativeReply:
        def _emit_after_gap(self, pcm):
            pass

    upstream = SimpleNamespace(EVTOK=True, Session=Session, FG=SimpleNamespace(prep=prepare),
                               S=SimpleNamespace(P_ID=99), MK=SimpleNamespace(PT={"[breath]": 1}))
    GUARD.attach_breath_strength(upstream, 50)
    initial, continuation = Session(), Session()
    initial.emit = list().append
    continuation.emit = NativeReply()._emit_after_gap
    assert initial.refresh(None, 0)[0]["evv"][0, 0] == .5
    assert continuation.refresh(None, 0) is conditions
    assert upstream.FG.prep(None, None, ["Hello"], ["en"], conditions) is conditions
