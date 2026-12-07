import importlib.util
from pathlib import Path

import pytest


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
