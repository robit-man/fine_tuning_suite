from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
from replay_native_breath_codec import transition_gain
from replay_native_lexical_conditioning import NativeCodecTrace, replace_window_codes


@pytest.mark.parametrize("first_frame", [0, 5, 6, 7, 12, 13])
def test_human_codes_use_original_global_cadence_with_native_gap_and_tail(first_frame):
    predicted = torch.arange(16)[None] + 100
    labels = torch.arange(52) + 500
    updated = replace_window_codes(predicted, first_frame, labels)
    native_rows = [position for position in range(4 * first_frame + 16) if position % 26 != 25]
    for local, code in enumerate(updated[0].tolist()):
        original = 4 * first_frame + local
        if original in native_rows and native_rows.index(original) < len(labels):
            assert code == labels[native_rows.index(original)]
        else:
            assert code == predicted[0, local]
    assert torch.equal(predicted, torch.arange(16)[None] + 100)


@pytest.mark.parametrize("invalid_gain", [torch.full((80,), 1.01), torch.tensor([float("nan")]), torch.zeros(2)])
def test_invalid_shared_gain_leaves_trace_ready_for_a_valid_comparison(invalid_gain):
    trace = NativeCodecTrace.__new__(NativeCodecTrace)
    trace.labels = trace.pending = None
    labels = torch.arange(52)
    with pytest.raises(ValueError, match=r"must lie in"):
        trace.begin(labels, "fitted-full", residual_gain=invalid_gain)
    valid_gain = torch.full((80,), .25)
    trace.begin(labels, "fitted-full", residual_gain=valid_gain)
    assert trace.labels is labels and trace.gain is valid_gain


def test_temporal_gain_follows_absolute_rows_in_overlapping_native_windows():
    gain = transition_gain(3, 1, 2, torch.device("cpu"))
    assert torch.equal(gain[:8], torch.ones(8)) and torch.equal(gain[16:], torch.ones(8))
    torch.testing.assert_close(gain[8:16], gain[8:16].flip(0))
    torch.testing.assert_close(gain[11:13], torch.zeros(2))

    trace = NativeCodecTrace.__new__(NativeCodecTrace)
    trace.labels = trace.pending = None
    trace.adapter = SimpleNamespace(pla=lambda values: values,
                                    emb=lambda codes: torch.ones((*codes.shape, 80)))
    trace.engine = SimpleNamespace(keep65=lambda _start, count: torch.ones(2 * count, dtype=torch.bool))
    trace.begin(torch.empty(0, dtype=torch.long), "fitted-full", residual_time_gain=gain)
    windows = []
    for plan in ((0, 2, 0, 1), (1, 3, 1, 3)):
        residual = torch.ones((1, 16, 80))
        native = torch.full((1, 80, 16), 2.125)
        trace.pending = (torch.zeros((1, 2, 8)), native, residual)
        windows.append(trace.condition(native, plan)[0, 0])
    torch.testing.assert_close(windows[0][:8], torch.full((8,), 2.125))
    torch.testing.assert_close(windows[0][8:], 1 + gain[8:16])
    torch.testing.assert_close(windows[0][8:], windows[1][:8])
    torch.testing.assert_close(windows[1][8:], torch.full((8,), 2.125))
    raw, served, _ = trace.finish()
    assert torch.equal(raw, served) and raw.numel() == 12
