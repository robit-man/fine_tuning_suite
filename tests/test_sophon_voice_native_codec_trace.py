from pathlib import Path
import sys

import pytest
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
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
