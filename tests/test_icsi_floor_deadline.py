import importlib
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def deadline(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"
    monkeypatch.syspath_prepend(str(root))
    return importlib.import_module("fit_icsi_floor_deadline")


def test_earlier_supervision_preserves_backchannel_windows_and_test_split(deadline):
    rows = [
        {"split": "train", "target": True, "annotation_end_ms": 200},
        {"split": "train", "target": False, "annotation_end_ms": 180},
        {"split": "test", "target": True, "annotation_end_ms": 200},
    ]
    owners = np.repeat(np.arange(len(rows)), 5)
    times = np.tile([-60, -20, 0, 140, 160], len(rows))
    clear = np.array([True, False, True])
    selected, labels, weights, exposure = deadline.training_examples(rows, owners, times, clear, train_lead=True)

    assert selected.tolist() == [2, 3, 7, 8, 9, 0]
    assert labels.tolist() == [True, True, False, False, False, False]
    assert weights[:2].sum() / weights.sum() == pytest.approx(0.5)
    assert exposure["before_act"] == {"events": 1, "windows": 1, "weight_share": 0.25}

    selected, _, _, exposure = deadline.training_examples(rows, owners, times, clear, train_lead=False)
    assert selected.tolist() == [2, 3, 7, 8, 9]
    assert "before_act" not in exposure


def test_pre_onset_training_excludes_overlap_on_the_callers_channel(deadline):
    annotations = [
        {"act_id": "lead", "meeting": "m", "channel": "caller", "start_s": 1.0, "end_s": 1.9},
        {"act_id": "first", "meeting": "m", "channel": "caller", "start_s": 2.0, "end_s": 2.2},
        {"act_id": "partner", "meeting": "m", "channel": "partner", "start_s": 2.4, "end_s": 3.8},
        {"act_id": "second", "meeting": "m", "channel": "caller", "start_s": 3.0, "end_s": 3.2},
    ]
    result = deadline.lead_without_other_indexed_acts([{"id": "first"}, {"id": "second"}], annotations)
    assert result.tolist() == [False, True]
