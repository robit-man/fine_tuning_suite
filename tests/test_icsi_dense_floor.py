import importlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np


def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"))
    return importlib.import_module("fit_icsi_dense_floor")


def test_each_dense_window_uses_only_the_available_audio_prefix(monkeypatch):
    fit = runner(monkeypatch)
    frames = np.arange(50 * 2).reshape(50, 2)
    positions = list(fit.decision_windows(frames, None))
    assert [stop for stop, _ in positions] == list(range(20, 51))
    for stop, anchor in positions:
        partial = frames[:stop]
        assert list(fit.decision_windows(partial, None))[-1] == (stop, anchor)
        np.testing.assert_array_equal(
            fit.temporal_prefix(frames, stop, anchor), fit.temporal_prefix(partial, stop, anchor)
        )
    assert list(fit.decision_windows(frames, [])) == []
    assert list(fit.decision_windows(frames, [9, 36, 48])) == [(36, 36), (40, 36), (44, 36), (48, 48)]


def test_calibration_counts_whole_control_windows_and_uses_first_crossing(monkeypatch):
    fit = runner(monkeypatch)
    rows = [
        {"split": "calibration", "target": False},
        {"split": "calibration", "target": True},
        {"split": "test", "target": True},
        {"split": "test", "target": False},
    ]
    scores = np.asarray([0.4, 0.8, 0.9, 1.2, 1.3, 1.4])
    owners = np.asarray([0, 0, 1, 2, 2, 3])
    times = np.asarray([-160, 260, 60, 100, -20, 40])
    cutoff, first, _ = fit.evaluate(rows, (scores, owners, times), SimpleNamespace(decision_function=lambda v: v))
    assert cutoff > 0.8
    np.testing.assert_array_equal(first, [np.inf, 60, -20, 40])
