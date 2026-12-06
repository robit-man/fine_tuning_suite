from pathlib import Path

import pytest


def test_calibration_excludes_float32_scores_at_the_rejected_tie(monkeypatch):
    np = pytest.importorskip("numpy")
    pytest.importorskip("pyarrow")
    pytest.importorskip("sklearn")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"))
    from probe_dualturn_holding import calibrated_result

    scores = np.array([0.25] * 40 + [0.85, 0.25], dtype=np.float32)
    labels = np.array([False] * 40 + [True, True])
    report = calibrated_result(scores, labels, scores, labels)
    assert report["cutoff"] > 0.25
    assert report["test"]["held_turn_false_release"] == 0
    assert report["test"]["release_recall"] == 0.5
