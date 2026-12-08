import importlib
from pathlib import Path

import numpy as np
import pytest


def test_pretrained_floor_windows_end_at_the_scored_frame(monkeypatch):
    pytest.importorskip("transformers")
    experiments = Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"
    monkeypatch.syspath_prepend(str(experiments))
    module = importlib.import_module("fit_icsi_pretrained_floor")
    width, stride = module.input_width((10, 3, 3, 3, 3, 2, 2), (5, 2, 2, 2, 2, 2, 2))
    assert (width, stride) == (400, 320)

    waveform = np.arange(3 * stride, dtype="<i2")
    changed = waveform.copy()
    changed[2 * stride:] *= -1
    original = module.causal_windows(waveform.tobytes(), np.array([2, 3]), width)
    replacement = module.causal_windows(changed.tobytes(), np.array([2, 3]), width)
    assert original.shape == (2, width)
    assert np.array_equal(original[0], replacement[0])
    assert not np.array_equal(original[1], replacement[1])

    with pytest.raises(ValueError, match="outside the completed audio prefix"):
        module.causal_windows(waveform.tobytes(), np.array([1]), width)
