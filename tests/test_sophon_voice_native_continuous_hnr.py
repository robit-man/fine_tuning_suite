from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "sophon-voice"))
from native_continuous_hnr import apply_harmonicity, HOP


def test_continuous_harmonicity_preserves_unsupported_samples_and_zero():
    audio = np.linspace(-.8, .8, HOP * 4, dtype=np.float32)
    residual = np.full_like(audio, .08)
    residual[:HOP] = 0.
    residual[-HOP:] = 0.
    zero = np.zeros(4, np.float32)
    assert np.array_equal(apply_harmonicity(audio, residual, zero), audio)
    command = np.full(4, -8., np.float32)
    result = apply_harmonicity(audio, residual, command)
    assert np.array_equal(result[residual == 0], audio[residual == 0])
    assert (result[residual != 0] > audio[residual != 0]).all()
    assert np.isfinite(result).all()
    assert result.min() >= -1. and result.max() <= 32767. / 32768.
