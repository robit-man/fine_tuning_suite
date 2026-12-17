from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "sophon-voice"))
from native_voiced_pitch_alignment import voiced_aligned_pitch, RATE, PITCH_FRAME


def test_aligned_pitch_retains_unvoiced_and_original_duration():
    times = np.arange(RATE) / RATE
    source = (.12 * np.sin(2. * np.pi * 180. * times)).astype(np.float32)
    target = (.12 * np.sin(2. * np.pi * 220. * times)).astype(np.float32)
    f0 = np.full(RATE // PITCH_FRAME, 180., np.float32)
    f0[:20] = 0.
    f0[-20:] = 0.
    result, evidence = voiced_aligned_pitch(source, np.r_[target, np.zeros(800, np.float32)], f0)
    assert len(result) == len(source)
    assert np.array_equal(result[:20 * PITCH_FRAME], source[:20 * PITCH_FRAME])
    assert np.array_equal(result[-20 * PITCH_FRAME:], source[-20 * PITCH_FRAME:])
    assert evidence["exact_unvoiced_samples"] == 40 * PITCH_FRAME
    assert evidence["maximum_alignment_ms"] <= 40.
    assert np.isfinite(result).all()
