from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments" / "sophon-voice"))
from native_continuous_pitch import continuous_pitch, HOP, RATE


def test_continuous_pitch_zero_identity_and_stateful_output():
    clock = np.arange(RATE, dtype=np.float32) / RATE
    waveform = (0.1 * np.sin(2 * np.pi * 180 * clock)).astype(np.float32)
    command = np.zeros(len(waveform) // HOP, np.float32)
    unchanged, neutral = continuous_pitch(waveform, command)
    assert np.array_equal(unchanged, waveform)
    assert neutral["bypass"]
    command[:] = 3.0
    try:
        output, receipt = continuous_pitch(waveform, command)
    except OSError:
        pytest.skip("Optional local R3 pitch library is unavailable")
    assert receipt["input_samples"] == len(waveform)
    assert receipt["output_samples"] == len(output)
    assert receipt["first_output_after_samples"] > 0
    assert np.isfinite(output).all()
    # The center of this steady signal should move by the requested physical
    # pitch, independent of startup and flush.
    center = output[RATE // 4:RATE // 2]
    freq = np.fft.rfftfreq(len(center), 1.0 / RATE)
    measured = freq[np.abs(np.fft.rfft(center * np.hanning(len(center)))).argmax()]
    assert abs(measured - 180. * 2 ** (3. / 12.)) < 12.
