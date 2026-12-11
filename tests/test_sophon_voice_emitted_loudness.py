from pathlib import Path
from runpy import run_path

import pytest

np = pytest.importorskip("numpy")
apply_gain = run_path(str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice/emitted_loudness.py"))["apply_gain"]


@pytest.mark.parametrize("gain_db", [-6., 0., 6.])
def test_emitted_gain_keeps_packet_boundaries_and_uncontrolled_samples_exact(gain_db):
    samples = np.round(28000 * np.sin(np.arange(24000) * 2 * np.pi * 257 / 24000)).astype("<i2")
    pcm = samples.tobytes()
    window = (.17, .6)
    full, limited = apply_gain(pcm, window, gain_db)
    offsets = [0, 300, 4127, 7207, 10734, 21111, len(samples)]
    chunks = [apply_gain(pcm[2 * start:2 * stop], window, gain_db, offset_samples=start)
              for start, stop in zip(offsets, offsets[1:])]
    assert b"".join(chunk for chunk, _ in chunks) == full
    assert sum(count for _, count in chunks) == limited
    assert full[:8160] == pcm[:8160] and full[28800:] == pcm[28800:]
    emitted = np.frombuffer(full, dtype="<i2")
    assert emitted.min() > -32768 and emitted.max() < 32767
    if not gain_db:
        assert full == pcm and limited == 0
    elif gain_db > 0:
        assert limited > 0
