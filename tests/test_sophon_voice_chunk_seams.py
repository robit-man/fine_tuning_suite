from pathlib import Path
import sys

import numpy as np


EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
sys.path.insert(0, str(EXPERIMENTS))

from audit_chunk_seams import SAMPLE_RATE, envelope, phase_scan, step_check  # noqa: E402


def test_chunk_clock_finds_repeated_bass_pulses_and_rejects_a_late_phase():
    cadence = round(.32 * SAMPLE_RATE)
    clock = np.arange(SAMPLE_RATE * 5) / SAMPLE_RATE
    window = np.arange(round(.07 * SAMPLE_RATE))
    pulse = .09 * np.sin(2 * np.pi * 55 * window / SAMPLE_RATE) * np.hanning(len(window))
    for offset_ms in (0, 100):
        pcm = .004 * np.sin(2 * np.pi * 68 * clock)
        offset = round(offset_ms * SAMPLE_RATE / 1000)
        for center in range(cadence + offset, len(pcm) - cadence, cadence):
            first = center - len(window) // 2
            pcm[first:first + len(window)] += pulse
        result = phase_scan(envelope(pcm, (22, 85)), cadence, SAMPLE_RATE)
        assert result["cycles"] >= 8
        assert abs(result["top_phase_ms"] - offset_ms) <= 30
        if offset_ms == 0:
            assert result["on_clock_percentile"] >= 85
        else:
            assert result["top_prominence_db"] > result["on_clock_prominence_db"] + 5


def test_exact_join_check_distinguishes_a_sample_jump_from_nearby_speech():
    clock = np.arange(SAMPLE_RATE) / SAMPLE_RATE
    pcm = .08 * np.sin(2 * np.pi * 135 * clock)
    cut = SAMPLE_RATE // 2
    assert step_check(pcm, [cut])[0]["ratio_to_local_p99"] < 2
    pcm[cut:] += .02
    assert step_check(pcm, [cut])[0]["ratio_to_local_p99"] > 5
