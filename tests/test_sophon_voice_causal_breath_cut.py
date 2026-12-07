from pathlib import Path
import sys

import numpy as np
import pytest


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
from probe_causal_breath_cut import AFTER_CUT, CUT_SAMPLES, RATE, opportunities, word_playback
from replay_opening_word_guard import cut_with_crossfade


PACKETS = [{"seconds": 0, "samples": 3840}, {"seconds": .30, "samples": 7680}, {"seconds": .95, "samples": 7680}]


def test_first_edit_uses_only_already_arrived_pcm():
    source = np.random.default_rng(4).integers(-2000, 2000, RATE, dtype=np.int16)
    index, start, stop, original_features = next(opportunities(source, PACKETS))
    assert index == 1 and stop - start == CUT_SAMPLES
    assert stop + AFTER_CUT <= sum(packet["samples"] for packet in PACKETS[:index + 1])
    changed = source.copy()
    changed[stop + AFTER_CUT:] = 26000
    assert next(opportunities(changed, PACKETS))[3] == original_features
    edited = cut_with_crossfade(source, start, stop - start, 480)
    np.testing.assert_array_equal(edited[:start], source[:start])
    np.testing.assert_array_equal(edited[start + 480:], source[stop + 480:])


def test_removing_audio_cannot_advance_a_word_waiting_for_its_packet():
    sample = 3840 + 7680
    stock, stock_gap = word_playback(PACKETS, sample, None, 180)
    candidate, candidate_gap = word_playback(PACKETS, sample, (1, 4320, 8160, 1.0), 180)
    assert stock == candidate == .95
    assert candidate_gap - stock_gap == pytest.approx(.16)
