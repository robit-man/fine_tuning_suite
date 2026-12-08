from pathlib import Path
import sys

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
from replay_isolated_breath import FADE_SAMPLES, HOP, SEAM_PAUSE_SAMPLES, join_cue


def test_isolated_breath_keeps_every_lexical_sample_and_matches_control_clock():
    cue = np.full(4 * HOP, 2500, dtype="<i2")
    speech = np.arange(8 * HOP, dtype="<i2") + 1500
    treatment, delay, gain = join_cue(cue.tobytes(), speech.tobytes(), -16)
    offset = 2 * (len(cue) + SEAM_PAUSE_SAMPLES)
    assert treatment[offset:] == delay[offset:] == speech.tobytes()
    assert len(treatment) == len(delay)
    assert delay[:offset] == bytes(offset)
    assert treatment[2 * len(cue):offset] == bytes(SEAM_PAUSE_SAMPLES * 2)
    samples = np.frombuffer(treatment[:2 * len(cue)], dtype="<i2")
    assert 0 < gain < 1
    assert samples[0] == samples[-1] == 0
    assert samples[FADE_SAMPLES] > samples[FADE_SAMPLES // 2] > 0
