import sys
from pathlib import Path

import numpy as np
import soundfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
from score_talker_endpoint_factorial import compare, tail_metrics


def test_endpoint_metrics_require_agreement_on_the_actual_last_word(tmp_path):
    audio = tmp_path / "reply.wav"
    soundfile.write(audio, np.ones(24000) * .03, 24000)
    first = {"words": [{"word": "Right.", "end_s": .40}]}
    second = {"word_spans": [{"word": "RIGHT", "end_s": .50}]}
    measured = tail_metrics(audio, ["right"], first, second)
    assert measured == {"last_word_end_s": .50, "tail_s": .50, "tail_energy_above_minus_50_dbfs_s": .50}
    second["word_spans"].append({"word": "later", "end_s": .65})
    assert tail_metrics(audio, ["right"], first, second) is None


def test_decoder_schedule_variance_does_not_change_recorded_frame_identity():
    before = {"frame_trace": [[12, "same"]], "schedule": [[[1], [2]]], "sha256": "first",
              "samples": 10000, "first_pcm_ms": 51., "both_first": True, "both_ending": True,
              "edits": {"whisper": 0, "ctc": 0}, "endpoint": None}
    after = {**before, "schedule": [[[1], [1, 1]]], "sha256": "second"}
    result = compare(before, after)
    assert result["frames_exact"] and not result["schedule_exact"] and not result["pcm_exact"]
    assert result["tail_s_delta"] is None
