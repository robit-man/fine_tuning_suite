from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pytest
import soundfile


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
from stream_breath_level import EDIT_END, EDIT_START, attach_breath_level, gain_curve
from score_breath_level import same_render_control
from score_talker_word_retention import paired_intervals, score_cohort


@pytest.mark.parametrize(("text", "compiled", "first_segment", "cursor", "split", "changed"), [
    ("[breath] Oh.", True, True, 0, 3840, True),
    ("[gasp] Oh.", True, True, 0, 3840, False),
    ("[breath] Oh.", False, True, 0, 3840, False),
    ("[breath] Oh.", True, False, 0, 3840, False),
    ("[breath] Oh.", True, True, 1, 3840, False),
    ("[breath] Oh.", True, True, 0, 5000, False),
])
def test_edit_stays_in_one_opening_packet(tmp_path, text, compiled, first_segment, cursor, split, changed):
    class Render:
        def __init__(self, core, language):
            self.off = 0

        def after_wav(self, waveform, offset):
            self.off += len(waveform)
            return waveform

    class Session:
        def refresh(self, core, slot, cursor=0):
            if self.loaded < 0:
                self.loaded = 0
                cond = {"ids": [19], "evv": np.array([[compiled]])}
                upstream.FG.prep(None, None, [self.text], ["en"], [cond])

    upstream = SimpleNamespace(EVTOK=True, Render=Render, Session=Session,
                               FG=SimpleNamespace(prep=lambda *args: None),
                               S=SimpleNamespace(P_ID=19), MK=SimpleNamespace(PT={"[breath]": 1}))
    attach_breath_level(upstream, -12, initial_segment=lambda _: first_segment, audit_dir=tmp_path)
    session = upstream.Session()
    session.text, session.loaded = text, -1
    session.R = upstream.Render(None, "en")
    session.refresh(None, 0, 0)
    source = np.ones(12000, dtype=np.float32)
    first = session.R.after_wav(source[:split], 0)
    session.refresh(None, 0, cursor)
    second = session.R.after_wav(source[split:], 0)
    result = np.concatenate((first, second))
    np.testing.assert_array_equal(result[:EDIT_START], source[:EDIT_START])
    np.testing.assert_array_equal(result[EDIT_END:], source[EDIT_END:])
    expected = gain_curve(-12) if changed else source[EDIT_START:EDIT_END]
    np.testing.assert_array_equal(result[EDIT_START:EDIT_END], expected)
    assert second[0] == first[-1] == 1
    packets = list(tmp_path.glob("*.pcm"))
    assert len(packets) == int(changed)
    if changed:
        np.testing.assert_array_equal(np.frombuffer(packets[0].read_bytes(), dtype="<i2"),
                                      np.full(len(second), 32767, dtype=np.int16))


def test_same_render_control_verifies_original_packet(tmp_path):
    audit = tmp_path / "raw-opening-packets"
    audit.mkdir()
    sent = np.arange(12000, dtype=np.int16)
    original = sent.copy()
    sent[EDIT_START:EDIT_END] //= 2
    packet = original[3840:11520].astype("<i2").tobytes()
    (audit / "1.pcm").write_bytes(packet)
    event = {"original_packet": "1.pcm", "original_packet_sha256": sha256(packet).hexdigest(),
             "packet_start": 3840, "packet_end": 11520}
    path, exact, delta = same_render_control(tmp_path, "opening", sent, event)
    recovered, _ = soundfile.read(path, dtype="int16")
    np.testing.assert_array_equal(recovered, original)
    assert exact and delta == pytest.approx(-6.02, abs=.01)
    sent[EDIT_END] = 0
    assert not same_render_control(tmp_path, "opening", sent, event)[1]


def test_word_retention_distinguishes_audible_first_word_and_exact_tail_evidence():
    original = {"transcript": "Ugh. Go!", "word_edits": 1, "audio_seconds": 2., "waveform_sha256": "original"}
    candidate = {"transcript": "Go!", "word_edits": 0, "audio_seconds": 2., "waveform_sha256": "candidate",
                 "words": [{"word": "Go!", "start_s": .6, "end_s": .8}]}
    rows = [{"id": "short", "reference": "Go.", "reference_words": 1,
             "arms": {"stock": original, "candidate": candidate}}]
    clusters = {"short": "one-speaker"}
    arms, details = score_cohort(rows, ("stock", "candidate"), clusters)
    assert arms["stock"]["first_word_matches"] == 0 and details[0]["arms"]["stock"]["first_word"] == "ugh"
    assert arms["candidate"]["first_word_matches"] == 1
    assert arms["candidate"]["median_seconds_after_last_word"] == pytest.approx(1.2)
    assert arms["stock"]["median_seconds_after_last_word"] is None
    assert paired_intervals(rows, ("stock", "candidate"), clusters, 100) == {"candidate": None}
