from math import log
from pathlib import Path

import numpy as np


def test_cadence_retimes_only_aligned_words_and_gaps(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    from probe_native_cadence import frame_targets, segments

    def anchor(index, start, stop, confidence=1.):
        return {"word_index": index, "native": {
            "start_s": start * .02, "end_s": stop * .02, "posterior_mean": confidence,
        }}

    anchors = [anchor(0, 2, 12), anchor(1, 14, 24), anchor(2, 25, 28, .5), anchor(3, 30, 40)]
    spans, used = segments(anchors, 42)
    assert [kind for _, _, kind in spans] == ["stock", "word", "gap", "word", "stock", "word", "stock"]
    assert list(used) == [0, 1, 3]
    amounts = {"word": log(1.5), "gap": log(2.)}
    assert frame_targets(spans, amounts, 0.) == [2, 10, 2, 10, 6, 10, 2]
    assert frame_targets(spans, amounts, 1.) == [2, 15, 5, 15, 6, 15, 2]


def test_packet_cadence_preserves_pitch_and_never_reads_the_next_packet(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    from probe_native_cadence_pcm import RATE, packet_scale

    samples = np.rint(10000 * np.sin(2 * np.pi * 200 * np.arange(16000) / RATE)).astype("<i2")
    clock, target = [0, 8000, 16000], [0, 11200, 19200]
    np.testing.assert_array_equal(packet_scale(samples, clock, clock, clock), samples)
    stretched = packet_scale(samples, clock, clock, target)
    assert len(stretched) == target[-1]
    audible = np.abs(np.fft.rfft(stretched[:11200] * np.hanning(11200)))
    pitch = audible.argmax() * RATE / 11200
    assert abs(pitch - 200) < 3
    changed = samples.copy()
    changed[8000:] = 20000
    np.testing.assert_array_equal(packet_scale(changed, clock, clock, target)[:11200], stretched[:11200])
    np.testing.assert_array_equal(stretched[11200:], samples[8000:])


def test_cadence_response_requires_both_recognizers_to_preserve_words(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    from fit_native_cadence_response import ARMS, select

    row = {"script": "one"}
    for recognizer in ("ctc", "whisper"):
        speech = {}
        for arm in ARMS:
            result = {"reference": "the same phrase", "reference_words": 3,
                      "word_edits": int(arm == "strong" and recognizer == "ctc")}
            speech[arm] = result if recognizer == "ctc" else {
                "normalized": result, "baked_voice_cosine": .9,
            }
        errors = dict.fromkeys(ARMS, 1.) | {"half": .75, "strong": .25}
        row[recognizer] = {"speech": speech, "timing": [("word", {"error": errors}), ("gap", {"error": errors})]}
    selected, results = select([row])
    assert selected == "half"
    assert results["strong"]["retention"]["whisper"]["word_edits_delta"] == 0
    assert not results["strong"]["eligible"]


def test_native_advance_tilt_keeps_zero_exact_and_bounds_the_control():
    import torch

    from training_suite.training.sophon_voice.advance import MAX_TILT, controls_digest, tilt_logits

    hidden = torch.tensor([[.1, -.5], [.7, .9]], dtype=torch.bfloat16)
    logits = torch.tensor([[.2, -.5, 2., -1.], [0., .6, 1., -2.]], dtype=torch.bfloat16)
    coeff = torch.zeros(3)
    torch.testing.assert_close(tilt_logits(hidden, logits, coeff), logits.float(), rtol=0, atol=0)
    coeff[-1] = 100.
    expected = logits.float() + MAX_TILT * torch.arange(4)
    torch.testing.assert_close(tilt_logits(hidden, logits, coeff), expected, rtol=0, atol=0)
    assert controls_digest({"b": coeff, "a": -coeff}) == controls_digest({"a": -coeff, "b": coeff})
    assert controls_digest({"b": coeff, "a": -coeff}) != controls_digest({"a": coeff, "b": -coeff})
