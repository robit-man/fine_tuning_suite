from math import log
from pathlib import Path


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
