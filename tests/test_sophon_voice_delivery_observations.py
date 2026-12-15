import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
from package_delivery_observations import join


@pytest.fixture
def sample():
    provider = {
        "id": "one",
        "sha256": "abc",
        "file": "provider/one.wav",
        "split": "train",
        "synthetic": True,
        "text": "Speech",
        "script_family": "line",
        "requested_style": "fear",
        "requested_strength": 1,
        "speaker": "first",
        "lexical_exact_both": False,
    }
    record = {"provider": provider, "text": "Speech", "family": "line", "split": "train"}
    note = {"sha256": "abc", "features": ["breathy", "pause"], "observation": "Soft break."}
    return record, note, {"provider/one.wav": "abc"}


def test_provider_notes_do_not_multiply_or_relabel_missed_words(sample):
    record, note, audio = sample
    labels = join([record, record], [note], audio)
    assert len(labels) == 1
    item = labels[0]
    assert item["model_observed_features"] == ["breathy", "pause"]
    assert item["requested_style"] == "fear" and item["human_review"] is None
    assert item["lexical_exact_both"] is False


def test_provider_notes_require_complete_unique_coverage_and_known_features(sample):
    record, note, audio = sample
    for notes in ([], [note, note], [dict(note, sha256="wrong")], [dict(note, features=["unknown"])]):
        with pytest.raises(ValueError):
            join([record], notes, audio)
    with pytest.raises(ValueError, match="inventory"):
        join([record], [note], {**audio, "provider/two.wav": "def"})


def test_reject_evaluation_data_and_inconsistent_delivery_targets(sample):
    record, note, audio = sample
    for change in ({"split": "test"}, {"synthetic": False}, {"requested_style": "neutral"}):
        changed = dict(record, provider={**record["provider"], **change})
        with pytest.raises(ValueError, match="training"):
            join([record, changed], [note], audio)


def test_offset_alignment_excludes_silent_clips_and_matching_initial_words():
    import numpy as np
    from audit_opening_frames import describe

    samples = np.zeros(24000)
    samples[2400:3360] = np.sin(np.arange(960)) * 0.1
    rows = [{"pcm": samples, "first": word, "id": i} for i, word in enumerate(["an", "an", "or"])]
    rows.append({"pcm": np.zeros_like(samples), "first": "quiet", "id": 3})
    data = describe(rows)
    assert data["clips"] == 4
    assert data["windows"][0]["pcm_40ms"]["median"] is None
    active = data["active_40ms"]
    assert active["median_offset_ms"] == 100
    assert active["correlation"]["pairs"] == 2
    assert active["correlation"]["median"] == pytest.approx(1)
    assert describe(rows[-1:])["active_40ms"]["correlation"] is None
