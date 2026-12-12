from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def pitch_imports(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))


def test_normalized_spoken_word_cost_preserves_numeric_value_and_negation():
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    from audit_native_pitch_retention import normalized_counts

    normalizer = EnglishTextNormalizer({})
    reference = "Do not set it to nine thousand two hundred."
    assert normalized_counts(reference, "Don't set it to 9,200.", normalizer)["word_edits"] == 0
    assert normalized_counts(reference, "Don't set it to 9,100.", normalizer)["word_edits"] == 1
    assert normalized_counts(reference, "Do set it to 9,200.", normalizer)["word_edits"] == 1


def test_scoped_pitch_preserves_pcm_outside_word_and_avoids_integer_wrap():
    from scope_native_pitch_pcm import scope_samples

    stock = np.full(1200, 32767, dtype=np.int16)
    controlled = np.full(1200, -32768, dtype=np.int16)
    scoped = scope_samples(stock, controlled, 120, 1000)
    np.testing.assert_array_equal(scoped[:120], stock[:120])
    np.testing.assert_array_equal(scoped[1000:], stock[1000:])
    assert scoped[120] > 32000
    assert scoped[600] == -32768
    assert stock[600] == 32767
