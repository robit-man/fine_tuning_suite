import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice")
)
import audit_phone_context as context
import audit_phone_peaks as peaks
import audit_phone_repeat as repeat
import audit_phone_shape as shape
import audit_phone_spectrum as spectrum
import package_phone_shape as package


def event(pair, phone, value, family="a", future=1, symbol="AH"):
    return {
        "family": family,
        "pair": pair,
        "phone": phone,
        "index": 1,
        "delta": {0: [value, value]},
        "symbol": symbol,
        "category": "vowel",
        "future": future,
        "last": False,
        "excluded": [],
    }


def test_compare_later_sounds_requires_same_recording_and_separate_decoder_control():
    rows = [
        event("a", 0, 8),
        event("a", 1, 2, future=2),
        event("b", 0, 12),
        event("c", 1, -9),
    ]
    result = context.compare(rows, 1)["contrasts"]
    assert result["later"]["positions"] == 1
    assert result["later"]["median"] == [6, 6]
    assert result["same_symbol"]["passes"]
    assert not result["same_future"]["passes"]
    assert result["same_symbol_future"]["median"] is None


def test_no_double_counting_multiple_phonetic_repetitions_in_a_single_script():
    observations = [(event(str(i), 0, 8), [8, 8]) for i in range(20)]
    observations.append((event("x", 0, -8, family="b"), [-8, -8]))
    result = context.aggregate(observations, 1)
    assert (
        result["median"] == [0, 0] and result["families"] == 2 and not result["passes"]
    )


def test_contiguous_width_and_flank_are_separate_and_censor_is_explicit():
    clock = np.arange(61) * 24
    power = np.full(61, 0.01)
    power[29:32] = [0.26, 1, 0.26]
    power[40] = 0.5
    peak, reason = package.peak((clock, power), 720)
    assert peak["width_ms"] == 3 and peak["peak_sample"] == 720 and reason is None
    assert peak["isolation_db"] == pytest.approx(10 * np.log10(2))
    assert peak["fraction_5ms"] == pytest.approx(1.54 / power[15:46].sum())
    power[15:30] = 0.5
    peak, reason = package.peak((clock, power), 720)
    assert peak["censored"] and reason == "censored"
    assert package.peak((clock, power), 10) == (None, "edge")
    assert package.peak((clock, power * 0), 720) == (None, "quiet")


def test_new_shape_weight_cannot_rescue_excluded_word_or_unsupported_sound():
    clock = np.arange(101) * 24
    power = np.full(101, 0.01)
    power[[25, 50, 75]] = 1
    word = {
        "id": "sample",
        "family": "a",
        "word": "see",
        "index": 1,
        "excluded": [],
        "onset_weight": 0.2,
        "sha256": "pin",
        "phones": [
            {"symbol": "IY", "category": "vowel", "posterior": p, "sample_24k": i * 600}
            for i, p in enumerate([0.5, 0.499, 0.75], 1)
        ],
    }
    rows = package.label(word, (clock, power))["phones"]
    assert [r["shape_weight"] for r in rows] == [0.1, 0, 0.1]
    word["excluded"] = ["transcript"]
    with pytest.raises(ValueError, match="excluded"):
        package.label(word, (clock, power))
    word["onset_weight"] = 0
    assert not any(
        p["shape_weight"] for p in package.label(word, (clock, power))["phones"]
    )


def test_censored_peaks_never_enter_width_screen():
    native = {"width_ms": 2, "isolation_db": 5, "fraction_5ms": 0.8}
    ref = {"width_ms": 4, "isolation_db": 2, "fraction_5ms": 0.5}
    row = {
        "family": "a",
        "pair": "p",
        "native": native,
        "reference": ref,
        "issues": ["censored"],
    }
    result = shape.compare([row], 1)
    assert not result["passes"] and result["complete"]["positions"] == 0
    assert result["including_censored"]["positions"] == 1
    assert shape.compare([{**row, "issues": []}], 1)["passes"]


def test_spectral_profile_finds_right_band_and_rejects_incomplete_context():
    t = np.arange(960) / 24000
    x = np.sin(2 * np.pi * 1000 * t) + 0.1 * np.sin(2 * np.pi * 6700 * t)
    p = spectrum.profile(x, 480)
    assert p[1, 2] == pytest.approx(-20, abs=0.01)
    assert p[0, 2] < -80 and p[2, 2] < -80
    assert np.allclose(spectrum.profile(0.25 * x, 480), p)
    with pytest.raises(ValueError, match="Missing"):
        spectrum.profile(x, 200)


def test_broad_screen_requires_both_lower_bands_and_quartiles():
    x = np.full((3, 4), 4.0)
    assert spectrum.summary([(event("a", 0, 1), x)], 1)["passes"]
    x[1, 0] = 2.99
    assert not spectrum.summary([(event("a", 0, 1), x)], 1)["passes"]


def test_fixed_peak_histogram_weights_scripts_and_checks_reference_dominance():
    x = np.zeros(241)
    x[85] = 2
    y = np.zeros_like(x)
    y[90] = 2
    native = peaks.summarize([("a", x)] * 5 + [("b", y)], 3000, 7000)
    assert native["peak_fraction_200"]["4200"] == 0.5
    assert native["peak_fraction_50"]["4250"] == 0.5
    assert not peaks.candidates({"native": native, "reference": native})
    assert peaks.candidates(
        {"native": native, "reference": peaks.summarize([("a", y)], 3000, 7000)}
    ) == {"4200"}


def test_separate_confirmation_excludes_right_edge_and_keeps_script_denominators():
    def point(f):
        return dict(
            peak=f,
            incoming=f,
            out=f,
            change_db=0,
            incoming_db=0,
            out_db=0,
            **{"class": "first"},
        )

    records = [{"id": str(i), "rows": [point(4000)]} for i in range(29)]
    assert not repeat.summarize(records, "first")["passes"]
    records.append({"id": "new", "rows": [point(4500)] * 40})
    result = repeat.summarize(records, "first")
    assert result["passes"] and result["hits"] == 29 and result["positions"] == 69
    assert result["fractions"]["peak"] == pytest.approx(29 / 30)
    with pytest.raises(ValueError, match="Repeated"):
        repeat.summarize([*records, records[0]], "first")
