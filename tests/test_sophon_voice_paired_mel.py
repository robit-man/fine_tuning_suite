import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
sys.path[:0] = [str(ROOT), str(ROOT / "presentation")]
import audit_final_activity as ending
import audit_mel_coverage as coverage
import audit_mel_residuals as gap
import audit_paired_mel as audit
import check_mel_transfer as transfer
import fit_mel_articulation as articulation
import fit_mel_vowels as vowels
import fit_opening_distribution as openings
import fit_paired_mel as fit
import package_eleven_mel as archive
import package_eleven_onsets as onsets
import score_paired_mel as score

BANK = np.r_[
    np.linspace(10, 2950, 45), np.linspace(3100, 6900, 19), np.linspace(7100, 12000, 16)
]


def test_vowel_shape_measures_relative_movement_without_penalizing_common_color():
    labels = np.array(["AO", "AO", "IH", ""])
    names, group = vowels.grouping(labels)
    assert names == ["AO", "IH"]
    common = torch.ones(4, 19) * 0.2
    common[-1] = 9
    bands = torch.zeros(19)
    assert vowels.vowel_loss(common, bands, group) == 0
    common[2] *= -1
    assert vowels.vowel_loss(common, bands, group).item() == pytest.approx(0.04)
    with pytest.raises(ValueError, match="multiple distinct"):
        vowels.grouping(np.array(["AO", ""]))


def test_onset_windows_measure_band_energy_and_retain_incomplete_intervals():
    tone = np.sin(2 * np.pi * 500 * np.arange(4800) / 24000)
    row = {
        "id": "voice",
        "index": 0,
        "word": "you",
        "family": "family",
        "sha256": "digest",
        "excluded": [],
        "onset_weight": 0.25,
        "phones": [{"sample_24k": 480}],
    }
    label = onsets.onset(tone, row)
    assert label["speech_weight"] == 0.25
    assert label["windows"][:2] == [None, None]
    first = label["windows"][2]
    assert first["rms_dbfs"] == pytest.approx(-3.0103, abs=0.001)
    assert first["bands_dbfs"][1] == pytest.approx(-3.0103, abs=0.001)
    assert first["bands_dbfs"][3] < -90
    row["phones"][0]["sample_24k"] = 479
    assert onsets.onset(tone, row)["speech_weight"] == 0
    assert row["excluded"] == []
    with pytest.raises(ValueError, match="Unmapped"):
        onsets.onset(tone, {**row, "phones": []})


def test_quiet_pairs_reproduce_training_targets_with_uneven_family_sizes():
    rng = np.random.default_rng(7)
    rows = [
        {
            "id": str(i),
            "speaker": speaker,
            "family": family,
            "take_eligible": i != 4,
            "eligible": i != 4,
        }
        for i, (speaker, family) in enumerate(
            [("A", "a"), ("A", "a"), ("A", "b"), ("B", "a"), ("B", "c")]
        )
    ]
    waves = {str(i): rng.normal(size=960) for i in range(4)}
    weights, pairs, target = onsets.distribution(waves, rows)
    assert weights == {"0": 0.125, "1": 0.125, "2": 0.25, "3": 0.5}
    assert len(pairs) == 6
    assert sum(p["weight"] for p in pairs) == pytest.approx(1.0)
    np.testing.assert_allclose(
        target, openings.targets(waves, {"rows": rows}).numpy(), atol=1e-12, rtol=0
    )
    with pytest.raises(ValueError, match="inventory"):
        onsets.distribution(waves, rows[1:])


def test_vowel_high_tail_counts_both_directions_and_has_separate_peak_guard():
    centers = BANK.copy()
    centers[52] = 4499
    change = np.zeros((4, 19))
    positive = articulation.contrast_weights(centers).numpy() > 0
    change[:, positive] = np.array([1.1, -1.1, 0.1, 9.0])[:, None]
    stats = vowels.measure(change, np.array(["A", "B", "A", ""]), centers)
    assert stats["all"]["large"] == 2
    assert stats["all"]["n"] == 3
    assert stats["worst_pair_rms_db"] > 0
    a = {
        "classes": {"AA": {"n": 4}},
        "all": {"large": 2, "p90_db": 1.2},
        "worst_pair_rms_db": 0.4,
    }
    b = {**a, "all": {"large": 1, "p90_db": 1.1}, "worst_pair_rms_db": 0.5}
    assert vowels.compare(a, b) == {"halved": True, "p90": True, "relative": False}
    with pytest.raises(ValueError, match="inventory"):
        vowels.compare(a, {**b, "classes": {}})


def test_final_activity_uses_later_word_end_even_when_first_word_is_missing():
    samples = np.zeros(24000)
    samples[18000:18480] = 0.2
    last = {1: {"ctc": {"end_s": 0.45}, "whisper": [0.38, 0.50]}}
    result = ending.activity(samples, "two words", last)
    assert result["start_sample"] == 18000
    assert result["active_s"] == 0.02
    assert result["active_frames"] == [0]
    assert not result["first_supported"]
    assert ending.activity(samples, "two words", {0: last[1]}) is None
    clipped = ending.activity(samples[:18479], "two words", last)
    assert clipped["peak_dbfs"] is None
    assert clipped["active_frames"] == []


def test_final_activity_limits_totals_to_paired_unmarked_endings():
    first_missing = {"activity": {"first_supported": False, "active_s": 0.62}}
    full = {"activity": {"first_supported": True, "active_s": 0.16}}
    missing = {"activity": None}
    rows = [
        {
            "id": "cue",
            "terminal_cue": True,
            "stock": first_missing,
            "candidate": first_missing,
        },
        {
            "id": "added",
            "terminal_cue": False,
            "stock": first_missing,
            "candidate": full,
        },
        {"id": "other", "terminal_cue": False, "stock": full, "candidate": missing},
    ]
    report = ending.summarize(rows)
    assert (report["unmarked_endings"], report["paired"]) == (2, 1)
    assert report["stock"]["added"] == 1
    assert report["stock"]["paired_active_s"] == 0.62
    assert report["stock"]["long"] == ["added"]
    assert report["candidate"]["missing"] == ["other"]
    with pytest.raises(ValueError, match="repeated ids"):
        ending.summarize(rows * 2)


def test_balanced_robust_loss_keeps_signed_teacher_and_equal_position_weight():
    pred = torch.zeros(4, requires_grad=True)
    target = torch.tensor([-4.0, 2.0, 2.0, 0.0])
    first = torch.tensor([True, False, False, False])
    later = torch.tensor([False, True, True, False])
    loss = vowels.balanced_error(pred, target, first, later, True)
    loss.backward()
    assert loss.item() == pytest.approx(2.5)
    assert pred.grad.tolist() == [0.5, -0.25, -0.25, 0]
    with pytest.raises(ValueError, match="Distinct"):
        vowels.balanced_error(pred, target, first, first)


def test_vowel_selection_keeps_index_zero_and_rejects_lower_distortion_miss():
    def result(passed, worst):
        return {"passes": passed, "vowels": {"omitted": {"worst_pair_rms_db": worst}}}

    assert (
        vowels.choose([result(True, 0.3), result(False, 0.1), result(True, 0.5)]) == 0
    )
    assert vowels.choose([result(False, 0.2)]) is None


def test_opening_moments_exclude_self_and_leave_later_audio_out():
    x = torch.arange(1200, dtype=torch.float32)
    pair = torch.stack((x, -x))
    pair[1, 960:] = 10
    weights = torch.tensor([0.3, 0.7])
    assert openings.moments(pair, weights).tolist() == pytest.approx([-1, 1], abs=1e-5)
    assert openings.moments(pair.flip(0), weights.flip(0)).tolist() == pytest.approx(
        [-1, 1], abs=1e-5
    )
    with pytest.raises(ValueError, match="population"):
        openings.moments(pair[:, :959], weights)


def test_opening_weights_preserve_speaker_and_family_balance():
    rows = [
        {"speaker": speaker, "family": family}
        for speaker, family in [("a", "x"), ("a", "x"), ("a", "y"), ("b", "x")]
    ]
    assert openings.family_weights(rows).tolist() == [0.125, 0.125, 0.25, 0.5]
    with pytest.raises(ValueError, match="two training speakers"):
        openings.family_weights(rows[:3])


def test_distribution_gradient_is_limited_to_first_forty_ms():
    wave = torch.randn(5, 1300, requires_grad=True)
    openings.population_loss(wave, torch.tensor([0.04, 0.03])).backward()
    assert wave.grad[:, :960].abs().sum() > 0
    assert wave.grad[:, 960:].count_nonzero() == 0


def test_articulation_cost_balances_classes_and_ignores_unpaired_frames():
    w = articulation.balance(np.array(["stop", "", "nasal", "stop"]))
    assert w.tolist() == [0.25, 0.0, 0.5, 0.25]
    with pytest.raises(ValueError, match="Missing consonant"):
        articulation.balance(np.array([""]))


def test_contrast_penalty_matches_a_direct_frontend_measurement():
    centers = BANK.copy()
    centers[52] = 4499
    x = np.random.default_rng(25).normal(size=(8, 80))
    change = np.random.default_rng(12).normal(size=(8, 19))
    out = x.copy()
    out[:, fit.geometry(centers)] -= change / fit.LEVEL
    expected = audit.contrast(x, centers) - audit.contrast(out, centers)
    np.testing.assert_allclose(
        change @ articulation.contrast_weights(centers).numpy(), expected, atol=1e-6
    )


def test_fewer_changed_consonants_can_still_fail_an_individual_class():
    def metrics(a, b):
        return {
            "all": {"affected": a + b},
            "groups": {
                "stop": {"affected": a, "positions": 8, "p90_db": a / 8},
                "nasal": {"affected": b, "positions": 5, "p90_db": b / 5},
            },
        }

    assert articulation.checks(metrics(7, 1), metrics(1, 2)) == {
        "halved": True,
        "count": False,
        "p90": False,
    }
    after = metrics(1, 1)
    after["groups"]["stop"]["positions"] = 7
    with pytest.raises(ValueError, match="Changed class"):
        articulation.checks(metrics(7, 1), after)


def test_mel_label_preserves_eligible_word_mass_without_low_confidence_phones():
    phone = {
        "posterior": 0.5,
        "sample_24k": 480,
        "symbol": "W",
        "category": "approximant",
    }
    row = {
        "phones": [phone, dict(phone, posterior=0.4), phone],
        "onset_weight": 0.04,
        "excluded": [],
    }
    values = np.array([[0, 3], [1, 6]])
    phones = archive.label(row, values)["phones"]
    assert [p["mel_weight"] for p in phones] == [0.02, 0, 0.02]
    assert phones[0]["contrast_db"] == [3, 6]
    assert phones[1]["excluded"] == ["low_phone"]
    row["excluded"] = ["transcript"]
    assert all(p["mel_weight"] == 0 for p in archive.label(row, values)["phones"])


def test_mel_label_keeps_null_alignment_and_rejects_out_of_grid_phone():
    row = {"phones": [], "onset_weight": 0.0, "excluded": ["timing"]}
    assert archive.label(row, np.zeros((2, 1))) == row
    row["phones"].append({"sample_24k": 480})
    with pytest.raises(ValueError, match="Missing emission frame"):
        archive.label(row, np.zeros((2, 1)))


def test_gap_peak_can_move_inside_the_same_pause():
    labels = {"target": np.array([False, True, True]), "sites": np.array([-1, 0, 0])}
    levels = {"stock": np.array([-15, -20, -24]), "full": np.array([-15, -27, -21])}
    (site,) = gap.sites(labels, levels, [])
    assert site["peak_dbfs"]["full"] == -21
    assert site["at_stock_peak"]["full"] == -27
    assert site["peak_s"] == pytest.approx(0.03)


def test_consonant_proximity_stays_within_each_recording():
    groups = coverage.summarize(
        [("a", 1, "AH", 0), ("a", 3, "T", 0.5), ("b", 3, "W", -0.8)]
    )
    assert groups["consonant"]["positions"] == 2
    assert groups["near"]["reduced"] == 1
    assert groups["far"]["increased"] == 1
    assert groups["approximant_far"]["positions"] == 1


def test_coverage_rejects_duplicate_phone_positions():
    with pytest.raises(ValueError, match="Duplicate phone position"):
        coverage.summarize([("a", 1, "T", 0), ("a", 1, "AH", 0)])


def test_local_log_contrast_ignores_constant_gain_and_linear_tilt():
    centers = BANK.copy()
    centers[52] = 4499
    x = np.arange(80) / 10
    assert audit.contrast(x, centers) == pytest.approx(0, abs=1e-12)
    x[(centers >= 4000) & (centers < 4500)] += 1
    assert audit.contrast(x - 3, centers) == pytest.approx(fit.LEVEL)
    with pytest.raises(ValueError, match="80 finite"):
        audit.contrast(np.full(80, np.nan), centers)


def test_require_both_clocks_both_bandwidths_and_majority_of_families():
    rows = [
        {"pair": str(i), "family": str(i), "native_sha256": str(i), "frame": 0}
        for i in range(4)
    ]
    values = np.tile([5.0, 4.0, 1.0, 0.0], (4, 1))
    assert audit.summarize(rows, values)["passes"]
    values[:2, 3] = 2
    assert not audit.summarize(rows, values)["passes"]
    assert not audit.summarize(rows[1:], values[1:])["passes"]


def test_signed_target_uses_only_consistent_peak_or_valley():
    levels = np.zeros((3, 4, 80))
    levels[0, :2, 48:51] = 1
    levels[1, :2, 48:51] = -1
    levels[2, :2, 48:51] = 1
    levels[2, 3, 48:51] = 2
    bins = fit.geometry(BANK)
    target = fit.supervision(levels, bins, 4, True)
    np.testing.assert_allclose(target[:, 4], [4, -4, 0])
    assert fit.supervision(levels, bins, 4, False)[1, 4] == 0


def test_spectral_loss_matches_measuring_adjusted_log_mel_directly():
    bins = fit.geometry(BANK)
    x = np.random.default_rng(1).normal(size=(7, 80))
    delta = np.random.default_rng(2).normal(size=(7, 19))
    corrected = x.copy()
    corrected[:, bins] -= delta / fit.LEVEL
    np.testing.assert_allclose(
        fit.curvature(x, bins) - fit.curvature(corrected, bins),
        fit.change_in_contrast(torch.from_numpy(delta)).numpy(),
        atol=1e-12,
    )


def test_history_does_not_leak_between_recordings_or_use_future():
    x = torch.randn(8, 80)
    take = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    context = fit.history(x, take)
    assert torch.equal(context[:5], fit.history(x[:5], take[:5]))
    assert torch.equal(context[4:], fit.history(x[4:], take[4:]))
    assert not context[4, 80:].any()


@torch.no_grad()
def test_prefix_batch_independence_limit_and_zero_control():
    model = fit.MelResidual(BANK, 0.9, 0.1, True, 0.5)
    x = torch.randn(2, 80, 22)
    assert torch.equal(x, model(x, 0))
    torch.testing.assert_close(model(x)[1:], model(x[1:]))
    full, err = transfer.predict(model, x[0].numpy(), np.array([3, 15, 20, 22]))
    assert err < 2e-6
    assert np.max(abs(full - x[0].numpy())) * fit.LEVEL < 0.901
    with pytest.raises(ValueError, match="schedule"):
        transfer.predict(model, x[0].numpy(), np.array([4, 10, 16]))
    with pytest.raises(ValueError, match="strength"):
        model(x, 1.1)


def test_quiet_changes_are_suppressed_even_at_maximum_activation():
    model = fit.MelResidual(BANK, 0.9, 0.3, True, 0.5)
    with torch.no_grad():
        model.net[-1].bias.fill_(40)
        x = torch.zeros(1, 80, 5)
        assert (model(x) - x).abs().max() * fit.LEVEL < 0.01


def test_phone_comparison_uses_original_clock_and_keeps_failures():
    def vowel(sample, prob=1):
        return {
            "posterior": prob,
            "sample_24k": sample,
            "symbol": "AA",
            "category": "vowel",
        }

    words = [
        {},
        {
            "word": "one",
            "index": 1,
            "phones": [vowel(2300), vowel(3000), vowel(4400, 0.49)],
        },
        {"word": "two", "index": 2, "phones": [vowel(5100, 0.4), vowel(5400)]},
    ]
    kept, missing = score.positions(words, 10000)
    assert len(kept) == 1 and kept[0]["class"] == "later" and kept[0]["frame"] == 6
    assert missing == {"context": 1, "posterior": 3}


def test_both_strengths_require_coverage_and_ordered_effect():
    data = [
        {
            "phones": [
                {
                    "class": k,
                    "stock": 5.0,
                    "full": 4.4 if k != "consonant" else 5.1,
                    "half": 4.7,
                }
                for k in ("first", "later", "consonant")
            ],
            **{arm: {"speech": [0.1], "active": [0.1]} for arm in ("full", "half")},
        }
        for _ in range(16)
    ]
    assert all(all(v["checks"].values()) for v in score.measurements(data).values())
    assert not score.measurements(data[:-1])["full"]["checks"]["later"]
    for r in data:
        r["phones"][0]["half"] = 4.3
    assert not score.measurements(data)["half"]["checks"]["ordered"]
    assert not score.measurements(data)["full"]["checks"]["ordered"]
