import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice")
)
import audit_cue_residuals as cue
import audit_final_activity as activity
import audit_terminal_lead as lead
import audit_training_phones as phones
import fit_first_sounds as fit
import fit_terminal_readiness as timing
import label_first_sounds as labels
import package_eleven_releases as releases
import paired_gap_inventory as gaps
import register_first_sounds as intro
from fit_punctuation_advance import Ending


def test_reserved_script_is_never_in_training_and_reused_openings_are_rejected():
    names = "time table two tower talk".split()
    dictionary = {word: ("T",) for word in names}
    lines = ["T\t" + "\t".join(names)]
    rows = intro.register(lines, dictionary, set())
    assert [r["split"] for r in rows] == ["train"] * 4 + ["holdout"]
    with pytest.raises(ValueError, match="overlapping"):
        intro.register(lines, dictionary, {("time",)})
    with pytest.raises(ValueError, match="pronunciation"):
        intro.register(lines, {**dictionary, "table": ("R",)}, set())
    with pytest.raises(ValueError, match="overlapping"):
        intro.register([lines[0].replace("tower", "talk")], dictionary, set())


def path(symbol="B", start=1200, length=3):
    return dict(
        transition_weight=1,
        excluded=[],
        curve=dict(start_sample_24k=start, rms_dbfs=[0] * 4 * length),
        path=[
            dict(category="stop", symbol=symbol, sample_24k=start + 240, posterior=0.9),
            dict(
                category="vowel",
                symbol="EH",
                sample_24k=start + 480 * length - 240,
                posterior=0.8,
            ),
        ],
    )


def test_complete_sound_bins_and_padding_do_not_extend_the_supervision():
    x = torch.ones((2, 11520)) * 0.1
    bins, mask = fit.speech_grid([path(length=2), path(length=6)])
    assert mask.sum(1).tolist() == [2, 6]
    assert fit.path_loss(x, x, bins, mask, 7.5) == 0
    y = x.clone()
    y[0, 2160:5000] *= 0.1
    y[1, :1200] *= 0.1
    assert fit.path_loss(y, x, bins, mask, 7.5) == 0
    y[0, 1200:1680] *= 0.5
    y.requires_grad_()
    loss = fit.path_loss(y, x, bins, mask, 7.5)
    assert loss > 0
    loss.backward()
    assert y.grad.isfinite().all()
    assert y.grad[0, 1200:1680].abs().sum() > 0
    assert y.grad[0, 2160:].abs().sum() == 0
    data = fit.stats(y.detach(), x, bins, mask, 7.5)
    assert data["contrast_mae_db"] == pytest.approx(3.0103, abs=1e-4)
    assert data["level_mae_db"] == pytest.approx(6.0206 / 8, abs=1e-4)


def test_grid_rejects_uncertain_and_out_of_window_phones():
    row = path()
    row["path"][1]["posterior"] = 0.3
    for invalid in (
        row,
        path(start=0),
        path(start=11000),
        {**path(), "unusable": ["disputed"]},
    ):
        with pytest.raises(ValueError):
            fit.speech_grid([invalid])


def test_local_band_loss_matches_the_audit_and_only_updates_three_frames():
    t = np.arange(11520) / 24000
    x = 0.02 * np.sin(2 * np.pi * 600 * t) + 0.01 * np.sin(2 * np.pi * 7100 * t)
    x[720:1200] = 0
    audit = phones.band_levels(x[720:2160].reshape(3, -1))
    expected = np.stack([audit["speech"], audit["high"]], axis=1)
    expected = 10 * np.log10(1e-5 + 10 ** (expected / 10))
    wave = torch.tensor(x[None], requires_grad=True)
    bins, _ = fit.speech_grid([path()])
    actual = fit.speech_bands(wave, bins)
    np.testing.assert_allclose(actual.detach().numpy()[0], expected, atol=1e-6)
    assert actual[0, 0].tolist() == pytest.approx([-50, -50])
    actual.sum().backward()
    grad = wave.grad[0]
    assert grad.isfinite().all() and grad[1200:2160].abs().sum() > 0
    assert grad[:720].count_nonzero() == grad[2160:].count_nonzero() == 0
    with pytest.raises(ValueError, match="Incomplete"):
        phones.band_levels(x[:479].reshape(1, -1))


def test_activity_requires_complete_frames_beyond_the_later_end():
    grid = np.sin(2 * np.pi * 100 * np.arange(480) / 24000) * 0.1
    x = np.r_[np.zeros(8400), grid, np.zeros(480), grid[:479]]
    assert phones.trailing(x, None) is None
    assert phones.trailing(x, dict(last_end_s=0.1, active_frames=[0])) == dict(
        observed=2, active=1, bass_above_speech=1, high_above_minus50=0
    )
    assert phones.trailing(x, dict(last_end_s=1.0, active_frames=[]))["observed"] == 0
    with pytest.raises(ValueError, match="changed"):
        phones.trailing(x, dict(last_end_s=0.1, active_frames=[1]))


def test_band_gate_checks_both_bands_against_the_matched_control(monkeypatch):
    monkeypatch.setattr(fit.prior, "checks", lambda x: {"weak_speech": False})
    base = dict(
        paths=17,
        windows=81,
        band_windows=51,
        first_mae_db=1,
        contrast_mae_db=1,
        spectrum=1,
        speech_band_mae_db=1,
        high_band_mae_db=1,
    )
    stats = {key: {"transition": base.copy()} for key in ("joint", "level", "parent")}
    stats["joint"]["transition"]["speech_band_mae_db"] = 0.99
    result = fit.checks(stats, bands=True)
    assert result["speech_band_mae_db"] and not result["high_band_mae_db"]
    assert not result["weak_speech"]
    stats["level"]["transition"]["band_windows"] -= 1
    with pytest.raises(ValueError, match="Incomplete"):
        fit.checks(stats, bands=True)


def timed_case(deadline=0.5):
    ticks = np.arange(1, 9) * 0.16
    return Ending("a", "voice", (), ticks, ticks[:, None], None, 0.2, deadline, 1.4)


def test_activity_cost_preserves_unsupported_examples_and_rejects_bad_pairs():
    row = timed_case()
    item = dict(
        id="a",
        speaker="voice",
        native={"tail": dict(active=30, observed=40)},
        human={"tail": dict(active=5, observed=20)},
    )
    report = {"rows": [item]}
    cost = timing.acoustic_costs([row], report)
    assert cost == {"a": 0.5}
    w = timing.decision_weights([row], cost, 2)
    assert w.tolist() == pytest.approx([0.125] * 3 + [2.125] + [0.125] * 4)
    assert timing.decision_weights([timed_case(1.5)], cost, 2).sum() == 1
    item["human"]["tail"] = None
    assert timing.acoustic_costs([row], report) == {"a": 0}
    item["human"]["tail"] = dict(active=5, observed=3)
    with pytest.raises(ValueError, match="Impossible"):
        timing.acoustic_costs([row], report)
    with pytest.raises(ValueError, match="only training"):
        timing.acoustic_costs([row], {"rows": [item, item]})


def test_earliest_step_accounts_for_stalls_and_rejects_unreachable_decisions():
    row = timed_case()
    actual = dict(
        id="a",
        exit_ready_s=None,
        human_aligned_deadline_s=row.deadline,
        original_end_s=row.stock_end,
    )
    report = dict(rows=[actual])
    assert timing.cost_report(report, {"a": 0.5}) == pytest.approx(
        dict(wait=0.9, weighted=1.35)
    )
    assert timing.attainable([row], report)["avoidable_wait_s"] == pytest.approx(0.76)
    actual["exit_ready_s"] = row.ticks[4]
    result = timing.attainable([row], report)
    assert result["minimum_wait_s"] == pytest.approx(0.14)
    assert result["avoidable_wait_s"] == pytest.approx(0.16)
    for invalid in (0.48, 0.71):
        actual["exit_ready_s"] = invalid
        with pytest.raises(ValueError, match="Inconsistent"):
            timing.attainable([row], report)


def test_first_safe_step_margin_fits_both_sides_and_requires_decision_evidence():
    row = timed_case()
    costs = {"a": 0.7}
    model = timing.fit_margin([row], costs=costs, strength=10)
    y = timing.logit(model, row)
    assert np.isfinite(y).all() and y[2] < 0 < y[3]
    with pytest.raises(ValueError, match="Missing"):
        timing.fit_margin([timed_case(1.5)], costs=costs, strength=10)
    with pytest.raises(ValueError, match="Invalid"):
        timing.fit_margin([row], costs=costs, strength=float("nan"))


def test_sampling_equalizes_sound_classes_and_requires_word_clock_agreement():
    rows = [path(), path(), path("D")]
    assert fit.sampling_weights(rows).tolist() == [0.5, 0.5, 1.0]
    assert "no_shared_first_word" in labels.eligibility(rows[0], None)
    assert "different_first_sound" in labels.eligibility(
        rows[0], {"ctc": {"start_s": 0.22}}
    )
    assert labels.eligibility(rows[0], {"ctc": {"start_s": 0.06}}) == []


def test_pcm_change_before_final_word_and_truncation_use_the_native_clock():
    a = np.zeros(48000, dtype=np.int16)
    b = a.copy()
    b[23999] = 1
    result = lead.compare(a, b, 10, 1)
    assert result["clearance_samples"] == -1
    assert result["lead_samples"] == 39 * 960 - 23999
    assert lead.prefix(a, a[:24000]) == lead.prefix(a[:24000], a) == 24000
    assert lead.prefix(a, a) == 48000
    with pytest.raises(ValueError, match="clock"):
        lead.compare(a, b, 10, 2.1)


def test_speech_margin_covers_the_later_clock_and_preserves_longer_deadlines():
    row = Ending("a", "one", (), None, None, None, 1.0, 1.7, 3.0)
    clock = dict(
        prior=dict(word_end_s=1, human_aligned_deadline_s=1.7),
        native=dict(last_end_s=1.3),
    )
    guarded = timing.protected_deadlines([row], {"a": clock}, 0.62)[0]
    assert guarded.deadline == pytest.approx(1.92)
    assert row.deadline == 1.7
    clock["native"] = None
    assert timing.protected_deadlines([row], {"a": clock}, 0.62) == [row]
    clock["prior"]["word_end_s"] = 0.9
    with pytest.raises(ValueError, match="Changed"):
        timing.protected_deadlines([row], {"a": clock}, 0.62)


def test_changed_waveform_requires_both_clocks_to_claim_speech_clearance():
    a = np.zeros(48000, dtype=np.int16)
    b = a[:24000]
    row = dict(
        stock=dict(activity=dict(last_end_s=1.01)), candidate=dict(activity=None)
    )
    assert activity.first_change(a, a, row) is None
    assert activity.first_change(a, b, row)["clearance_samples"] is None
    row["candidate"]["activity"] = {"last_end_s": 0.99}
    assert activity.first_change(a, b, row) == {
        "identical_samples": 24000,
        "clearance_samples": -240,
    }


def test_cue_comparison_distinguishes_the_two_interventions():
    x = np.zeros(48000)
    y = x.copy()
    y[11999] = 1
    assert cue.comparison(x, y, x[:36000]) == dict(
        last_opening_change=11999, first_timing_change=36000
    )
    assert cue.comparison(x, x, x) == dict(
        last_opening_change=None, first_timing_change=None
    )
    y[12000] = 1
    with pytest.raises(ValueError, match="later samples"):
        cue.comparison(x, y, x)


def test_cue_audit_keeps_unreliable_intervals_out_of_speech_supervision(monkeypatch):
    x = np.zeros(24000)
    clock = [
        dict(word="go", start_s=0.0, end_s=0.2),
        dict(word="on", start_s=0.4, end_s=0.6),
    ]
    w = dict(reference="Go on.", words=clock)
    c = dict(word_spans=clock)
    monkeypatch.setattr(cue, "supported_words", lambda *args: {0: {}})
    gap = cue.measure_gap(x, 1, c, w)
    assert gap["status"] == "weak_anchor" and gap["frames"] == 10
    monkeypatch.setattr(cue, "supported_words", lambda *args: {0: {}, 1: {}})
    assert cue.measure_gap(x, 1, c, w)["status"] == "supported"
    assert (
        cue.measure_gap(x, 1, c, {**w, "words": clock[:1]})["status"]
        == "disputed_transcript"
    )


def test_activity_straddling_a_changed_sample_is_never_double_counted():
    activity = dict(start_sample=24000, active_frames=[0, 1, 3], complete_frames=4)
    assert cue.activity_parts(dict(identical_samples=24500), activity) == dict(
        before=1, across=1, after=1
    )
    assert cue.activity_parts(dict(identical_samples=24480), activity) == dict(
        before=1, across=0, after=2
    )
    assert cue.activity_parts(None, activity) is None
    with pytest.raises(ValueError, match="Invalid"):
        cue.activity_parts(
            dict(identical_samples=24500), {**activity, "active_frames": [4]}
        )


def test_release_keeps_the_last_vowel_and_marks_unobserved_tails():
    sample = np.zeros(9600)
    sample[1200:1680] = 0.1
    sample[1680:2160] = 0.05
    word = dict(
        id="take",
        index=0,
        family="one",
        word="about",
        training_weight=0.1,
        excluded=[],
        alignment=dict(ctc={"end_s": 0.12}, whisper=[0, 0.16]),
    )
    phones = [
        dict(category=category, sample_24k=480 * i + 480, posterior=0.9)
        for i, category in enumerate(["vowel", "stop", "vowel", "stop"])
    ]
    row = dict(**word, sha256="input", onset_weight=0.1, phones=phones)
    result = releases.label(sample, row, word, True)
    assert result["path"] == phones[-2:]
    assert result["curve"]["final_minus_vowel_db"] == pytest.approx(-6.0206, abs=1e-4)
    assert result["post_speech"]["last_end_s"] == 0.16
    assert result["post_speech"]["complete_frames"] == 0
    assert result["post_speech"]["peak_dbfs"] is None
    assert result["release_weight"] == 0.1
    phones[-1]["posterior"] = 0.45
    result = releases.label(sample, row, word, False)
    assert result["excluded"] == ["weak_release"]
    assert result["release_weight"] == 0
    assert result["post_speech"] is None
    phones[-1]["sample_24k"] -= 1
    with pytest.raises(ValueError, match="clock"):
        releases.label(sample, row, word, False)


def test_release_preserves_prior_exclusions_and_distinct_words():
    word = dict(
        id="take",
        index=0,
        family="one",
        word="no",
        training_weight=0,
        excluded=["timing"],
        alignment=None,
    )
    row = dict(
        **word,
        sha256="input",
        onset_weight=0,
        phones=[dict(category="vowel", sample_24k=480, posterior=0.9)],
    )
    result = releases.label(np.ones(960), row, word, True)
    assert result["release_weight"] == 0 and result["excluded"] == ["timing"]
    assert result["curve"]["final_minus_vowel_db"] == 0
    assert result["post_speech"] is None
    with pytest.raises(ValueError, match="Different source"):
        releases.label(np.ones(960), row, {**word, "word": "yes"}, True)


def test_gap_evidence_requires_shared_clocks_and_removes_recording_level_offset():
    def record(level):
        f = dict(
            low=level - 20, speech_band=level - 30, high=level - 40, rms=level - 15
        )
        return dict(
            speech_reference_dbfs=level,
            speech_frames=10,
            sites=[
                dict(index=1, frames=[f], supported=True),
                dict(index=2, frames=[f], supported=False),
                dict(index=3, frames=[], supported=True),
            ],
        )

    row = dict(native=record(-12), human=record(-19))
    assert gaps.pair_sites(row["native"]["sites"], row["human"]["sites"]) == [1]
    assert set(gaps.contrast(row, 1)["difference"].values()) == {0}
    row["native"]["sites"][0]["frames"][0]["low"] += 6
    assert gaps.contrast(row, 1)["difference"]["low"] == 6
    row["human"]["speech_frames"] = 0
    with pytest.raises(ValueError, match="speech reference"):
        gaps.contrast(row, 1)
