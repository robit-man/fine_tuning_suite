import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice")
)
import audit_final_activity as activity
import audit_terminal_lead as lead
import fit_first_sounds as fit
import fit_terminal_readiness as timing
import label_first_sounds as labels
import package_eleven_releases as releases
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
