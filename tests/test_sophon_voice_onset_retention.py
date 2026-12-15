import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice")
)
import audit_consonant_coverage as coverage
import audit_onset_phones as phones
import audit_terminal_pairs as terminals
import fit_onset_retention as onset
import fit_terminal_readiness as duration
import package_eleven_consonants as consonants


def test_join_has_no_duplicate_prefix_or_missing_samples_at_160ms():
    first = torch.arange(3840)[None, :]
    second = torch.arange(11520)[None, :]
    second[:, :3840] = -1
    joined = onset.join_audio(first, second)
    assert torch.equal(joined[0], torch.arange(11520))
    windows = onset.first_frames(joined.repeat(2, 1), torch.tensor([3360, 4320]))
    assert windows.shape == (2, 3, 480)
    assert torch.equal(windows[0].flatten(), torch.arange(3360, 4800))
    assert torch.equal(windows[1].flatten(), torch.arange(4320, 5760))
    with pytest.raises(ValueError, match="Incomplete"):
        onset.first_frames(first, torch.tensor([4320]))
    with pytest.raises(ValueError, match="Incomplete"):
        onset.first_frames(joined, torch.tensor([-1]))
    with pytest.raises(ValueError, match="emissions"):
        onset.join_audio(first, second[:, :-1])


def test_speech_threshold_uses_weights_exclusions_and_local_peak():
    def row(i, weight, db):
        return {
            "id": "voice",
            "index": i,
            "speech_weight": weight,
            "excluded": [] if weight else ["uncertain"],
            "first_phone": {"symbol": "K"},
            "windows": [None] * 3 + [{"rms_dbfs": v} for v in (db, -20, -22)],
        }

    rows = [row(1, 0.92, -30), row(2, 0.08, -50), row(3, 0, -65)]
    assert onset.soft_threshold(rows) == (10, 2)
    with pytest.raises(ValueError, match="Repeated"):
        onset.soft_threshold(rows + rows)
    rows[2]["speech_weight"] = 0.25
    with pytest.raises(ValueError, match="eligibility"):
        onset.soft_threshold(rows)


@pytest.mark.parametrize("direct", [True, False])
def test_preservation_penalizes_soft_frames_and_keeps_gradients_local(direct):
    ref = torch.ones((2, 3, 480)) * 0.1
    ref[:, 0] *= 0.1
    assert onset.retention(ref, ref, 10, direct=direct).item() == 0
    pred = ref.clone()
    pred[:, 0] *= 0.5
    pred.requires_grad_()
    loss = onset.retention(pred, ref, 10, direct=direct)
    loss.backward()
    assert pred.grad.isfinite().all() and pred.grad[:, 0].abs().sum() > 0
    assert pred.grad[:, 1:].abs().sum() == 0
    other = ref.clone()
    other[:, 1] *= 0.5
    assert onset.retention(other, ref, 10, direct=direct) < loss
    speech = onset.measurements(pred.detach(), ref, 10)
    assert speech["frames"] == 6 and speech["weak"] == 2
    assert speech["weak_mae_db"] == pytest.approx(6.0206, abs=1e-4)


def test_retention_withholds_replay_for_a_regression_in_soft_windows():
    stock = {"median_dbfs": -30, "signal": {"median": 0.4, "pairs": 12}}
    speech = {
        "frames": 96,
        "weak": 17,
        "weak_mae_db": 1.2,
        "spectrum": 0.1,
        "p90_db": 1.2,
    }
    joint = {
        "median_dbfs": -55,
        "signal": {"median": 0.1, "pairs": 12},
        "dominant": 7,
        "median_rise_db": 6.0,
        "protected_mae_db": 1.0,
        "speech": {**speech, "spectrum": 0.08},
    }
    stats = {
        "stock": {**stock, "median_rise_db": 7},
        "parent": {"speech": speech},
        "joint": joint,
    }
    assert not onset.checks(stats)["weak_speech"]
    joint["speech"]["weak_mae_db"] = 0.7
    assert all(onset.checks(stats).values())
    joint["speech"]["weak"] -= 1
    with pytest.raises(ValueError, match="coverage"):
        onset.checks(stats)


def test_terminal_clock_tracks_remaining_spoken_and_punctuation_frames():
    rows = terminals.hold_report([0, 1, 1, 1, 2, 2, 3], (2,), 0.32)
    assert rows["last_token_steps"] == 3
    assert rows["late_steps"] == 5
    assert rows["late_spoken"] == 2
    assert rows["late_punctuation"] == 2
    assert rows["late_stop"] == 1
    with pytest.raises(ValueError, match="ending cursor"):
        terminals.hold_report([0, 2, 1], (2,), 0.32)


def test_unpaired_sources_stay_visible_outside_paired_activity_totals():
    native = {"duration_s": 3.0, "last_end_s": 1.8, "active_s": 0.7}
    human = {"duration_s": 3.0, "last_end_s": 2.8, "active_s": 0}
    row = {
        "id": "full",
        "native": native,
        "human": human,
        "prior": {"exit_ready_s": 2.0},
        "holds": {"late_spoken": 3, "late_punctuation": 2, "late_stop": 1},
    }
    result = terminals.summarize([row, {**row, "id": "unpaired", "human": None}])
    assert result["native"]["active_s"] == 0.7
    assert result["human"]["unsupported"] == ["unpaired"]
    assert result["native_long_without_paired_clock"] == ["unpaired"]
    assert result["held_speech_endings"]["long"]["triggered"] == 1
    assert result["supported"] == 1


def test_phone_support_never_counts_protected_or_missing_first_sounds():
    def sample(p, pos):
        return {"phones": [{"symbol": "B", "posterior": p, "peak_frame": pos}]}

    rows = [
        {"stock": sample(0.8, 1), "joint": sample(0.4, 3), "protected": False},
        {"stock": sample(0.3, 2), "joint": sample(0.5, 2), "protected": False},
        {"stock": sample(0.9, 1), "joint": sample(0.3, 2), "protected": True},
        {"stock": sample(0.8, 1), "joint": {"phones": []}, "protected": False},
    ]
    result = phones.comparison(rows, "joint")
    assert result["compared"] == 2 and result["same_peak"] == 1
    assert result["gained"] == result["lost"] == result["changed_over_20ms"] == 1
    rows[0]["joint"]["phones"][0]["symbol"] = "D"
    with pytest.raises(ValueError, match="Different expected"):
        phones.comparison(rows, "joint")


def test_position_thresholds_protect_both_full_and_held_early_scores():
    row = SimpleNamespace(
        features=np.array([[1.0, 0, 0], [1.0, 0, 1], [1.0, 0, 1]]),
        ticks=np.array([0.02, 0.04, 0.06]),
        deadline=0.06,
    )
    model = (np.array([5.0, 0.0, -3.0]), 0.0)
    held = [np.array([2.0, 3.0, 30.0])]
    adjusted, fold, full = duration.calibrate_positions(
        [row], model, held, [duration.logit(model, row)]
    )
    assert np.array_equal(fold[0], [2, 5, 32])
    assert np.array_equal(full[0], [5, 4, 4])
    assert np.array_equal(duration.logit(adjusted, row), full[0])
    assert model[0][2] == -3
    row.deadline = 0.04
    with pytest.raises(ValueError, match="both types"):
        duration.calibrate_positions([row], model, held, [duration.logit(model, row)])


def test_wait_includes_unchanged_duration_if_readout_never_fires():
    rows = [
        dict(original_end_s=2.4, human_aligned_deadline_s=2.0, exit_ready_s=exit_s)
        for exit_s in (None, 1.6, 2.1)
    ]
    assert duration.wait_seconds({"rows": rows}) == pytest.approx(0.5)


def test_focused_duration_changes_fit_and_rejects_invalid_scales():
    row = SimpleNamespace(
        features=np.eye(4), ticks=np.array([0.01, 0.12, 0.18, 0.7]), deadline=0.16
    )
    base = duration.fit_duration([row])
    focused = duration.fit_duration([row], focus=2)
    assert np.isfinite(focused[0]).all() and not np.allclose(base[0], focused[0])
    for f in (0, -1, np.nan):
        with pytest.raises(ValueError, match="positive focus"):
            duration.fit_duration([row], focus=f)


def test_consonant_levels_are_centered_on_the_first_emission_and_vowel():
    def phone(t, category):
        return {"sample_24k": t, "category": category, "posterior": 0.9}

    path = [
        phone(240, "stop"),
        phone(720, "approximant"),
        phone(1200, "vowel"),
        phone(1680, "stop"),
    ]
    onset = dict(
        id="example",
        index=0,
        word="test",
        family="x",
        sha256="pin",
        speech_weight=0.25,
        first_phone=path[0],
        excluded=[],
    )
    x = np.repeat([0.1, 0.05, 0.2, 0.3], 480)
    row = consonants.transition(x, path, onset)
    assert row["path"] == path[:3] and row["transition_weight"] == 0.25
    assert row["curve"]["start_sample_24k"] == 0
    assert len(row["curve"]["rms_dbfs"]) == 12
    assert row["curve"]["vowel_minus_start_db"] == pytest.approx(6.0206, abs=1e-4)
    path[1]["posterior"] = 0.49
    row = consonants.transition(x, path, onset)
    assert row["transition_weight"] == 0 and "weak_path" in row["excluded"]
    path[1]["sample_24k"] += 1
    with pytest.raises(ValueError, match="clock"):
        consonants.transition(x, path, onset)


def test_missing_or_clipped_consonant_paths_cannot_gain_weight():
    onset = dict(
        id="example",
        index=1,
        word="x",
        family="example",
        sha256="pin",
        speech_weight=0,
        first_phone=None,
        excluded=["unmapped"],
    )
    x = np.ones(960)
    row = consonants.transition(x, [], onset)
    assert row["transition_weight"] == 0 and row["curve"] is None
    vowel = dict(sample_24k=580, posterior=0.8, category="vowel")
    start = dict(sample_24k=100, posterior=0.8, category="fricative")
    for path, cause in (([vowel], "vowel_initial"), ([start, vowel], "clipped_window")):
        row = consonants.transition(
            x,
            path,
            {**onset, "first_phone": path[0], "excluded": [], "speech_weight": 1},
        )
        assert row["transition_weight"] == 0 and cause in row["excluded"]


def test_supported_phone_is_distinct_from_eligible_transition():
    def row(p, weight):
        return dict(path=[dict(posterior=p, symbol="B")], transition_weight=weight)

    stats = coverage.coverage(
        [row(0.9, 0.2), row(0.5, 0), row(0.2, 0), dict(path=[], transition_weight=0)]
    )
    assert stats["total"] == 4
    assert stats["first_symbols"] == {"B": 2}
    assert stats["eligible_symbols"] == {"B": 1}


def test_duration_selection_uses_folds_and_keeps_rejected_trials(monkeypatch):
    def group(delay, early=0):
        return dict(
            triggered=1,
            before_human_aligned_deadline=early,
            rows=[dict(exit_ready_s=delay, human_aligned_deadline_s=0)],
        )

    model = (np.array([1.0, 2.0, 3.0]), 4.0)
    base = group(1)
    previous = dict(
        model=dict(
            objective="remaining_time",
            features=list(duration.DURATION_FEATURES),
            weights=model[0].tolist(),
            bias=model[1],
            cutoff=5,
        ),
        speaker_folds=base,
        train=base,
    )
    calls = iter(
        [
            (base, base),
            (group(1), group(0.2)),
            (group(0.4), group(0.3, 1)),
            (group(0.2), group(1.1)),
            (group(0.6), group(0.9)),
        ]
    )
    monkeypatch.setattr(
        duration, "calibrate", lambda *a, **kw: (model, 5, *next(calls))
    )
    plan = dict(kind="terminal_deadline_focus_v1", focus_steps=[None, 4, 2, 1])
    result, comparison = duration.select_frontier([], plan, previous)
    assert result[2] == group(0.6)
    assert [r["passes"] for r in comparison["trials"]] == [False, False, False, True]
    assert comparison["selected"] == 3
    with pytest.raises(ValueError, match="registered comparison"):
        duration.select_frontier([], {**plan, "focus_steps": [1]}, previous)
