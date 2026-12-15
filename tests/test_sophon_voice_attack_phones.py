import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
from align_attack_phones import align
from audit_attack_phones import measure, summarize
from build_attack_targets import guards, references, targets
from extend_attack_training import overlaps
from fit_attack_selector import (
    GUARDS,
    acoustics,
    adjacent,
    append_progress,
    cutoff,
    report,
)
from fit_attack_transfer import training, weights
from package_eleven_phones import annotate

SPEC = {"vocabulary": {"<pad>": 0, "s": 1, "i": 2, "iː": 3}, "stride": 320, "field": 400, "rate": 16000}


def test_phone_center_and_alias_mass_are_on_original_pcm_clock():
    posterior = np.array([[1, 0, 0, 0], [0.1, 0.9, 0, 0], [1, 0, 0, 0], [0.05, 0, 0.65, 0.3], [1, 0, 0, 0]])
    entries, status = align(["see"], posterior, {"see": ("S", "IY")}, SPEC)
    assert status == "aligned"
    first, last = entries[0]["phones"]
    assert first["sample_24k"] == 779 and last["sample_24k"] == 1739
    assert last["posterior"] == pytest.approx(0.95)
    assert first["category"] == "fricative" and last["category"] == "vowel"


def test_alignment_rejects_missing_unknown_and_repeated_phones_without_blank():
    posterior = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])
    assert align(["some"], posterior, {}, SPEC) == ([], "unmapped")
    assert align(["a"], posterior, {"a": ("AH",)}, SPEC) == ([], "inventory")
    assert align(["s", "s"], posterior, {"s": ("S",)}, SPEC) == ([], "unreachable")
    with pytest.raises(ValueError, match="probabilities"):
        align(["s"], posterior * 2, {"s": ("S",)}, SPEC)


def test_no_training_weight_for_weak_misaligned_or_previously_excluded_evidence():
    word = {"id": "a", "word": "s", "family": "s", "index": 0, "excluded": [], "training_weight": 0.3}

    def aligned(confidence):
        return {"status": "aligned", "words": [{"index": 0, "word": "s", "phones": [{"posterior": confidence}]}]}

    assert annotate(word, aligned(0.5), "pin", 0.5)["onset_weight"] == 0.3
    assert not annotate(word, aligned(0.4999), "pin", 0.5)["onset_weight"]
    assert not annotate(word, {"status": "unmapped"}, "pin", 0.5)["onset_weight"]
    assert not annotate({**word, "excluded": ["transcript"]}, aligned(1), "pin", 0.5)["onset_weight"]
    with pytest.raises(ValueError, match="Mismatched"):
        annotate({**word, "word": "t"}, aligned(1), "pin", 0.5)


def test_energy_reference_is_invariant_to_overall_gain():
    t = np.arange(9600) / 24000
    wave = np.sin(2 * np.pi * 1000 * t) + 0.1 * np.sin(2 * np.pi * 8000 * t)
    for factor in (0.1, 0.5):
        result = measure(wave * factor, 4800)
        for period in result.values():
            assert period["high_over_context"] == pytest.approx(-20, abs=0.001)
            assert period["high_over_frame"] == pytest.approx(-20, abs=0.001)
    assert measure(wave, 2399) is None
    assert measure(np.zeros_like(wave), 4800) is None


def test_missing_controls_do_not_count_as_evidence():
    result = summarize([], "provider", 5, 0)
    assert not result["passes"] and result["missing_positions"] == 0


def test_guards_do_not_wrap_and_unmapped_takes_are_unknown():
    aligned = {
        "status": "aligned",
        "words": [
            {"phones": [{"category": "fricative", "posterior": 0.6, "sample_24k": 100}]},
            {"phones": [{"category": "vowel", "posterior": 0.4, "sample_24k": 1050}]},
        ],
    }
    protect, uncertain = guards(4, aligned, 0.5, 1)
    assert protect.tolist() == [True, True, False, False]
    assert uncertain.tolist() == [False, False, True, False]
    assert guards(6, {"status": "unmapped", "words": []}, 0.5, 1)[1].all()


def test_reference_median_uses_unique_native_positions_and_both_contrasts():
    def example(context, frame):
        return {
            "issues": [],
            "measurements": {"0": {"high_over_context": context, "high_over_frame": frame}},
            "first": {"sample_24k": 540},
            "sha256": "clock",
        }

    def pair(a, b):
        return {"index": 1, "word": "on", "initial": "vowel", "native": example(10, 10), "human": example(a, b)}

    result = references({"human": {"observations": [pair(1, 1), pair(3, 5), pair(2, 8)]}})
    assert len(result) == 1
    event = result["clock", 1]
    assert event["excess_db"] == [8, 5] and event["paired_readings"] == 3
    assert targets(5, [(1, event)], {}, 3)[0].tolist() == [False, True, False, False, False]
    assert not targets(5, [(1, event)], {"quiet": np.ones(5, bool)}, 3)[0].any()
    assert not targets(5, [(1, event)], {}, 6)[0].any()
    assert not targets(5, [(1, {**event, "class": "stop"})], {}, 3)[0].any()


def test_coverage_does_not_cross_recordings_and_protection_is_mandatory():
    target = np.arange(12) == 5
    take = np.arange(12) // 6
    near = adjacent(target, take)
    assert np.flatnonzero(near).tolist() == [4, 5]
    masks = {k: np.arange(12) == i for i, k in enumerate(GUARDS)}
    masks.update(positive=target, take=take, near=near)
    assert report(target, masks)["passes"]
    assert not report(target | masks["uncertain"], masks)["passes"]
    assert not report(np.arange(12) == 6, masks)["reached"]
    assert not report(np.zeros(12, bool), masks)["passes"]


def test_acoustic_features_stop_at_first_available_prefix():
    rng = np.random.default_rng(1)
    mel = rng.normal(size=(80, 80))
    ends = np.array([40, 56, 72, 80])
    full = acoustics(mel, ends)
    for i, length in enumerate(ends):
        np.testing.assert_array_equal(full[:length], acoustics(mel[:, :length], ends[: i + 1]))


def test_no_progress_trace_substitution_for_changed_recording():
    src = {
        k: 1
        for k in (
            "id",
            "waveform_sha256",
            "latent_sha256",
            "text_alignment",
            "native_adapter_plans",
            "native_decoder_batches",
            "tagged_text",
            "native_replay_exact",
        )
    }
    extra = {**src, "advance_dynamics": [2]}
    assert append_progress(src, extra)["advance_dynamics"] == [2]
    with pytest.raises(ValueError, match="trace"):
        append_progress(src, {**extra, "text_alignment": 3})


def test_reject_embedded_training_script_in_either_direction():
    assert overlaps(("a", "b", "c"), {("b", "c")})
    assert overlaps(("a", "b"), {("a", "b", "c")})
    assert not overlaps(("at", "home"), {("a", "home")})


def test_transfer_weighting_separates_calibration_and_balances_supervision():
    fields = {
        "positive": np.array([1, 0, 0, 0], bool),
        "near": np.array([1, 1, 0, 0], bool),
        "guard": np.array([0, 1, 1, 0], bool),
    }
    auxiliary = {k: np.tile(v, 3) for k, v in fields.items()}
    auxiliary["x"] = np.ones((12, 1))
    x, y, w = training(np.arange(4)[:, None], fields, auxiliary, np.array([1, 1, 1, 0], bool))
    assert len(x) == 15 and x.max() == 2
    assert y.sum() == 4 and not y[1]
    assert w[y].sum() == pytest.approx(w[~y].sum())
    assert w[:3].sum() == pytest.approx(w[3:].sum())
    with pytest.raises(ValueError, match="Conflicting"):
        weights(fields["positive"], fields["near"], fields["near"])


def test_calibration_keeps_tied_guard_scores_out():
    guard = np.arange(10) == 4
    scores = np.zeros(10)
    scores[[4, 7]] = 0.8
    cut = cutoff(scores, guard, guard)
    assert cut == 0.8 and not (scores > cut).any()


def test_guarded_selection_is_never_counted_as_a_clean_neighbor():
    from audit_attack_selector import reason

    first = {"index": 2, "phones": [{"sample_24k": 600, "posterior": 0.9, "category": "vowel"}]}
    aligned = {"words": [first], "status": "aligned"}
    mask = np.zeros(5, bool)
    assert reason(1, aligned, set(), mask, mask) == "unpaired_vowel"
    assert reason(1, aligned, {2}, mask, mask) == "other_paired_vowel"
    assert reason(1, aligned, set(), ~mask, ~mask) == "protected"


def test_per_fold_upper_bound_never_uses_a_tied_guard_score():
    from audit_attack_selector import theoretical_limit

    ids = np.arange(10)
    masks = {k: ids % 5 == 0 for k in GUARDS}
    masks.update(positive=ids % 5 == 1, take=ids // 5, near=ids % 5 < 3, fold=ids // 5)
    result = theoretical_limit(np.array([0.3, 0.3, 0, 0, 0, 0.5, 0.6, 0, 0, 0]), masks)
    assert result["reached"] == 1 and result["selected"] == 1


def test_temporal_history_never_sees_future_or_previous_utterance():
    from fit_attack_local import history

    actual = history(np.array([0, 0, 0, 1, 1, 4]), 2)
    assert actual.tolist() == [[0, 0, 0], [0, 0, 1], [0, 1, 2], [3, 3, 3], [3, 3, 4], [5, 5, 5]]
    with pytest.raises(ValueError, match="ordered"):
        history(np.array([2, 2, 1]), 2)


def test_auxiliary_and_held_examples_never_supply_regression_labels():
    import torch
    from fit_attack_local import assemble

    x = np.arange(8, dtype=np.float32)[:, None]
    masks = {"take": np.arange(8) // 4, "guard": np.arange(8) % 4 == 0, "vowel": np.arange(8) % 4 == 2}
    aux = {
        "take": np.zeros(3, int),
        "x": x[:3],
        "guard": np.array([1, 0, 0], bool),
        "positive": np.array([0, 0, 1], bool),
    }
    values, indices, _, _, labels = assemble(
        x, masks, aux, np.array([np.nan, 5, 6, np.nan, 12, 13, 14, 15]), masks["take"] == 0, 2
    )
    assert list(values.flatten().numpy()) == [0, 1, 2, 3, 0, 1, 2]
    assert indices[4].tolist() == [4, 4, 4]
    assert torch.nonzero(labels[:, 1]).flatten().tolist() == [1, 2]
    assert labels[1, 0].item() == pytest.approx(0.5)


def test_excess_uses_both_measures_and_backpropagates_only_at_labeled_positions():
    import torch
    from fit_attack_local import objective, supervision

    event = {"frame": 1, "excess_db": [8, 5]}
    y = supervision([{"frames": 3, "events": [event]}], {"take": np.zeros(3), "paired": np.arange(3) == 1})
    assert y[1] == 5 and np.isnan(y[0])
    pred = torch.zeros(3, 3, requires_grad=True)
    regression = torch.tensor([[0.0, 0.0], [0.5, 3.0], [0.0, 0.0]])
    objective(pred, torch.zeros(3, 2), torch.ones(3, 2), regression).backward()
    assert torch.isfinite(pred.grad).all()
    assert torch.nonzero(pred.grad[:, 2]).flatten().tolist() == [1]
