import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from sklearn.ensemble import ExtraTreesClassifier
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
from audit_pause_context import energy, regions
from capture_pause_context import observer
from fit_pause_context import PauseContext, cutoff, dataset, report
from fit_pause_cursor import forest_state, inputs, predict
from fit_pause_spectrum import PauseSpectrum, loss_for, metrics
from replay_pause_spectrum import preserve_pitch
from score_pause_spectrum import quantify


def test_gap_consensus_requires_three_complete_frames_of_same_site():
    labels = np.array(["gap"] * 14 + ["speech", "gap"])
    sites = np.repeat([0, 0, 0, 1, 1, 2, -1, 2], 2)
    sites[11] = 3
    gap, core, speech = regions(labels, sites)
    assert np.flatnonzero(gap).tolist() == [0, 1, 2, 3, 4]
    assert np.flatnonzero(core).tolist() == [1]
    assert np.flatnonzero(speech).tolist() == [7]
    with pytest.raises(ValueError):
        regions(labels[1:], sites[1:])


def test_loss_measures_same_frequency_bands_and_clock_as_pcm_audit():
    t = np.arange(480 * 8) / 24000
    x = 0.04 * np.sin(2 * np.pi * 75 * t) + 0.01 * np.sin(2 * np.pi * 1000 * t)
    ref = energy(x)
    assert (ref["peak_hz"][1:-1] == 75).all()
    audio = torch.tensor(x, dtype=torch.float32).unsqueeze(0).requires_grad_()
    low, speech, _ = metrics(F.pad(audio, (240, 240), mode="reflect"))
    np.testing.assert_allclose(low.detach()[0], ref["low"], atol=1e-4)
    np.testing.assert_allclose(speech.detach()[0], ref["speech_band"], atol=1e-4)
    mask = torch.zeros_like(low, dtype=torch.bool)
    assert loss_for(audio, audio.detach(), mask, ~mask, -60).item() == 0
    mask[0, 3] = True
    loss_for(audio, audio.detach(), mask, ~mask, -60).backward()
    assert torch.isfinite(audio.grad).all() and audio.grad.abs().sum() > 0
    assert not audio.grad[:, :1200].count_nonzero() and not audio.grad[:, 2160:].count_nonzero()


@pytest.mark.parametrize("channels", (3, 8))
def test_only_selected_low_channels_can_change(channels):
    model = PauseSpectrum(channels)
    x = torch.zeros(2, 80, 6)
    mask = torch.zeros(2, 6, dtype=torch.bool)
    mask[0, 2] = True
    assert torch.equal(x, model(x, mask))
    with torch.no_grad():
        model.net[-1].bias.fill_(20)
    assert model(x, mask, 0) is x
    y = model(x, mask, 0.5)
    assert y.count_nonzero() == channels
    assert (y[0, :channels, 2] == 2.5).all()
    with pytest.raises(ValueError):
        model(x, mask.float())
    with pytest.raises(ValueError):
        model(x, mask, 1.1)


def test_context_uses_available_frames_only():
    rng = np.random.default_rng(185)
    clip = {name: rng.normal(size=(80, 25)) for name in ("features", "mel")}
    short = {name: value[:, :16] for name, value in clip.items()}
    for ahead in (0, 3):
        model = PauseContext(True, ahead)
        assert torch.equal(model.inputs(short)[: 16 - ahead], model.inputs(clip)[: 16 - ahead])
    row = {
        "id": "example",
        "text_alignment": {"token_ids": [0, 1, 2], "pre_step_cursors": [0] * 12},
        "advance_dynamics": [[i, 0, 0, 0, 0, 0, 0, 0] for i in range(12)],
    }
    tokens = SimpleNamespace(decode=lambda ids, **kwargs: ["start", ",", "end"][ids[0]])
    for joint in (False, True):
        np.testing.assert_array_equal(inputs(short, row, tokens, joint), inputs(clip, row, tokens, joint)[:16])
    with pytest.raises(ValueError, match="Reserve"):
        dataset({}, "held")


def test_numeric_forest_reproduces_probabilities_and_rejects_truncation(tmp_path):
    x = np.random.default_rng(4).normal(size=(80, 6)).astype(np.float32)
    model = ExtraTreesClassifier(n_estimators=6, random_state=16).fit(x, x[:, 0] > 0)
    np.savez(tmp_path / "model.npz", **forest_state(model))
    with np.load(tmp_path / "model.npz", allow_pickle=False) as table:
        assert np.array_equal(predict(table, x), model.predict_proba(x)[:, 1])
        with pytest.raises(ValueError, match="Incomplete"):
            predict({**table, "lengths": table["lengths"][:-1]}, x)


def test_cutoff_ties_and_protected_speech():
    data = np.array([1.0, 0.7, 0.7, 0.7, 0.2])
    assert (data > cutoff(data, np.ones(5, bool), 0.4)).sum() == 1
    with pytest.raises(ValueError):
        cutoff(data, np.zeros(5, bool), 0.4)


def test_site_denominators_and_a_single_damaged_active_frame():
    mask = np.arange(1000) == 0
    target = np.arange(1000) < 4
    batch = {
        "sites": np.zeros(1000),
        "utterance": np.arange(1000),
        "target": target,
        "mask": mask,
        "core": target,
        "speech": ~target,
        "gap": target,
        "original_low": np.full(1000, -40),
        "corrected_low": np.where(mask, -52, -40),
        "original_speech": np.full(1000, -50),
        "corrected_speech": np.full(1000, -50),
    }
    det = report(mask, 0.5, batch)
    score = quantify(batch, det)
    assert score["passes"] and score["improved_sites"] == 1 and score["target_sites"] == 4
    assert score["all_targets_drop_db"] == 0 and score["selection_drop_db"] == 12
    batch["corrected_speech"][50] = -57
    missed = quantify(batch, det)
    assert missed["checks"]["speech_p99"] and not missed["passes"]
    with pytest.raises(ValueError):
        quantify(batch, dict(det, correct=3))
    mask[50] = True
    assert not report(mask, 0.5, batch)["checks"]["speech"]


class Pitch(torch.nn.Module):
    def forward(self, x, finalize=True):
        return x[:, 0]


def test_pitch_restore_and_observation_unwind_on_error():
    hift = SimpleNamespace(f0_predictor=Pitch())
    curve = torch.arange(6)[None, None, :].float()
    windows = [(SimpleNamespace(mel_cum=curve), 1, True)]

    def vocode(hift, windows):
        assert torch.equal(hift.f0_predictor(torch.zeros(1, 1, 5)), curve[:, 0, 1:])
        return [torch.zeros(5 * 480)]

    trace = {"pitch": [], "end": 3 * 480, "windows": []}
    preserve_pitch(hift, windows, curve, observer(vocode, trace))
    assert trace["pitch"][0].tolist() == [3, 4, 5] and trace["end"] == 6 * 480
    with pytest.raises(ValueError, match="Missing"):
        preserve_pitch(hift, windows, curve, observer(lambda *_: [], trace))
    assert not hift.f0_predictor(torch.zeros(1, 1, 5)).count_nonzero()


def test_synthetic_pauses_preserve_disagreement_and_protect_extra_recognized_speech():
    from package_eleven_pauses import annotate

    audio = np.zeros(24003)
    take = {
        "id": "x",
        "sha256": "abc",
        "text": "Take care",
        "samples": len(audio),
        "word_clock_transcripts": {"ctc": "TAKE CARE", "whisper": "Take care"},
        "word_edits": {"ctc": 0, "whisper": 0},
        "lexical_exact_both": True,
    }
    spans = [
        {"start_s": 0, "end_s": 0.2, "word": "take", "posterior_mean": 1},
        {"start_s": 0.8, "end_s": 1.0, "word": "care", "posterior_mean": 1},
    ]
    ctc = {"parent": "x", "hash": "abc", "decoded": "TAKE CARE", "word_spans": spans}
    whisper = {
        "id": "x",
        "input_sha256": "abc",
        "reference": "Take care",
        "transcript": "Take care",
        "words": spans,
    }
    clean = annotate(take, audio, ctc, whisper)
    assert clean["trailing_samples"] == 3 and 25 in clean["eligible_interiors"]
    assert len(clean["spectrum"]["low"]) == 50
    whisper["words"] = [spans[0], {"word": "good", "start_s": 0.48, "end_s": 0.52}, spans[1]]
    take["word_clock_transcripts"]["whisper"] = whisper["transcript"] = "Take good care"
    take["word_edits"]["whisper"] = 1
    take["lexical_exact_both"] = False
    disputed = annotate(take, audio, ctc, whisper)
    assert disputed["frames"][25] == "speech" and not disputed["eligible_interiors"]
    with pytest.raises(ValueError, match="Changed"):
        annotate(take, audio, ctc, {**whisper, "input_sha256": "other"})


def test_pause_report_recomputes_the_speech_gates(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice/presentation"))
    from pause_spectrum_report import verify_checks

    detect = {
        "sites": 4,
        "found": 1,
        "correct": 2,
        "speech": {"hits": 1, "frames": 1000},
        "outside": {"hits": 5, "frames": 1000},
        "checks": {"coverage": True, "speech": True, "outside": True},
    }
    score = {
        "target_sites": 4,
        "selected_targets": 2,
        "selection_drop_db": 6,
        "improved_sites": 1,
        "speech_absolute_p99_db": 1,
        "worst_active_loss_db": 6,
        "passes": True,
        "checks": {
            **detect["checks"],
            "lower_low_band": True,
            "improved_sites": True,
            "speech_p99": True,
            "active_speech": True,
        },
    }
    assert all(verify_checks(detect, score).values())
    with pytest.raises(ValueError, match="Acoustic checks"):
        verify_checks(detect, {**score, "worst_active_loss_db": 6.01})
    with pytest.raises(ValueError, match="Changed denominator"):
        verify_checks(detect, {**score, "target_sites": 3})


def test_word_locality_preserves_insertions_and_treats_neighbor_changes_separately():
    from audit_pause_locality import locate

    left = [("here", 5000, 9000)]
    right = [("listen", 0, 4000), ("here", 5000, 9000)]
    changed = np.zeros(10000, dtype=bool)
    changed[4250] = True
    (event,) = locate(left, right, changed)
    assert event["before"] == [] and event["after"] == ["listen"]
    assert event["samples_changed"] == 0 and event["guarded_changed"] == 1
    with pytest.raises(ValueError, match="Unscorable"):
        locate(left, [("bad", 0, 10001)], changed)


def test_planned_contrasts_are_balanced_and_separate_from_recordings():
    import json

    from plan_eleven_contrasts import prompts, register, validate

    path = Path(__file__).resolve().parents[1] / "experiments/sophon-voice/eleven_texture_prompts.json"
    original = json.loads(path.read_bytes())
    rows = register(prompts(original), "0" * 64)["rows"]
    assert validate(rows) == {
        "requests": 160,
        "directions": 16,
        "plain": 32,
        "families": 16,
        "estimated_characters": 9242,
        "recordings_generated": 0,
    }
    with pytest.raises(ValueError, match="Incomplete"):
        validate(rows[:-1])
    original["prompts"][0]["text"] = rows[0]["text"]
    with pytest.raises(ValueError, match="overlaps"):
        prompts(original)


def test_first_access_freezes_each_window_even_with_duplicate_finalization():
    from fit_pause_window import first_access, profile

    ends = np.array([4, 9, 11, 11])
    mel = np.random.default_rng(270).normal(size=(80, 11))
    np.testing.assert_array_equal(first_access(11, ends), [3] * 4 + [8] * 5 + [10] * 2)
    full = profile(mel, ends, True)
    np.testing.assert_array_equal(full[:4], profile(mel[:, :4], ends[:1], True))
    np.testing.assert_array_equal(full[:9], profile(mel[:, :9], ends[:2], True))
    for bad in ([2, 1, 11], [2, 10], [0, 11], []):
        with pytest.raises(ValueError):
            first_access(11, bad)


def test_available_context_and_trailing_comparison_have_different_lookahead():
    from fit_pause_window import profile

    mel = np.zeros((80, 12))
    other = mel.copy()
    other[:, 5] = 5
    for available in (True, False):
        a = profile(mel, [6, 12], available)
        b = profile(other, [6, 12], available)
        assert np.array_equal(a[:5], b[:5]) is not available


def test_gap_support_needs_both_clocks_and_valid_probabilities():
    from fit_pause_support import combine

    gap = np.array([0.0, 0.25, 1.0])
    target = np.array([1.0, 1.0, 0.25])
    result = combine(gap, target)
    np.testing.assert_allclose(result["joint"], [0, 0.5, 0.5])
    np.testing.assert_array_equal(result["gap"], gap)
    for other in (target[1:], np.array([0.0, 1.1, 0.4]), np.array([np.nan, 0.8, 0.5])):
        with pytest.raises(ValueError):
            combine(gap, other)


def test_parallel_fits_have_identical_calibration_and_export(tmp_path):
    from fit_pause_window import calibrate, fit_export

    x = np.random.default_rng(8).normal(size=(128, 6)).astype(np.float32)
    masks = {"utterance": np.repeat(np.arange(8), 16), "speech": x[:, 2] > 0, "gap": x[:, 2] < 0}
    plan = {"trees": 8, "seed": 4}
    a, pin = fit_export(plan, x, masks, x[:, 0] > 0, tmp_path, "first", 0)
    b, other = fit_export(plan, x, masks, x[:, 0] > 0, tmp_path, "second", 5)
    assert pin == other and calibrate(a, masks) == calibrate(b, masks)
    np.testing.assert_array_equal(a, b)


def test_distance_and_protection_at_recording_edges():
    from audit_pause_events import distance
    from audit_pause_flags import covered
    from fit_pause_phase import importance

    speech = covered(8, [{"start_s": 0.02, "end_s": 0.04}, {"start_s": 0.14, "end_s": 0.16}])
    assert speech.tolist() == [False, True, False, False, False, False, False, True]
    dist = distance(speech)
    assert dist.tolist() == [1, 0, 1, 2, 3, 2, 1, 0]
    assert distance(np.zeros(4, bool)).tolist() == [4] * 4
    weight = importance({"gap": ~speech, "distance": dist})
    assert weight.tolist() == [0.25, 1.0, 0.25, 0.5, 0.75, 0.5, 0.25, 1.0]


def test_phone_activity_uses_emission_clock_and_fails_if_it_ends_early():
    from audit_pause_flags import phones

    spec = {"input_rate": 16000, "input_stride": 320, "input_receptive_field": 321, "blank_id": 0}
    posterior = np.tile([1.0, 0.0], (10, 1))
    posterior[5] = [0.1, 0.9]
    y = phones(posterior, spec, 10)
    assert y[0] == 0 and y[4] == pytest.approx(0.9) and y[8] == 0
    with pytest.raises(ValueError, match="Incomplete"):
        phones(posterior, spec, 16)


def test_frame_phase_requires_no_later_advance_or_mel():
    from types import SimpleNamespace

    from fit_pause_phase import features, matrix

    def transcript(last):
        return {
            "id": "x",
            "text_alignment": {"token_ids": [0, 1, 2], "pre_step_cursors": [0, 0, 1, 2]},
            "advance_dynamics": [
                [0, 0, 0, 0, 0, 0.2, 0, 0],
                [1, 0, 0.2, 0, 0, 1.0, 0, 0],
                [2, 1, 1.0, 0, 0, 2.0, 0, 0],
                [3, 2, 2.0, 0, 0, last, 0, 0],
            ],
        }

    vocab = SimpleNamespace(decode=lambda ids, **k: ["Listen", ",", "carefully"][ids[0]])
    data = np.random.default_rng(86).normal(size=(80, 32))
    original = features(data, data, [16, 24, 32], transcript(3.0), vocab)
    early = features(data[:, :24], data[:, :24], [16, 24], transcript(2.0), vocab)
    np.testing.assert_array_equal(original[:24], early)
    with pytest.raises(ValueError, match="closed"):
        matrix({}, "held")


def test_no_in_sample_selection_for_acoustic_fit():
    from pause_selection import PhaseDetector, by_script

    rows = [{"id": "x", "frames": 2}, {"id": "y", "frames": 1}]
    prob = np.array([0.3, 0.4, 0.5])
    masks = by_script(rows, prob, 0.4)
    assert not masks["x"].any() and masks["y"].all()
    model = PhaseDetector.__new__(PhaseDetector)
    model.training = masks
    assert model.select({}, rows[0], training=True) is masks["x"]
    with pytest.raises(ValueError, match="out-of-fold"):
        model.select({}, rows[0])
    for bad in (prob[:-1], np.array([0.3, np.nan, 0.5])):
        with pytest.raises(ValueError):
            by_script(rows, bad, 0.4)
    with pytest.raises(ValueError, match="schedule"):
        by_script([rows[0], rows[0]], np.zeros(4), 0.5)


def test_loudest_frame_can_move_without_the_peak_getting_quieter():
    from score_pause_spectrum import event_levels

    data = {
        "target": np.ones(5, bool),
        "utterance": np.array([0, 0, 1, 1, 2]),
        "sites": np.zeros(5),
        "original_low": np.array([-35, -41, -34, -37, -33]),
        "corrected_low": np.array([-55, -35, -42, -41, -29]),
    }
    result = event_levels(data)
    assert result["quieter_peaks"] == 1 and result["louder_peaks"] == 1
    assert np.isfinite(result["power_drop_db"])
    assert event_levels({**data, "target": np.zeros(5, bool)})["power_drop_db"] is None


def test_phase_report_checks_both_new_coverage_limits(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice/presentation"))
    from pause_spectrum_report import verify_checks

    detect = {
        "sites": 6,
        "found": 3,
        "targets": 20,
        "correct": 5,
        "speech": {"hits": 1, "frames": 1000},
        "outside": {"hits": 5, "frames": 1000},
        "checks": {"coverage": True, "speech": True, "outside": True, "frame_coverage": True},
    }
    scores = {
        "target_sites": 6,
        "target_frames": 20,
        "selected_targets": 5,
        "selection_drop_db": 7,
        "improved_sites": 3,
        "speech_absolute_p99_db": 0.8,
        "worst_active_loss_db": 5,
        "passes": True,
        "checks": {
            **detect["checks"],
            "lower_low_band": True,
            "improved_sites": True,
            "speech_p99": True,
            "active_speech": True,
        },
    }
    assert all(verify_checks(detect, scores, broad=True).values())
    with pytest.raises(ValueError):
        verify_checks({**detect, "targets": 21}, {**scores, "target_frames": 21}, broad=True)
    with pytest.raises(ValueError):
        verify_checks(detect, {**scores, "improved_sites": 2}, broad=True)


def test_consecutive_spectrum_exactly_matches_continuous_clock_at_both_edges():
    from fit_pause_spectrum import joined_levels

    wave = np.random.default_rng(78).normal(size=48 * 480) * 0.06
    # Place energy just outside both ends of the middle decoder output.
    wave[16 * 480 - 120 : 16 * 480] = 0.31
    wave[32 * 480 : 32 * 480 + 120] = 0.27
    reference = energy(wave)
    low, speech, _ = joined_levels(torch.tensor(wave, dtype=torch.float32)[None])
    np.testing.assert_allclose(low[0], reference["low"][12:36], atol=0.0001)
    np.testing.assert_allclose(speech[0], reference["speech_band"][12:36], atol=0.0001)
    with pytest.raises(ValueError):
        joined_levels(torch.zeros(1, 16 * 480))


def test_neighbor_speech_can_drive_gradient_without_an_active_center():
    generator = torch.Generator().manual_seed(7)
    teacher = torch.randn(1, 48 * 480, generator=generator) * 0.04
    audio = teacher.clone()
    audio[:, 33 * 480 : 34 * 480] *= 0.1
    audio.requires_grad_()
    guard = torch.zeros(1, 24, dtype=torch.bool)
    positive = torch.zeros(1, 16, dtype=torch.bool)
    assert loss_for(audio, teacher, positive, guard, -60, joined=True).item() == 0
    guard[0, 21] = True
    loss = loss_for(audio, teacher, positive, guard, -60, joined=True)
    assert loss.item() > 0
    loss.backward()
    assert torch.isfinite(audio.grad).all() and audio.grad[:, 33 * 480 : 34 * 480].abs().sum() > 0


def test_three_neighboring_outputs_preserve_selection_and_speech_positions():
    from fit_pause_spectrum import neighbors

    active = np.zeros(96, bool)
    active[58] = True
    parts = {}
    for i in (40, 56, 72):
        parts[i] = (
            torch.zeros(80, 56),
            torch.ones(1, 100),
            torch.from_numpy(active[i - 32 : i + 24]),
            torch.from_numpy(active[i : i + 16]),
            torch.arange(i, i + 16),
            torch.full((16 * 480,), i),
        )
    (item,) = neighbors(parts, active)
    assert item[0].shape == (3, 80, 56) and item[2][1, 34] and item[3][2]
    assert item[4].tolist() == list(range(52, 76))
    assert item[5][:: 16 * 480].tolist() == [40, 56, 72]
    with pytest.raises(ValueError, match="neighbor"):
        neighbors({56: parts[56], 72: parts[72]}, active)
    active[0] = True
    with pytest.raises(ValueError, match="Partial"):
        neighbors(parts, active)


def test_speech_audit_counts_loss_at_true_edge():
    from audit_pause_transitions import speech_losses

    raw = np.random.default_rng(10).normal(size=480 * 48) * 0.05
    new = raw.copy()
    new[31 * 480 : 32 * 480] *= 0.1
    mask = np.arange(48) == 31
    (entry,) = speech_losses(raw, new, mask, np.array([[0, 48, 16, 32, 0]]))
    assert entry["edge_distance"] == 0 and entry["frame"] == 31
    assert entry["loss_db"] > 2 and entry["reflected_loss_db"] > entry["loss_db"]
    assert not speech_losses(raw, new, ~np.ones_like(mask), np.array([[0, 48, 16, 32, 0]]))


def test_shared_onset_clock_counts_only_changed_samples_inside_window():
    from audit_pause_transitions import compare_anchors

    raw = np.random.default_rng(3).normal(size=12000) * 0.03
    after = raw.copy()
    after[:700] = 0
    after[4220] = 0
    anchors = {1: {"ctc": {"start_s": 0.2, "end_s": 0.3}}}
    (row,) = compare_anchors({"stock": raw, "joined": after}, anchors)
    assert row["changed"]["joined"] == 1


def test_guard_bands_recompose_full_speech_and_include_nyquist():
    from audit_pause_bands import bands, describe

    t = np.arange(24 * 480) / 24000
    tone = 0.1 * np.sin(2 * np.pi * 175 * t)
    other = 0.02 * np.sin(2 * np.pi * 1100 * t) + 0.015 * np.cos(np.pi * np.arange(len(t)))
    before = bands(tone + other)
    after = bands(0.5 * tone + other)
    event = describe(before, after, 12)
    assert sum(event["fraction_of_lost_power"].values()) == pytest.approx(1)
    assert event["fraction_of_lost_power"]["150-225"] > 0.999
    assert event["loss_db"]["150-225"] == pytest.approx(6.0206, abs=1e-3)
    assert event["loss_db"]["4025-12000"] == pytest.approx(0, abs=1e-6)
    assert describe(after, before, 12)["fraction_of_lost_power"] is None


def test_relative_error_distinguishes_phase_reversal_at_identical_levels():
    from fit_pause_spectrum import relative_error

    x = torch.arange(25 * 480, dtype=torch.float32)
    teacher = (0.1 * torch.sin(2 * torch.pi * x * 200 / 24000))[None]
    prediction = (-teacher).requires_grad_()
    speech = torch.ones((1, 24), dtype=torch.bool)
    original = metrics(teacher)[1]
    assert torch.equal(original, metrics(prediction)[1])
    loss = relative_error(prediction, teacher, speech, original)
    assert loss.item() == pytest.approx(4, abs=1e-5)
    assert relative_error(teacher, teacher, speech, original) < 1e-8
    assert relative_error(prediction, teacher, ~speech, original) == 0
    loss.backward()
    assert prediction.grad.abs().sum() > 0 and torch.isfinite(prediction.grad).all()


def test_relative_loss_requires_continuous_teacher_and_is_finite_on_silence():
    from fit_pause_spectrum import relative_error

    silence = torch.zeros(2, 25 * 480)
    mask = torch.ones(2, 24, dtype=torch.bool)
    floor = metrics(silence)[1]
    assert 0 <= relative_error(silence, silence, mask, floor) < 1e-6
    with pytest.raises(ValueError, match="adjacent"):
        loss_for(silence, silence, mask, mask, -60, relative_speech=True)


def test_burst_profile_preserves_boundaries_and_matches_steady_band_power():
    from package_eleven_bursts import high_power, locate

    t = np.arange(4800) / 24000
    features = high_power(0.1 * np.sin(2 * np.pi * 6000 * t))
    row, reason = locate(features, {"ctc": {"start_s": 0.1, "end_s": 0.15}})
    assert reason is None and len(row["profile_dbfs"]) == 31
    assert row["peak_dbfs"] == pytest.approx(10 * np.log10(0.005), abs=0.001)
    assert row["fraction_5ms"] == pytest.approx(5 / 31, abs=1e-6)
    assert abs(row["isolation_db"]) < 0.001
    assert locate(features, None) == (None, "timing")
    with pytest.raises(ValueError, match="word interval"):
        locate(features, {"ctc": {"start_s": 0.2, "end_s": 0.2}})


def test_burst_profile_does_not_fill_edges_or_silence():
    from package_eleven_bursts import high_power, locate

    wave = np.zeros(4800)
    span = {"ctc": {"start_s": 0.1, "end_s": 0.15}}
    assert locate(high_power(wave), span) == (None, "quiet")
    wave[2400] = 0.15
    event, _ = locate(high_power(wave), span)
    assert event["peak_sample"] == 2400 and event["fraction_5ms"] == pytest.approx(1)
    wave[48] = 0.25
    assert locate(high_power(wave), {"ctc": {"start_s": 0, "end_s": 0.05}}) == (None, "edge")


def test_burst_family_repeats_cannot_dominate_the_paired_statistic():
    from compare_eleven_bursts import summarize

    def row(family, db):
        metrics = ("fraction_5ms", "isolation_db", "peak_dbfs")
        return {
            "family": family,
            "index": 1,
            "provider": dict.fromkeys(metrics, 0),
            "native": dict.fromkeys(metrics, db),
        }

    result = summarize([row("a", 1)] * 7 + [row("b", -0.5)])
    assert result["isolation_db"]["provider_native_paired_delta"][2] == pytest.approx(0.25)
    assert result["observations"] == 8 and result["positions"] == 2


def test_local_speech_reference_cancels_uniform_gain():
    from audit_burst_levels import level
    from package_eleven_bursts import high_power, locate

    t = np.arange(7200) / 24000
    audio = 0.1 * np.sin(2 * np.pi * 500 * t) + 0.01 * np.sin(2 * np.pi * 6000 * t)
    span = {"ctc": {"start_s": 0.15, "end_s": 0.23}}

    def measure(x):
        event, _ = locate(high_power(x), span)
        return level(x, event, span)

    first, second = measure(audio), measure(0.25 * audio)
    assert first["peak_relative_db"] == pytest.approx(-20, abs=0.001)
    assert first["peak_relative_db"] == pytest.approx(second["peak_relative_db"])
    assert first["profile_relative_db"] == pytest.approx(second["profile_relative_db"])
    assert first["reference_dbfs"] - second["reference_dbfs"] == pytest.approx(12.0412, abs=0.001)


def test_human_burst_screen_requires_both_positive_in_same_family():
    from audit_burst_levels import KEYS
    from audit_human_burst_levels import paired_summary

    def row(name, peak, profile):
        values = dict.fromkeys(KEYS, 0.0)
        return {
            "family": name,
            "index": 1,
            "human": values,
            "native": dict(values, peak_relative_db=peak, profile_relative_db=profile),
        }

    a, b, c = row("one", 1, 1), row("two", -1, 1), row("three", 1, -1)
    result = paired_summary([a, a, a, b, c])
    assert result["both_higher"] == 1 and not result["both_majority"]
    assert paired_summary([a, b, row("four", 2, 2)])["both_majority"]


def test_within_recording_contrast_rejects_unpaired_positions():
    from audit_burst_contrasts import compare

    def row(pair, i, initial, value):
        return {
            "pair": pair,
            "family": pair,
            "index": i,
            "initial": initial,
            "native": {"signal": value},
            "human": {"signal": 0},
        }

    source = [
        row("a", 1, "vowel", 10),
        row("a", 2, "stop", 7),
        row("a", 3, "unknown", -88),
        row("b", 1, "stop", 100),
        row("c", 1, "vowel", -100),
    ]
    result = compare(source, "human", ("signal",))
    assert result["medians"]["signal"] == 3 and result["families"] == 1
    assert result["counts"]["unknown"] == 1 and len(result["missing"]) == 2
    with pytest.raises(ValueError, match="Repeated"):
        compare([*source, source[0]], "human", ("signal",))


def test_burst_clock_stops_at_the_word_end_and_excludes_incomplete_audio():
    from audit_burst_clock import intervals

    t = np.arange(4800) / 24000
    audio = 0.1 * np.sin(2 * np.pi * 500 * t) + 0.01 * np.sin(2 * np.pi * 6000 * t)
    span = {"ctc": {"start_s": 0.04, "end_s": 0.091}}
    values = intervals(audio, span, -30)
    assert values[-60] is None and values[40] is None
    assert values[20]["high_over_frame"] == pytest.approx(-20, abs=0.001)
    assert values[20]["high_over_context"] == pytest.approx(-13.0103, abs=0.001)
