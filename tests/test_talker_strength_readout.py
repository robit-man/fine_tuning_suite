from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest


def test_frame_readout_checks_paired_improvement_on_the_held_script_folds(monkeypatch):
    scripts_path = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts_path))
    from fit_talker_strength_readout import cross_validate, held_error, model

    # Match the same controls across scripts while the emitted frame evidence changes.
    folds = np.repeat(np.arange(4), 8)
    scripts = np.repeat(np.array(["a", "b", "c", "d"]), 8)
    control = np.ones((32, 1))
    different_delivery = np.tile(np.linspace(-1, 1, 8), 4)
    frame_features = np.c_[control, different_delivery]
    target = np.c_[.2 * different_delivery, 3 * different_delivery]

    baseline, _ = cross_validate(control, target, folds)
    predictions, choices = cross_validate(frame_features, target, folds)
    metrics = held_error(target, baseline, predictions, scripts)

    assert [item["held_observations"] for item in choices] == [8] * 4
    assert all(row["paired_difference_ci95"][1] < 0 for row in metrics.values())
    scaler, fitted = model(frame_features, target, 1.)
    np.testing.assert_array_equal(fitted.predict(scaler.transform([[0., 0.]])), [[0., 0.]])


def test_mel_readout_requires_exact_waveform_identity(monkeypatch, tmp_path):
    scripts_path = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts_path))
    from audit_opening_breath import digest, write_json
    from fit_talker_strength_readout import decoder_mels

    waveform = tmp_path / "stock.wav"
    rows = [{"id": "case", "arms": {"stock": {
        "waveform": waveform, "waveform_sha256": "wave", "replay_samples": 960,
    }}}]
    mel = {"id": "case", "arm": "stock", "waveform_sha256": "wave", "pcm_samples": 960, "mel": "001.npy"}
    receipt = {"preflight": False, "calibration_sha256": "cal", "direction_sha256": "dir", "voice_sha256": "voice",
               "native_settings": {}, "capture_receipts": {}, "waveforms": 1, "rows": [mel]}

    def options(name):
        path = tmp_path / name
        write_json(path, receipt)
        return Namespace(native_mels=path, native_mels_sha256=digest(path),
                         calibration_sha256="cal", direction_sha256="dir", voice_sha256="voice")

    assert decoder_mels(options("exact.json"), rows, {}, {}) == {waveform: (tmp_path / mel["mel"], mel)}
    mel["pcm_samples"] = 959
    with pytest.raises(ValueError, match="Invalid decoder mel replay identity"):
        decoder_mels(options("changed.json"), rows, {}, {})


def test_active_energy_ranges_ignore_overall_gain_and_keep_a_gradient(monkeypatch):
    torch = pytest.importorskip("torch")
    scripts_path = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts_path))
    from compare_phrase_energy_readouts import active_energy_summary

    frame_levels = torch.linspace(-5., 1., 32, dtype=torch.float64)
    mel = frame_levels.repeat(80, 1).requires_grad_()
    spans = active_energy_summary(mel)

    assert spans.shape == (10,)
    torch.testing.assert_close(spans, active_energy_summary(mel + 2.))
    gradient, = torch.autograd.grad(spans.square().sum(), mel)
    assert torch.isfinite(gradient).all()
    assert gradient.norm() > 0
    torch.testing.assert_close(gradient.sum(), gradient.new_zeros(()))


def test_vocoder_energy_gradient_uses_the_same_relative_waveform_measure(monkeypatch):
    import json

    torch = pytest.importorskip("torch")
    librosa = pytest.importorskip("librosa")
    scripts_path = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts_path))
    from compare_native_vocoder_energy import check_gradient, resample_energy

    time = torch.arange(12002, dtype=torch.float64) / 24000
    signal = (0.3 + time) * torch.sin(2 * torch.pi * 215 * time)
    expected = librosa.resample(signal.numpy(), orig_sr=24000, target_sr=16000)
    np.testing.assert_allclose(resample_energy(signal).numpy(), expected, atol=1e-6)
    result = check_gradient(lambda values: values, signal)

    assert result["passed"] is True
    assert json.loads(json.dumps(result)) == result


def test_gradient_diagnostic_preserves_unvoiced_examples(monkeypatch):
    torch = pytest.importorskip("torch")
    scripts_path = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts_path))
    from native_phrase_delivery import gradient_relationships

    condition = torch.tensor([1., 2.], requires_grad=True)
    measured = gradient_relationships({"phrase_voiced_loss": condition[0], "phrase_energy_loss": -condition[0],
                                       "replay_code_loss": condition[1]}, condition)
    assert not measured["word_pitch_observed"]
    assert measured["cosines"]["phrase_voiced_loss/phrase_energy_loss"] == -1.
    assert measured["cosines"]["phrase_voiced_loss/replay_code_loss"] == 0.
    assert all("pitch" not in field for field in measured["gradient_norms"])


def test_common_descent_uses_only_a_direction_shared_by_measured_objectives(monkeypatch):
    torch = pytest.importorskip("torch")
    scripts_path = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts_path))
    from phrase_common_descent import common_direction

    gradients = torch.tensor([[1., 0.], [-4., 4.], [0., 0.]])
    assert float(gradients[0] @ gradients.sum(0)) < 0
    direction, result = common_direction(gradients)
    assert result["decision"] == "apply"
    assert result["nonstationary"] == 2
    assert torch.all(gradients[:2] @ direction > 0)
    assert direction.norm() <= 1.

    no_step, result = common_direction(torch.tensor([[1., 0.], [-1., 0.]]))
    assert no_step is None
    assert result["decision"] == "no_shared_descent"
def test_grouped_phrase_direction_scores_disjoint_cases_and_observed_pitch(monkeypatch):
    torch = pytest.importorskip("torch")
    scripts_path = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts_path))
    from phrase_group_gradients import compare_directions

    fit = [
        {"energy": torch.tensor([2., 0.]), "voicing": torch.tensor([0., 1.]), "pitch_loss": torch.tensor([1., 1.])},
        {"energy": torch.tensor([0., 2.]), "voicing": torch.tensor([1., 0.])},
    ]
    probe = [{"energy": torch.tensor([1., 1.]), "voicing": torch.tensor([-1., -1.])}]
    result = compare_directions(fit, probe)
    assert result["grouped_decision"]["decision"] == "apply"
    assert result["pitch_cases"] == {"fit": 1, "probe": 0}
    assert result["grouped_fit_cosines"]["energy"] > .99
    assert result["grouped_probe_cosines"]["voicing"] < -.99


def test_native_component_projection_preserves_signed_contributions(monkeypatch):
    torch = pytest.importorskip("torch")
    scripts_path = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts_path))
    from phrase_group_gradients import NATIVE_PARTS, component_projection

    vectors = {name: torch.zeros(2) for name in NATIVE_PARTS}
    vectors["code_loss"] = torch.tensor([-3., 0.])
    vectors["replay_cursor_loss"] = torch.tensor([2., 2.])
    vectors["native_loss"] = sum(vectors.values())
    measured = component_projection(torch.tensor([2., 0.]), vectors)
    assert measured["total_native_slope"] == -1.
    assert measured["component_slopes"]["code_loss"] == -3.
    assert measured["component_slopes"]["replay_cursor_loss"] == 2.


def test_phrase_batches_cover_each_style_and_preserve_both_code_objectives(monkeypatch):
    torch = pytest.importorskip("torch")
    scripts_path = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts_path))
    from phrase_batch_descent import batches, median_capped_average, split_vectors

    ids = [str(index) for index in range(14)]
    links = {key: {"style": "happy" if int(key) < 9 else "sad"} for key in ids}
    rows = {key: {"pair": {"native_frames": int(key) + 1, "target_frames": 4}} for key in ids}
    ordered = batches(ids, links, rows, 4, 17)
    assert sorted(key for batch in ordered for key in batch) == sorted(ids)
    assert all(len(batch) <= 4 and len({links[key]["style"] for key in batch}) == 1 for batch in ordered)

    condition = torch.tensor([1., 1.], requires_grad=True)
    teacher = 2. * condition[0]
    terms = {"native_loss": .15 * teacher + condition[1], "code_loss": teacher, "replay_code_loss": condition.sum()}
    measured = split_vectors(terms, condition, ())
    torch.testing.assert_close(measured["teacher_code_loss"], torch.tensor([.3, 0.]))
    torch.testing.assert_close(measured["native_loss"], torch.tensor([0., 1.]))
    torch.testing.assert_close(measured["replay_code_loss"], torch.tensor([1., 1.]))

    pooled = median_capped_average([
        {"pitch": torch.tensor([.25, 0.])},
        {"pitch": torch.tensor([1., 0.]), "energy": torch.tensor([0., 3.])},
        {"pitch": torch.tensor([12., 0.]), "energy": torch.tensor([0., 9.])},
    ])
    torch.testing.assert_close(pooled["pitch"], torch.tensor([.75, 0.]))
    torch.testing.assert_close(pooled["energy"], torch.tensor([0., 3.]))

    import phrase_batch_descent

    guarded = [
        {"pitch_loss": torch.tensor([1., 0.]), "native_loss": torch.ones(2)},
        {"pitch_loss": torch.tensor([0., 2.]), "native_loss": torch.ones(2)},
        {"pitch_loss": torch.tensor([1., 0.]), "native_loss": torch.ones(2)},
        {"pitch_loss": torch.tensor([0., 2.]), "native_loss": torch.ones(2)},
    ]
    monkeypatch.setattr(phrase_batch_descent, "common_direction", lambda vectors: (vectors, {}))
    directions, _ = phrase_batch_descent.direction(guarded, "cap-at-median-norm", pitch_guard=True)
    assert len(directions) == 4
    torch.testing.assert_close(directions[-2:], torch.tensor([[1., 0.], [0., 2.]]))
