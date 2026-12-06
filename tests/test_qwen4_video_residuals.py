from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from training_suite.models.qwen4_audio_backplane import Qwen4AudioInput
from training_suite.models.qwen4_video_backplane import (
    Qwen4LayerwiseVideoInput, combine_video_encoders, video_layer_residuals,
)
from training_suite.models.qwen4_video_residuals import (
    NATIVE_BASE_SCHEMA, SCHEMA, VideoResidualProjector, load_layerwise_projector,
)


def test_decoder_state_alignment_targets_one_shared_stream_residual(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "experiments"
    monkeypatch.syspath_prepend(str(root / "sophon-omni-native"))
    monkeypatch.syspath_prepend(str(root / "phosphor-prism"))
    from fit_prism_video_supervised import broadcast_residual_target

    native = torch.tensor([[0., 4., 4., 0., 2., 2.], [3., 1., 6., 3., 0., 5.]])
    inherited = torch.zeros_like(native)
    residual = broadcast_residual_target(native, inherited, streams=3)
    assert torch.equal(residual, torch.tensor([[2., 2.], [3., 3.]]))
    error = native - (inherited + residual.repeat(1, 3))
    assert torch.equal(error.reshape(2, 3, 2).mean(1), torch.zeros_like(residual))
    with pytest.raises(ValueError, match="visual rows or streams"):
        broadcast_residual_target(native, inherited[:1], streams=3)


def test_answer_distillation_uses_native_target_positions_and_frozen_probabilities(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "experiments"
    monkeypatch.syspath_prepend(str(root / "sophon-omni-native"))
    monkeypatch.syspath_prepend(str(root / "phosphor-prism"))
    from fit_prism_video_supervised import answer_distribution_loss

    labels = torch.tensor([0, 1])
    scores = torch.tensor([[4., -1., 0.], [-1., 2., 0.]])
    teacher = (labels, scores.log_softmax(-1))
    student = torch.zeros_like(scores, requires_grad=True)
    loss = answer_distribution_loss(student, labels, teacher)
    assert loss > 0
    loss.backward()
    assert student.grad[0, 0] < 0 and student.grad[1, 1] < 0
    assert abs(float(answer_distribution_loss(scores, labels, teacher))) < 1e-6
    with pytest.raises(ValueError, match="native answer positions"):
        answer_distribution_loss(scores, labels.flip(0), teacher)


def test_answer_teachers_keep_native_sign_logits_when_using_omni_color(monkeypatch):
    root = Path(__file__).resolve().parents[1] / "experiments"
    monkeypatch.syspath_prepend(str(root / "sophon-omni-native"))
    monkeypatch.syspath_prepend(str(root / "phosphor-prism"))
    import fit_prism_video_supervised as fit

    omni = object()
    student_residual = object()
    ids = torch.tensor([[0, 1]])
    labels = torch.tensor([1])
    samples = [SimpleNamespace(kind=kind, frames_sha256=kind) for kind in ("sign", "color")]

    def pack(_backplane, projector, _sample, *, supervised, layerwise=None):
        assert supervised
        return SimpleNamespace(input_ids=ids, position_ids=ids, labels=labels, projector=projector), None

    native_logits = torch.tensor([[2.0, 1.0]])
    omni_logits = torch.tensor([[0.0, 2.0]])
    monkeypatch.setattr(fit, "project_example", pack)
    monkeypatch.setattr(fit, "answer_logits", lambda _, packed: (
        omni_logits if packed.projector is omni else native_logits, labels,
    ))
    model = SimpleNamespace(model=torch.nn.Identity())
    targets, stats = fit.answer_teachers(model, None, student_residual, samples, color_projector=omni)
    assert torch.equal(targets["sign"][1], native_logits.log_softmax(-1))
    assert torch.equal(targets["color"][1], omni_logits.log_softmax(-1))
    assert stats["color"]["argmax_agrees"] == 1 and stats["sign"]["argmax_agrees"] == 0


def test_layerwise_rows_are_scoped_to_visual_positions_and_prefill():
    model = SimpleNamespace(model=SimpleNamespace(layers=[torch.nn.Identity() for _ in range(3)]),
                            config=SimpleNamespace(hc_count=4))
    projector = VideoResidualProjector(3, 2, 2, device="cpu")
    features = torch.arange(24, dtype=torch.float32).reshape(2, 12)
    hidden = torch.ones(1, 5, 8)
    ids = torch.zeros(1, 5, dtype=torch.int64)
    positions = torch.tensor([1, 4])

    def decode():
        states = hidden
        for layer in model.model.layers:
            states = layer(states)
        return states

    with video_layer_residuals(model, Qwen4AudioInput(ids)):
        assert torch.equal(decode(), hidden)
    packed = Qwen4LayerwiseVideoInput(ids, visual_positions=positions, layer_residuals=projector(features))
    with video_layer_residuals(model, packed):
        zero = decode()
        assert torch.equal(zero, hidden)
        zero.square().mean().backward()
    assert all(tap[1].weight.grad.abs().max() > 0 for tap in projector.taps)

    with torch.no_grad():
        projector.taps[0][1].weight.fill_(0.1)
        residuals = projector(features)
    packed = Qwen4LayerwiseVideoInput(ids, visual_positions=positions, layer_residuals=residuals)
    with pytest.raises(RuntimeError, match="native decoder stream shape"):
        with video_layer_residuals(model, packed):
            changed = decode()
            assert torch.equal(changed[:, [0, 2, 3]], hidden[:, [0, 2, 3]])
            assert torch.allclose(changed[:, positions], hidden[:, positions] + residuals[0].repeat(1, 4))
            model.model.layers[0](hidden[:, :1])
    assert torch.equal(decode(), hidden)
    assert not any(layer._forward_hooks for layer in model.model.layers)


@pytest.mark.parametrize("native_base", [False, True])
def test_layerwise_artifact_checks_the_base_projection_and_donor(tmp_path, native_base):
    config = tmp_path / "config.json"
    index = tmp_path / "model.safetensors.index.json"
    config.write_text('{"hidden_size": 2}')
    index.write_text('{"weight_map": {}}')
    donor = {"index_sha256": "a" * 64}
    projector = VideoResidualProjector(3, 2, 2, device="cpu")
    artifact = tmp_path / "layerwise.safetensors"
    settings = {"frame_size": 384, "layerwise_projector": artifact,
                "shards": {"model.safetensors": "c" * 64}}
    if native_base:
        settings["source"] = "qwen4_with_omni_residuals"
        pins = {"processor_sha256": "b" * 64, "preprocessor_sha256": "d" * 64}
    else:
        pins = {"projector_sha256": "b" * 64}
    settings.update(pins)
    save_file(projector.state_dict(), artifact, metadata={
        "schema": NATIVE_BASE_SCHEMA if native_base else SCHEMA, "rank": "2", "frame_size": "384", **pins,
        "base_config_sha256": sha256(config.read_bytes()).hexdigest(),
        "base_index_sha256": sha256(index.read_bytes()).hexdigest(),
        "donor_index_sha256": donor["index_sha256"], "vision_shards": json.dumps(settings["shards"], sort_keys=True),
    })
    settings["layerwise_projector_sha256"] = sha256(artifact.read_bytes()).hexdigest()
    loaded = load_layerwise_projector(settings, tmp_path, donor, tap_width=3, output_width=2, device="cpu")
    assert not any(weight.requires_grad for weight in loaded.parameters())
    assert all(torch.equal(actual, expected) for actual, expected in zip(loaded.parameters(), projector.parameters(), strict=True))
    with pytest.raises(ValueError, match="pinned input projection"):
        load_layerwise_projector({**settings, "frame_size": 128}, tmp_path, donor,
                                 tap_width=3, output_width=2, device="cpu")
    other_source = "qwen3_omni_projected" if native_base else "qwen4_with_omni_residuals"
    incompatible = {**settings, "source": other_source, "processor_sha256": "b" * 64,
                    "preprocessor_sha256": "d" * 64, "projector_sha256": "b" * 64}
    with pytest.raises(ValueError, match="pinned input projection"):
        load_layerwise_projector(incompatible, tmp_path, donor, tap_width=3, output_width=2, device="cpu")


def test_combined_video_preserves_native_rows_and_requires_aligned_donor_grid():
    frames = object()
    native_rows = torch.ones(2, 3)
    grid = torch.tensor([[2, 2, 2]])
    taps = torch.arange(32, dtype=torch.float32).reshape(2, 16)
    residual = VideoResidualProjector(4, 3, 2, device="cpu")
    with torch.no_grad():
        for projection in residual.taps:
            projection[1].weight.fill_(0.25)

    def original(incoming):
        assert incoming is frames
        return native_rows, grid

    encode = combine_video_encoders(original, lambda incoming: (taps, grid.clone()), residual)
    rows, actual_grid = encode(frames)
    assert rows.embeddings is native_rows and actual_grid is grid
    assert all(torch.equal(actual, expected) for actual, expected in zip(rows.residuals, residual(taps), strict=True))
    mismatched = combine_video_encoders(original, lambda incoming: (taps, torch.tensor([[1, 2, 4]])), residual)
    with pytest.raises(ValueError, match="disagree on clip geometry"):
        mismatched(frames)


def test_order_probe_changes_only_frame_order_or_selector(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1] / "experiments/phosphor-prism"
    monkeypatch.syspath_prepend(str(root))
    from probe_prism_video_order import prepare

    stage = tmp_path / "fixtures"
    prepare(stage)
    manifest = json.loads((stage / "manifest.json").read_text())
    assert len(manifest["cases"]) == 16
    for clip in range(4):
        rows = {(row["order"], row["selector"]): row for row in manifest["cases"] if row["clip"] == clip}
        for order, opposite in (("forward", "reverse"), ("reverse", "forward")):
            first, last = (rows[order, selector] for selector in ("first", "last"))
            assert first["frames"] == last["frames"]
            assert first["frames"] == rows[opposite, "first"]["frames"][::-1]
            assert first["prompt"] == rows[opposite, "first"]["prompt"]
            assert first["answer"] == rows[opposite, "last"]["answer"] != last["answer"]
