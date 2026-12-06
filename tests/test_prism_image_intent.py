from pathlib import Path
import sys

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mcp")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/phosphor-prism"))
sys.path.insert(0, str(ROOT / "experiments/sophon-omni-native"))

from fit_prism_image_intent import LowRankUpdate, check_splits, compact_teacher, decision_loss  # noqa: E402


def test_image_intent_split_checks_allow_paired_questions_on_one_still():
    first = {"id": "read", "split": "train", "pair": "scene", "image_sha256": "a", "audio_sha256": "b"}
    second = {**first, "id": "hours", "audio_sha256": "c"}
    check_splits([first, second])
    with pytest.raises(ValueError, match="crosses training partitions"):
        check_splits([first, {**second, "split": "holdout"}])
    with pytest.raises(ValueError, match="intent pair"):
        check_splits([first, {**second, "image_sha256": "z"}])


def test_compact_native_decision_teacher_scores_only_supported_prefix_targets():
    logits = torch.full((6, 48), -2.0)
    logits[:, 3] = 2.0
    labels = torch.tensor([3, 2, 3, 2, 3, 3])
    target = compact_teacher(logits, labels)
    assert target[0].tolist() == [0, 2]
    assert abs(decision_loss(logits, labels, target).item()) < 1e-5
    changed = logits.clone().requires_grad_()
    with torch.no_grad():
        changed[0, 3] = -1
    loss = decision_loss(changed, labels, target)
    loss.backward()
    assert loss.item() > 0
    assert changed.grad[0].abs().max() > 0
    assert changed.grad[1].abs().max() == 0
    with pytest.raises(ValueError, match="targets disagree"):
        decision_loss(logits, labels.roll(1), target)


def test_connector_delta_starts_bit_exact_and_has_a_trainable_output_factor():
    weight = torch.randn(12, 6)
    residual = LowRankUpdate(weight, 3)
    assert torch.equal(residual(weight), weight)
    residual(weight).square().sum().backward()
    assert residual.up.grad.abs().max() > 0
