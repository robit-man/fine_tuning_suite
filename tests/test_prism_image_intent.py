from pathlib import Path
import sys
import json
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mcp")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/phosphor-prism"))
sys.path.insert(0, str(ROOT / "experiments/sophon-omni-native"))

from fit_prism_image_intent import LowRankUpdate, check_splits, compact_teacher, decision_loss  # noqa: E402
from probe_prism_original_image import compare_replays, sha  # noqa: E402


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


def test_paired_image_replays_require_the_same_committed_pcm(tmp_path):
    still = tmp_path / "image.png"
    still.write_bytes(b"test image fixture")
    manifest = tmp_path / "manifest.json"
    case = {"id": "scene", "pair": "color", "split": "holdout", "image": still.name, "image_sha256": sha(still)}
    manifest.write_text(json.dumps({"cases": [case]}))
    summary = {"manifest_sha256": sha(manifest), "cases": 1, "passed": 1,
               "results": [{"id": "scene", "passed": True, "reply": "Blue.", "checks": {"committed_speech": True}}]}
    receipt = {"case": case, "outcome": summary["results"][0], "capture": {"fixture_pcm_sha256": "abc", "events": []}}
    frozen, adapted = tmp_path / "frozen", tmp_path / "adapted"
    for lane in (frozen, adapted):
        lane.mkdir()
        (lane / "summary.json").write_text(json.dumps(summary))
        (lane / "scene.json").write_text(json.dumps(receipt))
    args = SimpleNamespace(manifest=manifest, manifest_sha256=sha(manifest), split="holdout", frozen=frozen,
                           adapted=adapted, out=tmp_path / "comparison.json")
    compare_replays(args)
    assert json.loads(args.out.read_text())["gains"] == []
    receipt["capture"]["fixture_pcm_sha256"] = "xyz"
    (adapted / "scene.json").write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="different committed PCM"):
        compare_replays(args)
