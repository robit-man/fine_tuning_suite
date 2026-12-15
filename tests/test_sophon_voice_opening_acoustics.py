import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
from compare_eleven_word_boundaries import aggregate
from fit_interior_attacks import evaluate, mass
from fit_opening_acoustics import GUARD, WINDOW, OpeningAcoustics, acoustic_loss
from package_eleven_word_boundaries import annotate, balance, envelope
from replay_opening_acoustics import corrected


def test_opening_is_bounded_and_does_not_depend_on_future_blocks():
    model = OpeningAcoustics()
    x = torch.randn(2, 80, 16)
    assert torch.equal(model(x), x)
    with torch.no_grad():
        model.project[-1].weight.fill_(0.2)
    assert torch.equal(model(x, 0), x)
    assert torch.equal(model(x[:, :, :7]), x[:, :, :7])
    y = model(x)
    assert not torch.equal(y, x)
    assert torch.equal(y[:, :, 2:], x[:, :, 2:])
    assert torch.allclose(y[:, :, :2], model(x[:, :, :8])[:, :, :2])
    assert (x - y).abs().max() <= 7.001
    for strength in (-1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            model(x, strength)
    with pytest.raises(ValueError):
        model(torch.empty(1, 81, 16))


@pytest.mark.parametrize("joint", (False, True))
def test_opening_gradients_and_unmodified_teacher(joint):
    teacher = 0.05 * torch.ones(2, 3200)
    reference = 150 * torch.ones(2, 6)
    predicted = teacher.clone().requires_grad_()
    pitch = reference.clone().requires_grad_()
    loss = acoustic_loss(predicted, pitch, teacher, reference, -55, joint=joint)
    loss.backward()
    assert (predicted.grad[:, :WINDOW] > 0).all()
    assert predicted.grad[:, WINDOW:].count_nonzero() == 0
    if joint:
        assert (pitch.grad[:, :2] > 0).all()
        assert pitch.grad[:, 2:].count_nonzero() == 0
    else:
        assert pitch.grad is None
    changed = teacher.clone()
    changed[:, GUARD:] /= 3
    assert acoustic_loss(changed, pitch, teacher, reference, -55, joint=joint) > loss


def test_only_first_nonfinal_block_can_change():
    class Render:
        mel_cum = None

        def after_mel(self, mel, fin):
            self.mel_cum = mel
            return mel

    engine = SimpleNamespace(Render=Render, ad_batch=None, EN=None, e2b_all=None)
    for protected, final in ((False, False), (True, False), (False, True)):
        render = corrected(engine, lambda block, strength: block + strength, 1, protected).Render()
        mel = torch.full((1, 80, 16), 2.0)
        expected = mel if protected or final else mel + 1
        assert torch.equal(render.after_mel(mel, final), expected)
        assert torch.equal(render.after_mel(mel, False), mel)
        if protected or final:
            assert not hasattr(render, "original_start")
        else:
            assert torch.equal(render.original_start, mel[:, :, :2])


def test_weights_balance_families_then_recordings_then_words():
    rows = [{"id": label, "family": label[0], "excluded": []} for label in ("a1", "a1", "a2", "b1")]
    rows.append({"id": "c1", "family": "c", "excluded": ["timing"]})
    balance(rows)
    assert [r["training_weight"] for r in rows] == [0.125, 0.125, 0.25, 0.5, 0.0]
    with pytest.raises(ValueError):
        balance(rows[-1:])


def test_envelope_uses_only_whole_bins_and_correct_origin():
    pcm = np.full(2400, 0.1)
    assert envelope(pcm, 0) == [None] * 8 + [-20.0] * 16
    assert envelope(pcm, 0.1) == [-20.0] * 8 + [None] * 16
    pcm[1200:1320] = 1
    assert envelope(pcm, 0.05)[8] == 0.0


def test_record_unmarked_and_unsupported_words_without_imputing_labels():
    pcm = 0.1 * np.sin(np.arange(7200) * 0.07)
    row = {
        "id": "first",
        "script_family": "two-words",
        "text": "Start here",
        "samples": len(pcm),
        "lexical_exact_both": False,
        "word_edits": {"ctc": 1, "whisper": 0},
        "words": [
            {
                "index": 0,
                "word": "start",
                "target": False,
                "alignment": {"ctc": {"start_s": 0.06}, "whisper": [0.00, 0.18], "start_s": 0.06, "end_s": 0.15},
            },
            {"index": 1, "word": "here", "target": True, "alignment": None},
        ],
    }
    first, last = annotate(row, pcm)
    assert first["attack"]["onset_s"] == 0.06 and first["excluded"] == ["transcript"]
    assert last["attack"] is last["rms_5ms_dbfs"] is None
    assert last["excluded"] == ["transcript", "timing"]
    row["lexical_exact_both"] = True
    with pytest.raises(ValueError, match="transcript"):
        annotate(row, pcm)
    row["word_edits"]["ctc"] = 0
    row["words"][0]["alignment"]["end_s"] = 0.2
    with pytest.raises(ValueError, match="aligned word"):
        annotate(row, pcm)


def test_family_then_position_weights():
    rows = [
        {"family": "a", "position": 1},
        {"family": "a", "position": 2},
        {"family": "a", "position": 2},
        {"family": "b", "position": 1},
    ]
    np.testing.assert_allclose(mass(rows), [0.25, 0.125, 0.125, 0.5])
    with pytest.raises(ValueError):
        mass([])


def test_prediction_does_not_consult_held_utterance_target():
    rows = [
        {
            "family": str(i),
            "word": "hello",
            "position": 1,
            "pair": f"voice{j}-family{i}",
            "provider": {"high_delta_db": 2.5 + i + j},
            "native": {
                "high_delta_db": 4 + i,
                "step_ratio": 1.2,
                "burst_ms": 12 + j,
                "post_dbfs": -30,
                "pre_dbfs": -33,
            },
        }
        for i in range(4)
        for j in range(2)
    ]
    baseline = evaluate(rows, 0.1)
    rows[0]["provider"]["high_delta_db"] += 25
    perturbed = evaluate(rows, 0.1)
    assert baseline["folds"]["0"]["model"] == perturbed["folds"]["0"]["model"]
    assert baseline["predictions"][0]["estimate"] == perturbed["predictions"][0]["estimate"]
    assert baseline["folds"]["0"]["mae_db"] != perturbed["folds"]["0"]["mae_db"]
    for family, fold in baseline["folds"].items():
        assert family not in fold["model"]["families"]
    with pytest.raises(ValueError):
        evaluate(rows[:4], 0.1)


def test_paired_difference_is_computed_before_family_median():
    rows = [
        {"provider": {"high": x}, "native": {"high": y}, "family": name, "pair": str(i)}
        for i, (name, x, y) in enumerate([("a", 1, 6), ("a", 3, 1), ("a", 4, 8), ("b", 0, 8)])
    ]
    result = aggregate(rows)
    assert result["high"]["provider_native_paired_delta"] == [1.5, 7.0, 6.0]
    assert result["high"]["families"] == 2
    with pytest.raises(ValueError):
        aggregate([])
