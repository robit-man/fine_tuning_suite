import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
from audit_opening_breath import digest
from fit_opening_codes import loss_parts, shift
from label_delivery_codes import weighted_openings
from probe_opening_flow import replace_initial_noise
from replay_opening_codes import initial_event, localized
from score_e2_content import stage
from score_opening_codes import contrast


def test_quiet_codes_equalize_speakers_and_scripts():
    rows = [
        {"speaker": who, "family": family, "codes": [code], "eligible": passed}
        for who, family, code, passed in [
            ("X", "a", 2, True),
            ("X", "a", 3, True),
            ("X", "b", 1, True),
            ("Y", "a", 2, True),
            ("Y", "c", 4, False),
        ]
    ]
    assert weighted_openings(rows) == [
        {"code": 1, "weight": 0.25},
        {"code": 2, "weight": 0.625},
        {"code": 3, "weight": 0.125},
    ]
    with pytest.raises(ValueError, match="at least two"):
        weighted_openings(rows[:3])


def test_disentangle_first_conditioning_code_from_other_changes():
    old = torch.arange(80 * 16).reshape(1, 80, 16)
    new = old[:, :, :2] + 1
    result = localized(old, 0, new)
    assert torch.equal(result[:, :, :2], new)
    assert torch.equal(result[:, :, 2:], old[:, :, 2:])
    assert localized(old, 16, new) is old
    assert torch.equal(localized(old, 0, old[:, :, :2]), old)
    assert initial_event(" [breath] Listen.") and not initial_event("Listen. [breath]")
    with pytest.raises(ValueError, match="block"):
        localized(old, 0, new[:, :, :1])


def test_native_offset_gradient_and_preservation_loss():
    first = torch.zeros(2, 3, 4)
    delta = torch.ones(4, requires_grad=True)
    out = shift(first, delta)
    assert torch.equal(first[:, 1:], out[:, 1:]) and not torch.equal(first, out)
    out.sum().backward()
    assert torch.all(delta.grad == 2)
    logits = torch.zeros(2, 4, 12)
    pred = logits.clone()
    pred[:, 0, 0] = 8
    residual = torch.zeros(2, 24, 5)
    target = torch.tensor([1.0, 0.0, 0.0, 0.0])
    teacher = (logits, None, residual)
    nll, keep, continuous = loss_parts((pred, None, residual), teacher, target)
    assert nll < 0.01 and abs(keep) < 1e-7 and continuous == 0
    pred[:, 1, 1] = 8
    assert loss_parts((pred, None, residual), teacher, target)[1] > 0


def test_flow_probe_preserves_prompt_and_later_noise():
    noise = torch.arange(100).reshape(1, 1, -1)
    stream = SimpleNamespace(P=12, ch=16, noise=noise)
    replace_initial_noise(stream, 16, 3)
    assert torch.equal(stream.noise[:, :, :12], noise[:, :, :12])
    assert torch.equal(stream.noise[:, :, 12:28], noise[:, :, 28:44])
    assert torch.equal(stream.noise[:, :, 28:], noise[:, :, 28:])
    assert stream.noise.data_ptr() != noise.data_ptr()
    with pytest.raises(ValueError, match="wrapped"):
        replace_initial_noise(stream, 32, 6)


def test_manifest_controls_which_arms_can_be_scored(tmp_path):
    source = tmp_path / "source.json"
    source.write_text(json.dumps({"arms": ["stock", "other"], "rows": [{"arms": {"stock": {}}}]}))
    for key in ["unknown", "other"]:
        with pytest.raises(ValueError, match="throughout"):
            stage(source, digest(source), tmp_path / "out", key)
        assert not (tmp_path / "out").exists()


def test_overall_word_score_cannot_hide_individual_miss():
    def measures(dropped):
        return {
            "profile": {"ids": ["one", "two"]},
            "words": 4,
            "level_dbfs": -45 if dropped else -30,
            "correlation": 0.1 if dropped else 0.7,
            "ctc": 1,
            "whisper": 0,
            "cases": {
                key: {
                    "first": not (dropped and i == 0),
                    "after": 0.2 if dropped else 0.0,
                    "results": {"ctc": {"edits": int(i == int(not dropped))}, "whisper": {"edits": 0}},
                }
                for i, key in enumerate(("one", "two"))
            },
        }

    plan = {
        "signal_ratio": 0.5,
        "minimum_level_drop_db": 6.0,
        "active_increase_s": 0.2,
        "gates": [
            "lower_opening_level",
            "lower_shared_signal",
            "no_added_first_word_misses",
            "retain_word_accuracy",
            "no_individual_word_regressions",
            "no_new_trailing_activity",
        ],
    }
    result = contrast(measures(False), measures(True), plan, {})
    assert result["missed"] == ["one"] and result["gates"]["retain_word_accuracy"]
    assert result["regressions"]["ctc"] == ["one"] and result["increased"] == ["one", "two"]
    assert not result["passes"]


def test_coded_corpus_rejects_split_leakage_and_conflicting_labels():
    from package_delivery_codes import check_index

    common = {"id": "take", "speaker": "one", "family": "greeting", "split": "train", "sha256": "hash"}
    original = {**common, "text": "Hello there.", "lexical_exact_both": True}
    row = {
        **common,
        "codes": [0, 6560],
        "text": ["hello", "there"],
        "peak_bin_dbfs": -50.0,
        "first_word": {"start_s": 0.04},
        "eligible": True,
        "excluded": [],
    }
    check_index([row], [original])
    for change in (
        {"split": "validation"},
        {"codes": [6561]},
        {"peak_bin_dbfs": -49.99},
        {"first_word": None},
        {"eligible": False},
    ):
        with pytest.raises(ValueError):
            check_index([{**row, **change}], [original])
    with pytest.raises(ValueError, match="Incomplete"):
        check_index([], [original])
    with pytest.raises(ValueError, match="duplicated"):
        check_index([row, row], [original])
