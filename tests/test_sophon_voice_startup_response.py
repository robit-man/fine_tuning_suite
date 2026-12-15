import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
from fit_opening_motion import checks, motion, objective, transition
from fit_opening_rise import OpeningRise, measure, rise_loss, speech_guard, targets
from package_eleven_rise import annotate
from probe_startup_response import HISTORY, HOP, decode, variants
from replay_opening_acoustics import original_pitch_input


@pytest.mark.parametrize("mode", ["cold", "repeat", "floor"])
def test_decoder_history_has_original_clock_and_source(mode):
    x = torch.randn(1, 80, 16)
    src = torch.randn(1, 1, 13 * HOP)
    silence = torch.full_like(x, -11.5)

    def verify(mel, signal, finalize):
        assert finalize is False
        offset = 0 if mode == "cold" else HISTORY
        assert torch.equal(mel[:, :, offset:], x[:, :, :13])
        assert torch.equal(signal[:, :, offset * HOP :], src)
        assert not signal[:, :, : offset * HOP].count_nonzero()
        if offset:
            context = silence if mode == "floor" else x
            assert torch.equal(mel[:, :, :offset], context[:, :, :1].expand(-1, -1, offset))
        return signal[:, 0]

    hift = SimpleNamespace(decode=verify, f0_predictor=SimpleNamespace(condnet=[SimpleNamespace(causal_padding=3)]))
    assert torch.equal(decode(hift, x, src, mode, silence), src[:, 0])
    with pytest.raises(ValueError):
        decode(hift, x, src[:, :, :-1])


def test_quiet_controls_are_local_and_do_not_alias_stock():
    x = torch.randn(1, 80, 16)
    quiet = torch.randn_like(x)
    controls = dict(variants(x, x + 1, quiet, x - 5))
    for n in (2, 3, 4):
        y = controls[f"quiet{n}"]
        assert torch.equal(y[:, :, :n], quiet[:, :, :n])
        assert torch.equal(y[:, :, n:], x[:, :, n:])
    assert torch.equal(x, controls["stock"])


def test_rise_changes_only_three_columns_and_restores_pitch():
    m = OpeningRise()
    x = torch.randn(1, 80, 16)
    assert torch.equal(x, m(x))
    with torch.no_grad():
        m.project[-1].bias.fill_(0.7)
    y = m(x)
    assert torch.equal(x, m(x, 0)) and torch.equal(x[:, :, 3:], y[:, :, 3:])
    assert not torch.equal(x[:, :, 2], y[:, :, 2])
    r = SimpleNamespace(original_start=x[:, :, :3])
    for offset in (0, 1, 2, 3, 4):
        out = original_pitch_input(y[:, :, offset:], [(r, offset, False)])
        assert torch.equal(out, x[:, :, offset:])
    with pytest.raises(ValueError):
        m(x, float("nan"))


def row(key, speaker, family, start=0.1):
    return {
        "id": key,
        "sha256": "f" * 64,
        "speaker": speaker,
        "family": family,
        "first_word": {"start_s": start},
        "eligible": True,
        "excluded": [],
    }


def test_reference_bands_and_exclusions_match_training():
    x = np.zeros(1920)
    x[120:240] = 0.05
    y = annotate(row("a", "speaker", "fam", 0.06), x)
    assert not y["excluded"][0]
    assert y["excluded"][1] == ["active_bin"]
    assert y["excluded"][8] == ["speech_guard"]
    assert y["power"][1][0] == pytest.approx(0.05**2)
    assert measure(x).shape == (16, 7)
    excluded = {**row("a", "s", "f"), "eligible": False, "excluded": ["transcript"], "first_word": None}
    assert all("transcript" in e for e in annotate(excluded, x)["excluded"])
    with pytest.raises(ValueError):
        speech_guard(0.04)


def test_each_speaker_and_family_has_equal_weight_per_bin():
    rows = [row("a", "s", "x"), row("b", "s", "x"), row("c", "s", "y"), row("d", "t", "z")]
    waves = {k: np.full(1920, n * 1e-4) for n, k in enumerate("abcd", 1)}
    ref, counts = targets(waves, {"rows": rows})
    assert counts == [4] * 16
    assert np.allclose(10 ** (ref[:, 0] / 10), (((1 + 4) / 2 + 9) / 2 + 16) / 2 * 1e-8, atol=1e-13)
    waves["d"][120:240] = 1
    with pytest.raises(ValueError):
        targets(waves, {"rows": rows})


@pytest.mark.parametrize("joint", [False, True])
def test_rise_protects_early_words_and_propagates_gradients(joint):
    x = torch.ones(2, 3600) * 0.02
    y = x.clone().requires_grad_()
    loss = rise_loss(y, x, torch.full((16, 7), -60.0), torch.tensor([8, 16]), joint=joint)
    loss.backward()
    assert y.grad.isfinite().all() and torch.count_nonzero(y.grad[0, :960]) > 0
    assert not torch.count_nonzero(y.grad[0, 960:])
    assert torch.count_nonzero(y.grad[1, 960:1920]) > 0
    assert not torch.count_nonzero(y.grad[1, 1920:])


def test_motion_is_level_invariant_and_respects_guard():
    x = np.linspace(0.0001, 0.3, 4800)
    shape = motion(x, 0.1)
    assert np.allclose(shape, motion(x * 0.5, 0.1))
    assert np.all(np.diff(shape) > 0)
    with pytest.raises(ValueError):
        motion(x, 0)
    rows = [{"guard": i, "motion": shape.tolist()} for i in range(8, 17)]
    teacher = torch.ones(9, 3600) * 0.1
    levels, mask = transition(teacher, torch.full((8,), -70.0), rows)
    assert mask.sum(dim=1).tolist() == list(range(8, 17))
    assert torch.allclose(levels[~mask], torch.full_like(levels[~mask], -20))
    assert (levels[-1, 7:17].diff() > 0).all()
    y = teacher.clone().requires_grad_()
    objective(y, teacher, levels, mask, motion_loss=True).backward()
    assert torch.isfinite(y.grad).all() and y.grad[:, :960].count_nonzero()
    assert not y.grad[:, 2040:].count_nonzero()


def test_motion_validation_rejects_lost_pairs_and_a_fixed_rise():
    stock = {"median_dbfs": -30, "median_rise_db": 9, "signal": {"pairs": 20, "median": 0.5}}
    arm = {
        "median_dbfs": -62,
        "median_rise_db": 10,
        "signal": {"pairs": 20, "median": 0.22},
        "dominant": 15,
        "protected_mae_db": 1.0,
    }
    assert all(checks(stock, arm).values())
    arm.update(dominant=16, signal={"pairs": 19, "median": 0.1})
    assert {k for k, v in checks(stock, arm).items() if not v} == {"spread", "lower_shared"}
