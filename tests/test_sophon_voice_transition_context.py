import sys
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
from fit_attack_interval import nested, project, quantile
from fit_transition_context import crossfit, predictors
from label_transition_context import context, dictionary, edge, exclusions, section
from replay_opening_acoustics import original_pitch_input, preserving_batch
from score_opening_codes import check_source


def test_lexicon_edges_are_ambiguous_only_when_alternates_disagree(tmp_path):
    lexicon = tmp_path / "lexicon"
    lexicon.write_text("him HH IH M\nhim(2) IH M\nask AE1 S K\nask(2) AE S K\n")
    mapping = dictionary(lexicon)
    assert edge(mapping, "him", 0) == "unknown"
    assert edge(mapping, "him", -1) == "nasal"
    assert edge(mapping, "ask", 0) == "vowel"
    assert edge(mapping, "absent", 0) == "unknown"


def test_periodicity_is_level_invariant_and_uses_the_right_window():
    time = np.arange(960) / 24000
    vowel = np.sin(time * 2 * np.pi * 500)
    high = np.sin(time * 2 * np.pi * 6000)
    data = context(np.r_[vowel, high], 0.04, ["one", "two"], 1, {})
    assert data["before"]["periodicity"] > 0.99
    assert data["before"]["vowel_share"] > 0.99
    assert data["after"]["vowel_share"] < 0.001
    assert section(np.zeros(960))["periodicity"] == 0
    assert section(vowel / 10)["periodicity"] == pytest.approx(section(vowel)["periodicity"])
    with pytest.raises(ValueError):
        context(np.r_[vowel, high], 0.03, ["one"], 0, {})


def test_combined_exclusion_panel_distinguishes_registered_training_scripts():
    rows = [["a", "en", "A map."], ["train-b", "en", "A door."]]
    train = {"train-b": ("a", "door")}
    assert exclusions(rows, train) == ({("a", "map"), ("a", "door")}, 1)
    with pytest.raises(ValueError, match="overlaps"):
        exclusions(rows + [["c", "en", "[breath] A door."]], train)
    with pytest.raises(ValueError, match="synthetic"):
        exclusions(rows, {"train-b": ("a", "mat")})


def examples(prefix):
    return [
        {
            "position": 1,
            "word": "door",
            "pair": f"{prefix}{i}-{j}",
            "family": f"{prefix}{i}",
            "strong": i >= 3,
            "constant": 3.0,
            "native": {
                "high_delta_db": 4 + i,
                "burst_ms": 10 + j,
                "step_ratio": 2.0,
                "post_dbfs": -20.0,
                "pre_dbfs": -24.0,
            },
            "context": {
                "before": {"periodicity": 0.1, "vowel_share": 0.8, "tilt": 1.0},
                "after": {"periodicity": 0.7, "vowel_share": 0.3, "tilt": 4.0},
                "previous": "vowel",
                "initial": "stop",
            },
            "reference": float(2 * i + j),
        }
        for i in range(4)
        for j in range(2)
    ]


def test_mixed_fit_and_human_calibration_omit_entire_test_family():
    human, provider = examples("human"), examples("provider")
    plan = {"arms": {"mixed": 0.5, "human": 1.0}, "penalty": 0.1}
    base, fits = crossfit(human, provider, plan)
    x = predictors(provider[0])
    provider[0]["reference"] += 80
    assert np.array_equal(x, predictors(provider[0]))
    changed, after = crossfit(human, provider, plan)
    for name in plan["arms"]:
        assert "provider0" not in fits[name]["provider0"]["families"]
        assert fits[name]["provider0"] == after[name]["provider0"]
        assert base[name][0]["estimate"] == changed[name][0]["estimate"]
    model, test = nested(human, 0.1)
    human[0]["reference"] += 80
    new, held = nested(human, 0.1)
    assert model["human0"] == new["human0"]
    assert test[0]["estimate"] == held[0]["estimate"]


def test_central_interval_retains_in_range_predictions():
    assert quantile([9, 4, 2], [0.7, 0.2, 0.1], 0.5) == 9
    assert project(8, 6, [-4, 3]) == 8
    assert project(11, 6, [-4, 3]) == 9
    assert project(1, 6, [-4, 3]) == 2
    with pytest.raises(ValueError):
        project(6, 6, [1, -1])


def test_original_pitch_input_updates_only_the_visible_prefix():
    prefix = torch.tensor([[[2.0, 3.0]]])
    renderer = SimpleNamespace(original_start=prefix)
    mel = torch.ones((4, 1, 4), dtype=torch.float64)
    windows = [(renderer, i, False) for i in (0, 1, 2)] + [(SimpleNamespace(), 0, False)]
    value = original_pitch_input(mel, windows)
    assert value[:, 0, :2].tolist() == [[2.0, 3.0], [3.0, 1.0], [1.0, 1.0], [1.0, 1.0]]
    assert torch.equal(value[:, :, 2:], mel[:, :, 2:])
    assert torch.equal(mel, torch.ones_like(mel))


def test_window_hooks_handle_shared_shapes_and_unwind_after_errors():
    class Predictor(torch.nn.Module):
        def forward(self, x, finalize=True):
            return x

    predictor = Predictor()
    vocoder = SimpleNamespace(f0_predictor=predictor)
    rows = [
        SimpleNamespace(original_start=torch.ones(1, 1, 2) * n, mel_cum=torch.zeros(1, 1, 4)) for n in (1, 2, 3)
    ]
    windows = [(rows[0], 0, False), (rows[1], 1, True), (rows[2], 0, False)]

    def normal(v, _):
        return [
            v.f0_predictor(torch.zeros(2, 1, 4), finalize=False),
            v.f0_predictor(torch.zeros(1, 1, 3), finalize=True),
        ]

    first, last = preserving_batch(normal)(vocoder, windows)
    assert first[:, 0, 0].tolist() == [1.0, 3.0]
    assert last[0, 0].tolist() == [2.0, 0.0, 0.0]
    assert not predictor._forward_pre_hooks

    def failure(v, _):
        v.f0_predictor(torch.zeros(2, 1, 4), finalize=False)
        raise RuntimeError("forced test error")

    with pytest.raises(RuntimeError, match="forced"):
        preserving_batch(failure)(vocoder, windows)
    assert not predictor._forward_pre_hooks


def test_later_pcm_requires_real_samples_not_a_receipt_flag(tmp_path):
    root = tmp_path / "replay"
    root.mkdir()
    shared = {"pitch_sha256": "a" * 64, "source_sha256": "b" * 64, "later_identical": True}
    row = {"samples": 12002, "arms": {}}
    for key in ("stock", "joint"):
        take = row["arms"][key] = {**shared, "file": key + ".wav"}
        with wave.open(str(root / take["file"]), "wb") as out:
            out.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            pcm = np.zeros(row["samples"], dtype="<i2")
            if key == "joint":
                pcm[12000] = 1
            out.writeframes(pcm.tobytes())
    with pytest.raises(ValueError, match="disagree"):
        check_source(tmp_path, row)
    row["arms"]["joint"]["later_identical"] = False
    assert check_source(tmp_path, row) == {"stock": True, "joint": False}
    row["arms"]["joint"]["pitch_sha256"] = "c" * 64
    with pytest.raises(ValueError, match="excitation"):
        check_source(tmp_path, row)


def test_source_ablation_retains_the_unselected_component_without_mutation():
    from probe_opening_excitation import separate

    tone = torch.tensor([1.0, 2.0, 3.0])
    noise = torch.tensor([0.5, 1.0, 1.5])
    total = tone + noise
    assert torch.equal(separate(total, noise, "harmonics"), tone)
    assert torch.equal(separate(total, noise, "noise"), noise)
    assert torch.count_nonzero(separate(total, noise, "neither")) == 0
    assert torch.equal(separate(total, noise, "original"), tone + noise)
    with pytest.raises(ValueError):
        separate(total, noise, "unsupported")


def test_source_windows_preserve_pair_denominator_and_measure_rms():
    from probe_opening_excitation import summarize

    x = np.tile(np.array([500, -500], dtype=np.int16), (3, 960))
    ids = [{"first": word} for word in ("the", "the", "more")]
    measurements = summarize(x, ids, [0, 40])
    assert len(measurements) == 2
    for row in measurements:
        assert row["pairs"] == 2
        assert row["median"] == pytest.approx(1.0)
        assert row["median_dbfs"] == pytest.approx(20 * np.log10(500 / 32768))
    with pytest.raises(ValueError):
        summarize(x, ids, [80])
