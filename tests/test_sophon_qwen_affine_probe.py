from pathlib import Path
from runpy import run_path

import numpy as np
import pytest


@pytest.fixture
def probe(monkeypatch):
    experiment = Path(__file__).resolve().parents[1] / "experiments/sophon-omni-native"
    monkeypatch.syspath_prepend(str(experiment))
    return run_path(str(experiment / "probe_sophon_qwen_affine.py"))


def test_duration_derangement_moves_complete_groups_without_changing_duration(probe):
    lengths = [4, 4, 4, 8, 8, 8]
    shuffle = probe["duration_derangement"]
    perm = shuffle(lengths, np.random.default_rng(22))
    assert sorted(perm) == list(range(len(lengths)))
    assert not np.any(perm == np.arange(len(lengths)))
    assert [lengths[i] for i in perm] == lengths
    np.testing.assert_array_equal(perm, shuffle(lengths, np.random.default_rng(22)))
    with pytest.raises(ValueError, match="multiple waveform groups"):
        shuffle([4, 8, 8], np.random.default_rng(22))


def test_train_only_affine_beats_duration_shuffle_and_target_mean_on_new_clips(probe):
    rng = np.random.default_rng(83)
    durations = [20] * 8 + [30] * 8
    weight = rng.normal(size=(5, 7)).astype(np.float32)
    bias = rng.normal(size=5).astype(np.float32)
    source = [rng.normal(size=(duration, 7)).astype(np.float32) for duration in durations]
    target = [clip @ weight.T + bias for clip in source]
    affine, controls, mean, alpha, _ = probe["fit_maps"](source, target, durations)
    assert affine[0].shape == weight.shape and affine[1].shape == bias.shape
    assert alpha > 0
    np.testing.assert_allclose(mean, np.concatenate(target).mean(0), atol=1e-6)

    xval = [rng.normal(size=(24, 7)).astype(np.float32) for _ in range(6)]
    yval = [clip @ weight.T + bias for clip in xval]
    evaluate = probe["validation_metrics"]
    matched = evaluate(xval, yval, *affine)["clip_macro"]
    assert matched["cosine"] > 0.99
    for other in [(np.zeros_like(weight), mean), *controls]:
        reference = evaluate(xval, yval, *other)["clip_macro"]
        assert matched["mse"] < reference["mse"] * 0.1
        assert matched["cosine"] > reference["cosine"] + 0.2
