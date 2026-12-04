from pathlib import Path
from runpy import run_path

import numpy as np
import pytest

PROBE = run_path(str(Path(__file__).resolve().parents[1] / "experiments/sophon-omni-native/probe_audio_representation.py"))


def test_centered_linear_cka_is_invariant_to_translation_scaling_and_rotation():
    gram = PROBE["unit_gram"]
    rng = np.random.default_rng(8)
    x = rng.normal(size=(24, 5))
    basis, _ = np.linalg.qr(rng.normal(size=(5, 5)))
    y = (x @ basis) * 3 + np.arange(5)
    assert PROBE["_cka"](gram(x), gram(y)) == pytest.approx(1)
    with pytest.raises(ValueError, match="nonconstant"):
        gram(np.ones((24, 5)))


def test_nulls_preserve_strata_and_distinguish_temporal_pairing():
    groups = [(domain, duration) for domain in ("speech", "music") for duration in (400, 800) for _ in range(3)]
    rng = np.random.default_rng(17)
    perm = PROBE["duration_permutation"](groups, rng)
    assert sorted(perm) == list(range(len(groups)))
    assert [groups[i] for i in perm] == groups

    time = rng.normal(size=(len(groups), 6, 7))
    qwen = time + rng.normal(size=(len(groups), 1, 7))
    sophon = np.concatenate([qwen, np.zeros(qwen.shape[:2] + (1,))], axis=-1)
    first = PROBE["compare"](qwen, sophon, groups, draws=30)
    assert first == PROBE["compare"](qwen, sophon, groups, draws=30)
    assert first["clip_demeaned_time_bins"]["observations"] == len(groups) * 6
    for result in first.values():
        assert result["observed"] == pytest.approx(1)
        for null in result["null"].values():
            assert null["q975"] < result["observed"]
            assert null["draws"] == 30


def test_waveform_crop_uses_decoded_samples_instead_of_declared_duration():
    import io
    import wave

    stream = io.BytesIO()
    with wave.open(stream, "wb") as writer:
        writer.setparams((1, 2, 16000, 0, "NONE", ""))
        writer.writeframes(np.arange(80_000, dtype="<i2").tobytes())
    row = PROBE["Recording"]("sound", "id-sha", "audio-sha", stream.getvalue(), "wav", 90_000, 16_000)
    pcm, offset, frames = PROBE["waveform_for"](row, 400)
    assert (len(pcm), offset, frames) == (64_000, 8_000, 80_000)
    assert pcm[0] == pytest.approx(8_000 / 32_768)
    assert PROBE["waveform_for"](row, 640) is None
