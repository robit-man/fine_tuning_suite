from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def pitch_imports(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))


def test_normalized_spoken_word_cost_preserves_numeric_value_and_negation():
    from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

    from audit_native_pitch_retention import normalized_counts

    normalizer = EnglishTextNormalizer({})
    reference = "Do not set it to nine thousand two hundred."
    assert normalized_counts(reference, "Don't set it to 9,200.", normalizer)["word_edits"] == 0
    assert normalized_counts(reference, "Don't set it to 9,100.", normalizer)["word_edits"] == 1
    assert normalized_counts(reference, "Do set it to 9,200.", normalizer)["word_edits"] == 1


def test_scoped_pitch_preserves_pcm_outside_word_and_avoids_integer_wrap():
    from scope_native_pitch_pcm import scope_samples

    stock = np.full(1200, 32767, dtype=np.int16)
    controlled = np.full(1200, -32768, dtype=np.int16)
    scoped = scope_samples(stock, controlled, 120, 1000)
    np.testing.assert_array_equal(scoped[:120], stock[:120])
    np.testing.assert_array_equal(scoped[1000:], stock[1000:])
    assert scoped[120] > 32000
    assert scoped[600] == -32768
    assert stock[600] == 32767


def test_voiced_pitch_preserves_original_mel_and_excitation_on_inactive_frames():
    from types import SimpleNamespace

    import torch

    from render_native_axis_control import signed_vocoder

    class Pitch(torch.nn.Module):
        def forward(self, features, finalize):
            return features[:, 0, :-1]

    predictor = Pitch()
    original = torch.tensor([[[30., 120., 40., 130., 140.]]])

    def inference(speech_feat, finalize):
        return speech_feat, predictor(speech_feat.to(torch.float64), finalize=finalize)

    hift = SimpleNamespace(f0_predictor=predictor, inference=inference,
                           m_source=SimpleNamespace(l_sin_gen=SimpleNamespace(voiced_threshold=10.)))
    render = SimpleNamespace(mel_cum=original)

    def native_batch(vocoder, requests):
        return vocoder.inference(speech_feat=requests[0][0].mel_cum, finalize=False)

    def change(inputs, amount):
        return inputs + amount[:, None] + 1.

    guarded = signed_vocoder(native_batch, (0., .100), 0., -3., mel_pitch=change, shift_excitation=False,
                            voiced_pitch_floor_hz=80.)
    mel, f0 = guarded(hift, [(render, 0, False)])
    torch.testing.assert_close(mel[..., [0, 2, 4]], original[..., [0, 2, 4]], atol=0, rtol=0)
    torch.testing.assert_close(f0[..., [0, 2]], original[:, 0, [0, 2]].double(), atol=0, rtol=0)
    assert torch.all(mel[..., [1, 3]] < original[..., [1, 3]])
    assert hift.inference is inference


def test_spectral_voicing_ignores_mel_frames_beyond_the_ready_pitch_clock():
    import torch

    from native_voicing import FEATURE_NAMES, SPECTRAL_FEATURE_NAMES, NativeVoicingGate, spectral_voicing_features

    mel = torch.full((1, 80, 5), -2., dtype=torch.float64)
    mel[..., 0] = 1.
    mel[..., 3:] = 800.
    pitch = torch.full((1, 3), 125., dtype=torch.float64)
    names = FEATURE_NAMES + SPECTRAL_FEATURE_NAMES
    coef = [0.] * len(names)
    coef[len(FEATURE_NAMES)] = 1.
    gate = NativeVoicingGate({"features": names, "mean": [0.] * len(names), "scale": [1.] * len(names),
                              "coefficients": coef, "intercept": 0., "minimum_probability": .5}, device="cpu")
    torch.testing.assert_close(spectral_voicing_features(mel, 3), spectral_voicing_features(mel[..., :3], 3))
    assert gate(pitch, mel).tolist() == [[True, False, False]]
