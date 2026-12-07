import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/sophon-voice"))

from fit_e2_reference_residual import differentiate_chunk, load_enrollment  # noqa: E402
from fit_e2_speaker_probe import predict  # noqa: E402
from fit_talker_code_targets import emit, native_windows  # noqa: E402
from prepare_talker_codec_alignment import emitted_codes, minimum_talker_frames  # noqa: E402
from training_suite.training.sophon_voice.latent_targets import captured_cursor_rows  # noqa: E402


def test_recomputed_native_steps_preserve_conditioning_gradients_with_left_context():
    prompt = torch.tensor([[[0.3, 0.6, 0.9]]])
    past = ([torch.tensor([[[0.8, 0.2]]]), torch.tensor([[[0.9, 0.5]]])], torch.tensor([[[0.8, 0.7]]]))
    stream = SimpleNamespace(P=3, ch=2, n=1, left=1, nt=2, noise=torch.arange(14).view(1, 1, -1) / 14,
                             chunks=[past], mur=prompt, mr=prompt / 2, pstates=[prompt / 4, prompt / 3],
                             ts=torch.tensor([0., .3, 1.]))

    def velocity(value, mu, cond, prompt_length, context, length):
        assert (prompt_length, context, length) == (3, 1, 2)
        # Time and conditioning both contribute so reversed recomputation order is observable.
        return (value.square() + mu * (stream._t + 1) + cond.mean(dim=-1, keepdim=True))[:, :, -length:]

    stream._vel = velocity
    seed = torch.tensor([[[.55, .64]]])
    eager_input = seed.clone().requires_grad_()
    recomputed_input = seed.clone().requires_grad_()
    eager = differentiate_chunk(stream, eager_input, recompute=False)
    recomputed = differentiate_chunk(stream, recomputed_input, recompute=True)
    torch.testing.assert_close(eager, recomputed)
    eager.sum().backward()
    recomputed.sum().backward()
    torch.testing.assert_close(eager_input.grad, recomputed_input.grad)
    assert (recomputed_input.grad.abs() > 0).all()
    assert stream.n == 1 and stream.chunks == [past]


def test_pinned_centroid_uses_only_same_speaker_references_from_other_sessions(tmp_path):
    def row(name, session):
        return {"id": name, "session_id": session, "speaker_id": "speaker", "split": "dev",
                "text_verbatim": f"text {name}", "audio": {"sha256": name}}

    target, reference, third, fourth = (row("target", "chapter-a"), row("reference", "chapter-b"),
                                        row("third", "chapter-b"), row("fourth", "chapter-c"))
    manifest = tmp_path / "corpus.json"
    selection = tmp_path / "selection.json"
    manifest.write_text(json.dumps({"samples": [target, reference, third, fourth]}))
    entries = [{"id": value["id"], "session": value["session_id"], "sha256": value["audio"]["sha256"]}
               for value in (reference, third, fourth)]
    selection.write_text(json.dumps({"target": entries}))
    assert load_enrollment(selection, manifest, [(target, reference)]) == {"target": [reference, third, fourth]}
    entries[2] = {"id": "target", "session": "chapter-a", "sha256": "target"}
    selection.write_text(json.dumps({"target": entries}))
    with pytest.raises(ValueError, match="independent chapters"):
        load_enrollment(selection, manifest, [(target, reference)])


def test_speaker_probe_has_finite_acoustic_gradients():
    generator = torch.Generator().manual_seed(4)
    mels = torch.randn(1, 20, 80, generator=generator, requires_grad=True)
    weights = {"mean": torch.zeros(240), "scale": torch.ones(240), "bias": torch.zeros(192),
               "readout": torch.randn(240, 192, generator=generator)}
    embedding = predict(mels, weights)
    torch.testing.assert_close(embedding.norm(dim=-1), torch.ones(1))
    embedding[0, 0].backward()
    assert torch.isfinite(mels.grad).all() and mels.grad.norm() > 0


def test_human_codec_frame_budget_tracks_the_native_cadence_drop():
    for codes, frames in ((24, 6), (25, 7), (26, 7), (50, 13), (51, 14), (250, 65)):
        assert minimum_talker_frames(codes) == frames
        assert emitted_codes(frames - 1) < codes <= emitted_codes(frames) < codes + 4


def test_batched_emission_preserves_order_and_masks_dropped_and_extra_rows():
    class Adapter:
        ad = SimpleNamespace(la=2)

        def __call__(self, frames):
            starts = (4 * frames[..., 0]).unsqueeze(-1)
            codes = (starts + torch.arange(4)).flatten(start_dim=1)
            mel = codes.repeat_interleave(2, dim=-1).unsqueeze(1)
            return codes.unsqueeze(1), mel, mel.transpose(1, 2)

    frames = torch.arange(35.).reshape(-1, 1)
    codes, mel, residual = emit(Adapter(), frames, 130)
    expected = torch.tensor([i for i in range(140) if i % 26 != 25], dtype=torch.float32)[:130]
    torch.testing.assert_close(codes[:, 0], expected)
    torch.testing.assert_close(mel[0], expected.repeat_interleave(2))
    torch.testing.assert_close(residual[:, 0], mel[0])
    windows = list(native_windows(len(frames), 2))
    assert windows[0] == (0, 3, 0, 2)
    assert windows[3] == (0, 10, 6, 8)
    assert windows[-1] == (5, 35, 34, 35)


def test_native_cursor_capture_skips_the_unemitted_stop_frame():
    trace = [[0, 0, 3, 4, 1, 1], [1, 1, 3, 4, 1, 1], [2, 2, 3, 4, 1, 0]]
    assert captured_cursor_rows(trace, [[10, 11, 99]], 2) == {
        "token_ids": [10, 11, 99], "text_context_length": 4, "register": 1, "pre_step_cursors": [0, 1],
    }
    with pytest.raises(ValueError, match="emitted frame sequence"):
        captured_cursor_rows(trace, [[10, 11, 99]], 3)
