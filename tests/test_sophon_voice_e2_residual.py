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
from fit_e2_breath_duration import compress_prefix, editable_frames  # noqa: E402
from fit_e2_breath_envelope import apply_envelope, cutoff  # noqa: E402
from fit_talker_code_targets import emit, native_windows, warp_frames  # noqa: E402
from fit_talker_training_targets import with_target_clock  # noqa: E402
from prepare_talker_codec_alignment import emitted_codes, minimum_talker_frames  # noqa: E402
from prepare_talker_word_alignment import compare_clock  # noqa: E402
from score_shared_talker import load_runs, sha256  # noqa: E402
from training_suite.training.sophon_voice.latent_targets import captured_cursor_rows, leading_breath_condition  # noqa: E402


def test_e2_breath_envelope_keeps_the_preword_safety_margin_and_controls():
    mel = torch.ones(1, 80, 70)
    delta = torch.full((80,), .25)
    corrected = apply_envelope(mel, .7, delta)
    guarded = cutoff(.7)
    assert corrected[0, 0, 4] == 1.25
    assert corrected[0, 0, 0] == 1
    torch.testing.assert_close(corrected[:, :, guarded:], mel[:, :, guarded:], rtol=0, atol=0)
    assert torch.all(mel == 1)
    assert apply_envelope(mel, None, delta) is mel


def test_e2_breath_duration_moves_the_transition_without_resampling_it():
    mel = torch.arange(78, dtype=torch.float32).reshape(1, 1, 78)
    at = editable_frames(.76)
    assert at == 30
    shortened = compress_prefix(mel, at, .8)
    removed = mel.shape[-1] - shortened.shape[-1]
    assert removed == 5
    assert torch.equal(shortened[..., :3], mel[..., :3])
    assert torch.equal(shortened[..., at - removed - 3:], mel[..., at - 3:])
    assert compress_prefix(mel, editable_frames(None), .8) is mel
    assert compress_prefix(mel, at, 1.) is mel
    assert compress_prefix(mel, 7, .8) is mel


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


def test_word_clock_retimes_frames_monotonically_and_withholds_alternating_anchors():
    reference = "one two three four five six".split()
    human_starts = [.2, .4, .6, .8, 1., 1.2]
    native_starts = [.4, .8, 1.2, 1.6, 2., 2.4]

    def spans(starts, duration):
        return {"seconds": duration, "word_spans": [
            {"word": word, "start_s": at, "end_s": at + .05, "posterior_mean": .95}
            for word, at in zip(reference, starts, strict=True)
        ]}

    pair = {"target_codes": 40, "target_frames": 11, "native_frames": 26,
            "text_alignment": {"pre_step_cursors": list(range(26)), "duration_aligned_cursors": list(range(0, 21, 2))}}
    result = compare_clock(reference, spans(human_starts, 1.6), spans(native_starts, 4.), pair)
    assert result["status"] == "screened"
    assert len(result["word_anchored_errors_s"]) == len(reference)
    assert sum(result["word_anchored_errors_s"]) < sum(result["duration_linear_errors_s"])
    cursors = result["word_aligned_cursors"]
    assert len(cursors) == pair["target_frames"] and cursors == sorted(cursors)
    result = compare_clock(reference, spans(human_starts, 1.6), spans(native_starts[::-1], 4.), pair)
    assert result["status"] == "non_monotone_clock"


def test_word_warp_interpolates_without_reordering_native_frames():
    frames = torch.tensor([[0., 2.], [1., 3.], [8., 4.]])
    torch.testing.assert_close(warp_frames(frames, [0., .5, 2.], 3), torch.tensor([[0., 2.], [.5, 2.5], [8., 4.]]))
    with pytest.raises(ValueError, match="monotone"):
        warp_frames(frames, [0., 2., .5], 3)


def test_training_target_cursor_preserves_original_and_retains_unresolved_pairs():
    pair = {"id": "known", "target_frames": 3,
            "text_alignment": {"token_ids": [8, 9, 10], "duration_aligned_cursors": [0, 1, 2]}}
    assert with_target_clock(pair, None) is pair
    training = with_target_clock(pair, {"status": "screened", "word_aligned_cursors": [0, 0, 2]})["text_alignment"]
    assert training["training_target_cursors"] == [0, 0, 2] and training["duration_aligned_cursors"] == [0, 1, 2]
    fallback = with_target_clock(pair, {"status": "insufficient_matched_words"})["text_alignment"]
    assert fallback["training_target_cursors"] == [0, 1, 2] and fallback["training_target_clock"] == "duration-linear"
    with pytest.raises(ValueError, match="invalid native text cursors"):
        with_target_clock(pair, {"status": "screened", "word_aligned_cursors": [0, 2, 1]})


def test_leading_breath_strength_leaves_the_native_mask_and_other_events_intact():
    engine = SimpleNamespace(S=SimpleNamespace(P_ID=99), MK=SimpleNamespace(PT={"[breath]": 1}))
    conditions = [{"ids": [99, 10, 99], "evv": torch.tensor([[1., 0., 1.], [0., 0., 1.], [1., 0., 1.]])}]
    adjusted, applied = leading_breath_condition(engine, conditions, 50)
    assert applied and adjusted[0]["ids"] == conditions[0]["ids"]
    torch.testing.assert_close(adjusted[0]["evv"], torch.tensor([[.5, 0., 1.], [0., 0., 1.], [1., 0., 1.]]))
    assert conditions[0]["evv"][0, 0] == 1
    for unmodified in (
        [{"ids": [10, 99], "evv": torch.tensor([[0., 0., 1.], [1., 0., 1.]])}],
        [{"ids": [99, 10], "evv": torch.tensor([[0., 1., 1.], [0., 0., 1.]])}],
    ):
        result, applied = leading_breath_condition(engine, unmodified, 50)
        assert result is unmodified and not applied


@pytest.mark.parametrize(("name", "parameter", "invalid"), [
    ("leading-breath-6", {"leading_breath_frames": 6}, {"leading_breath_percent": 50}),
    ("leading-breath-strength-50", {"leading_breath_percent": 50}, {"leading_breath_percent": 100}),
])
def test_native_breath_comparison_binds_the_unmodified_model(tmp_path, name, parameter, invalid):
    panel = tmp_path / "panel.json"
    panel.write_text(json.dumps([["leading", "en", "[breath] It worked."]]))
    frozen = {"model": "native", "upstream_commit": "revision", "seed": 1, "decoder_steps": 2,
              "waveform_seed": "per case", "sample_rate_hz": 24000, "voice_sha256": "voice",
              "panel_sha256": sha256(panel), "audit_sha256": "weights", "capture_code_sha256": "capture",
              "training_arm": "stock", "overlay_sha256": None}
    summary = {"completed": 1, "replay_exact": 1,
               "rows": [{"id": "leading", "language": "en", "tagged_text": "[breath] It worked."}]}
    arms = ("stock", name)
    for arm in arms:
        directory = tmp_path / arm
        directory.mkdir()
        (directory / "summary.json").write_text(json.dumps(summary))
    (tmp_path / "stock/source.json").write_text(json.dumps({**frozen, "arm": "stock"}))
    candidate = tmp_path / name / "source.json"
    source = {**frozen, "arm": name, **parameter}
    candidate.write_text(json.dumps(source))
    assert tuple(load_runs(tmp_path, panel, "voice", arms)) == arms
    for change in ({"audit_sha256": "other"}, invalid, {"overlay_sha256": "adapter"}):
        candidate.write_text(json.dumps({**source, **change}))
        with pytest.raises(ValueError, match="unexpected"):
            load_runs(tmp_path, panel, "voice", arms)
