import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))

from e2_context import CommittedContext, render_blocks
from fit_e2_trajectory import (
    CorrectionStream,
    HistoryTrajectory,
    Trajectory,
    pairs,
    streamed,
)
from score_e2_trajectory import measure, relative_phase_counts, summarize


@pytest.mark.parametrize("size", [1, 16, 17, 47, 48, 49])
@pytest.mark.parametrize("kind", [Trajectory, HistoryTrajectory])
def test_online_matches_training_including_final_blocks(kind, size):
    torch.manual_seed(14)
    model = kind()
    with torch.no_grad():
        model.net[-1].weight.normal_(std=0.2)
        x = torch.randn(1, 80, size)
        expected = model(x, 16)
        torch.testing.assert_close(expected, streamed(model, x, 16))
        assert torch.equal(x, model(x, 16, 0))
        assert (expected - x).abs().max() <= 3.000001
        if size > 16:
            changed = x.clone()
            changed[..., 16:] += 2.0
            torch.testing.assert_close(expected[..., :16], model(changed, 16)[..., :16])


def test_history_is_local_to_one_turn_and_four_frames():
    torch.manual_seed(2)
    model = HistoryTrajectory()
    with torch.no_grad():
        model.net[-1].weight.normal_()
        x = torch.randn(1, 80, 32)
        stream = CorrectionStream(model, 16)
        stream.push(x[..., :16], final=False)
        assert stream.history.shape == (1, 16, 4)
        last = stream.push(x[..., 16:], final=True)
        assert stream.closed and stream.history is None
        with pytest.raises(ValueError):
            stream.push(x[..., 16:], final=True)
        clean = CorrectionStream(model, 16).push(x[..., 16:], final=True)
        assert not torch.equal(clean[..., :4], last[..., :4])
        torch.testing.assert_close(clean[..., 4:], last[..., 4:])


def test_incomplete_teacher_and_shared_scripts_are_rejected():
    panel = {
        "rows": [
            {"id": "a", "split": "train", "script_sha256": "a"},
            {"id": "b", "split": "development", "script_sha256": "b"},
        ]
    }
    x = np.ones((80, 64), dtype=np.float32)
    base = {key: {16: x, 20: x} for key in "ab"}
    teacher = {key: {64: x} for key in "ab"}
    assert len(pairs(panel, base, teacher)["train"]) == 2
    with pytest.raises(ValueError):
        pairs(panel, base, {"a": {64: x}, "b": {16: x}})
    panel["rows"][1]["script_sha256"] = "a"
    with pytest.raises(ValueError):
        pairs(panel, base, teacher)


def test_clock_and_equal_rms_counts_distinguish_quieter_from_cleaner():
    time = np.arange(24000) / 24000
    tone = 0.03 * np.sin(2 * np.pi * 170 * time)
    for at in (0.306, 0.626, 0.946):
        window = np.exp(-(((time - at) / 0.0015) ** 2))
        tone += 0.14 * window * np.sin(2 * np.pi * 6000 * time)
    stock = measure(tone, 16)
    attenuated = measure(0.01 * tone, 16, stock["rms_dbfs"])
    clean = measure(0.03 * np.sin(2 * np.pi * 170 * time), 16, stock["rms_dbfs"])
    rows = [{"width": 16, "arms": {"stock": stock, "attenuated": attenuated, "clean": clean}}]
    quiet = summarize(rows, "attenuated")
    assert quiet["strong"] == 0 and quiet["equal_rms_strong"] == 3
    assert quiet["matched_narrow"]["before"] == 3
    assert summarize(rows, "clean")["equal_rms_strong"] == 0
    assert summarize(rows, "clean")["matched_narrow"]["all"] == 0


def test_profile_includes_events_moved_over_the_cut_but_excludes_endpoints():
    events = [{"time_s": x} for x in (0.002, 0.306, 0.322, 0.640, 0.650, 0.952)]
    assert relative_phase_counts(events, 16, 48) == {"all": 6, "before": 1, "after": 3}


class FakeEager(CommittedContext):
    def __init__(self):
        self.ch = 4
        self.n = 0
        self.noise = torch.ones(1, 80, 80)
        self.P = 2
        self.use_graph = False
        self.chunks = []

    def gen(self, x):
        self.n += 1
        self.chunks.append(([x, x + 1], x))
        return x


def test_discard_speculative_context_at_every_solver_step():
    stream = FakeEager()
    x = torch.arange(10.0).view(1, 1, 10)
    assert torch.equal(torch.cat(list(render_blocks(stream, x, 2)), dim=-1), x)
    assert [mu.shape[-1] for states, mu in stream.chunks] == [4, 4, 2]
    assert all(state.shape == mu.shape for states, mu in stream.chunks for state in states)
    with pytest.raises(ValueError):
        stream.push_block(x[..., :1], final=True)


def test_pitch_labels_preserve_unvoiced_gaps_and_partial_frames():
    from label_synthetic_acoustics import contour

    values = {
        "pitch": np.array([100.0, 0.0, 200.0]),
        "pitch_times": np.array([0.01, 0.02, 0.03]),
        "hnr": np.array([10.0, -200.0, 14.0]),
    }
    features = contour(np.ones(1000) * 0.1, values)
    assert features["pitch_hz"] == [100.0, None, 200.0]
    assert features["median_harmonicity_db"] == 12.0
    assert features["rms_10ms_dbfs"] == [-20.0] * 4
    assert features["rms_tail_samples"] == 40


def test_no_pitch_or_harmonicity_is_imputed_for_unvoiced_takes():
    from label_synthetic_acoustics import contour

    values = {"pitch": np.zeros(3), "pitch_times": np.array([0.01, 0.02, 0.03]), "hnr": np.array([-200.0])}
    features = contour(np.ones(800) * 0.03, values)
    assert features["median_f0_hz"] is None
    assert features["median_harmonicity_db"] is None
    assert features["f0_p10_to_p90_semitones"] is None
    with pytest.raises(ValueError):
        contour(np.zeros(800), values)


def test_attack_loss_is_level_independent_and_protects_teacher_releases():
    from e2_attack_prior import attack_contrast, isolated_attack_loss

    t = torch.arange(24000, dtype=torch.float64)[None] / 24000
    plain = 0.05 * torch.sin(t * 2 * torch.pi * 200)
    release = 0.2 * torch.sin(t * 2 * torch.pi * 6000) * torch.exp(-(((t - 0.344) / 0.001) ** 2))
    wave = (plain + release).requires_grad_()
    peak = attack_contrast(wave)
    torch.testing.assert_close(peak, attack_contrast(0.01 * wave))
    assert isolated_attack_loss(peak, peak.roll(2, -1), 1.35) == 0
    assert isolated_attack_loss(peak, peak.roll(16, -1), 1.35) > 0
    loss = isolated_attack_loss(peak, attack_contrast(plain), 1.35)
    loss.backward()
    assert loss > 0 and torch.isfinite(wave.grad).all() and wave.grad.abs().sum() > 0
    assert not attack_contrast(torch.zeros_like(plain)).any()


def test_synthetic_prior_rejects_script_leakage_and_unregistered_takes(tmp_path):
    from e2_attack_prior import calibrate, script_id

    (tmp_path / "clip.wav").touch()
    row = {
        "id": "a",
        "sha256": "sha",
        "file": "clip.wav",
        "split": "train",
        "synthetic": True,
        "language": "en",
        "text": "It's clear.",
    }
    assert script_id("IT’S clear!") == script_id(row["text"])
    with pytest.raises(ValueError, match="disjoint"):
        calibrate(tmp_path, [row], {script_id("It's clear")})
    with pytest.raises(ValueError, match="disjoint"):
        calibrate(tmp_path, [dict(row, split="development")], set())


def test_word_pack_preserves_unknown_alignment_and_changed_hash(monkeypatch):
    import package_synthetic_speech as pack

    row = {
        "text": "Hi again.",
        "sha256": "a",
        "onset_labels": [{"word": "Hi", "word_index": 0, "aligned_by_both": False}],
    }
    monkeypatch.setattr(pack, "supported_words", lambda *_: {1: {"start_s": 0.4}})
    result = pack.word_labels(row, {"hash": "a"}, {"input_sha256": "a"})
    assert result[0]["target"] and result[0]["alignment"] is None
    assert result[1]["alignment"]["start_s"] == 0.4
    with pytest.raises(ValueError, match="disagree"):
        pack.word_labels(row, {"hash": "b"}, {"input_sha256": "a"})
    row["onset_labels"][0]["aligned_by_both"] = True
    with pytest.raises(ValueError, match="differ"):
        pack.word_labels(row, {"hash": "a"}, {"input_sha256": "a"})


def test_paired_intervals_keep_variant_families_together():
    from compare_e2_schedules import paired_summary

    records = [
        {"family": key, "windows": 5, "baseline": 2, "candidate": value, "new_frames": []}
        for key, value in (("a", 0), ("a", 2), ("b", 1))
    ]
    summary = paired_summary(records)
    assert summary["families"] == 2 and summary["takes"] == 3
    assert summary["cluster_interval_pp"] == [-20.0, -20.0]


def test_audition_keeps_reference_order_and_exact_pcm(tmp_path):
    import json
    import wave
    from hashlib import sha256

    from presentation.continuous_audition import assemble

    pcm = np.arange(-99, 100, dtype="<i2").tobytes()
    path = tmp_path / "a.wav"
    with wave.open(str(path), "wb") as out:
        out.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        out.writeframes(pcm)
    item = {"label": "first", "file": "a.wav", "sha256": sha256(path.read_bytes()).hexdigest()}
    example = {"id": "a", "reference": "Test.", "tracks": [item]}
    data = json.dumps({"examples": [example]}).encode()
    (tmp_path / "results.json").write_bytes(data)
    sel = [("a", "first")] * 2
    rows = assemble(tmp_path, sha256(data).hexdigest(), sel, tmp_path / "series")
    assert rows[1]["start_sample"] == 12000 + 199 and rows[0]["text"] == "Test."
    with wave.open(str(tmp_path / "series/continuous.wav")) as audio:
        assert audio.readframes(audio.getnframes()) == pcm + bytes(24000) + pcm
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed audio"):
        assemble(tmp_path, sha256(data).hexdigest(), sel, tmp_path / "second")


def test_content_distance_rejects_unpaired_or_trainable_teacher():
    from e2_content import distance

    fixed = torch.zeros(2, 1, 20, 3)
    fixed[..., 0] = 1
    assert distance(fixed, fixed) == 0
    changed = fixed.clone()
    changed[..., 4, 0] = 0
    changed[..., 4, 1] = 1
    changed.requires_grad_()
    value = distance(changed, fixed)
    assert value > 1 / 20
    value.backward()
    assert changed.grad.isfinite().all() and changed.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="fixed"):
        distance(fixed, changed)
    with pytest.raises(ValueError, match="matching"):
        distance(changed, fixed[:, :, :-1])


def test_speech_frontend_preserves_sample_gradients_and_frame_count():
    from e2_content import filterbank

    x = torch.randn(1, 16000, requires_grad=True)
    bank = torch.rand(257, 80, dtype=torch.float64)
    window = torch.hann_window(400, periodic=False, dtype=torch.float64).pow(0.85)
    features = filterbank(x, window, bank)
    assert features.shape == (1, 49, 160)
    features[0, 0, 0].backward()
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    assert filterbank(x[:, :720], window, bank)[0, -1, 80:].eq(1).all()
    with pytest.raises(ValueError, match="filterbank"):
        filterbank(x[:, :399], window, bank)


def test_content_scoring_separates_mandarin_and_rejects_unmatched_controls():
    from copy import deepcopy

    from score_e2_content import compare, lexical

    assert lexical("门 开了！", "门开呢。", "zh") == (1, 3)
    assert lexical("Door is open", "Door's open", "en") == (1, 3)
    case = {
        "id": "a",
        "text": "门开了",
        "language": "zh",
        "stock_sha256": "base",
        "width": 16,
        "samples": 48000,
        "results": {"whisper": {"transcript": "门开了", "edits": 0, "reference": 3}},
    }
    before = {"aligner_sha256": "ctc", "asr_sha256": "asr", "cases": [case]}
    after = deepcopy(before)
    after["cases"][0]["results"]["whisper"].update(transcript="门开呢", edits=1)
    assert compare(before, after)["zh-cues-whisper"]["worse"] == ["a"]
    after["cases"][0]["results"]["whisper"]["edits"] = 0
    with pytest.raises(ValueError, match="edits"):
        compare(before, after)
    after["cases"][0]["stock_sha256"] = "changed"
    with pytest.raises(ValueError, match="stock"):
        compare(before, after)


def test_pairing_uses_separate_clocks_and_preserves_exclusions():
    from label_synthetic_pairs import paired_words

    a = {"index": 0, "word": "come", "alignment": {"start_s": 0.07}, "acoustic": {"onset_s": 0.07}}
    b = {"index": 0, "word": "come", "alignment": {"start_s": 0.33}}
    native = [a]
    row = {
        "text": "Come.",
        "words": [b],
        "onset_labels": [{"word_index": 0, "acoustic": {"onset_s": 0.33}}],
        "lexical_exact_both": True,
    }
    measured = paired_words(row, native, True)[0]
    assert measured["native_span"]["start_s"] != measured["provider_span"]["start_s"]
    assert measured["onset_eligible"] and measured["lexical_eligible"]
    assert not paired_words(row, native, False)[0]["lexical_eligible"]
    row["lexical_exact_both"] = False
    assert not paired_words(row, native, True)[0]["onset_eligible"]
    native[0]["word"] = "here"
    with pytest.raises(ValueError, match="Different spoken text"):
        paired_words(row, native, True)


def test_corpus_rejects_duplicate_names_and_modified_audio(tmp_path):
    from hashlib import sha256

    from package_synthetic_speech import verified_archive

    out = tmp_path / "training.tar.gz"
    (tmp_path / "a.wav").write_bytes(b"test")
    audio = {"a.wav": sha256(b"test").hexdigest()}
    with pytest.raises(ValueError, match="Repeated"):
        verified_archive(tmp_path, out, audio, {"a.wav": b"other"})
    with pytest.raises(ValueError, match="portable"):
        verified_archive(tmp_path, out, audio, {"../b": b"text"})
    (tmp_path / "a.wav").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Packed file changed"):
        verified_archive(tmp_path, out, audio, {"readme": b"expected"})


def test_flow_sampling_restores_the_pinned_head_on_success_and_failure():
    from pair_synthetic_speech import flow_sampling

    class Head:
        def sample(self, y, temp, zrest):
            return y, temp, zrest

    original = Head.sample
    with flow_sampling(Head, 0.15):
        assert Head().sample(2, 0, 3) == (2, 0.15, 3)
    assert Head.sample is original
    with pytest.raises(ValueError, match="already changed"), flow_sampling(Head, 0.15):
        Head().sample(2, 0.7, 3)
    assert Head.sample is original
    with pytest.raises(RuntimeError, match="never called"), flow_sampling(Head, 0.15):
        pass
    assert Head.sample is original


def test_repeat_panel_seed_order_and_independent_take_denominators():
    from copy import deepcopy

    from label_synthetic_pairs import stability
    from pair_synthetic_speech import repetition_plan

    initial = [{"id": "first"}, {"id": "second"}]
    plan = repetition_plan(initial, 4, 2)
    assert [r["seed"] for r in plan] == [6, 7, 8, 9]
    assert [r["base_id"] for r in plan] == ["first", "second"] * 2
    assert [r["take"] for r in plan] == [2, 2, 3, 3]
    original = {
        "family": "first",
        "text": "One word",
        "provider": {"text": "One word"},
        "native": {
            "seed": 4,
            "sha256": "one",
            "lexical_exact_both": True,
            "take": 1,
            "flow_temperature": 0,
            "transcripts": {"ctc": "ONE WORD", "whisper": "One word."},
        },
    }
    second = deepcopy(original)
    second["native"].update(seed=6, sha256="two", take=2, flow_temperature=0.15, lexical_exact_both=False)
    second["native"]["transcripts"]["whisper"] = "One bird"
    result = stability([original, deepcopy(original), second])
    assert result["unique_native_hashes"] == 2 and result["families"] == 1
    assert result["native_exact"] == 1 and result["families_always_exact"] == 0
    assert result["native_panels"][2]["edits"] == {"ctc": 0, "whisper": 1}
    assert result["native_panels"][1]["reference_words"] == 2
    second["native"]["sha256"] = "one"
    with pytest.raises(ValueError, match="Duplicate native"):
        stability([original, second])
    second["native"]["seed"] = 4
    with pytest.raises(ValueError, match="Conflicting"):
        stability([original, second])


def test_median_teacher_removes_single_solve_spikes_and_preserves_common_releases():
    from fit_e2_trajectory import median_teacher

    whole = torch.tensor([[[0.0, 0.0, 4.0, 0.0]]])
    a = torch.tensor([[[8.0, 0.0, 4.0, -3.0]]]) + 1
    b = torch.tensor([[[0.0, 9.0, 4.0, -2.0]]]) - 1
    examples = [("speech", 16, a, whole), ("speech", 20, b, whole)]
    offsets = {"speech": {"16": 1, "20": -1}}
    for _, width, base, target in median_teacher(examples, offsets):
        assert base is (a if width == 16 else b)
        torch.testing.assert_close(target, torch.tensor([[[0.0, 0.0, 4.0, -2.0]]]))
    with pytest.raises(ValueError, match="both streaming"):
        median_teacher(examples[:1], offsets)
    with pytest.raises(ValueError, match="unique"):
        median_teacher(examples * 2, offsets)


def test_sampling_mass_balances_script_position_and_eligible_variant():
    from weight_synthetic_pairs import distribution

    def row(family, position, take, eligible=True):
        return dict(
            family=family,
            index=position,
            provider=family,
            native=take,
            onset_eligible=eligible,
            requested_style="neutral",
            speaker="reader",
        )

    records = [row("a", 0, 1), row("a", 0, 2), row("a", 1, 1), row("b", 0, 1), row("b", 0, 2, False)]
    report = distribution(records, "onset")
    assert report["word_positions"] == 3 and report["families"] == 2
    assert [r["onset_weight"] for r in records] == [0.125, 0.125, 0.25, 0.5, 0]
    with pytest.raises(ValueError, match="Repeated word"):
        distribution(records + [records[0]], "onset")
    with pytest.raises(ValueError, match="No eligible"):
        distribution(records[-1:], "onset")


def test_cursor_labels_retain_skipped_tokens_and_long_dwell_without_changing_audio():
    from weight_synthetic_pairs import cursor_labels

    alignment = {"token_ids": [1, 2, 3, 4], "pre_step_cursors": [0, 0] + [2] * 20 + [3]}
    take = {"text_alignment": alignment, "latent_shape": [23, 5120], "latent_sha256": "immutable"}
    result = cursor_labels(take)
    assert result["emitted_frames_per_token"] == [2, 0, 20, 1]
    assert result["max_dwell"] == 20
    alignment["pre_step_cursors"][3] = 1
    with pytest.raises(ValueError, match="token and emitted"):
        cursor_labels(take)


def test_activity_screen_keeps_missing_endpoints_unknown(tmp_path):
    from weight_synthetic_pairs import endings

    pair = {"family": "one", "text": "Go.", "words": [{"index": 0, "native_span": None, "provider_span": None}]}
    for variant in ("native", "provider"):
        pair[variant] = {"file": "unused", "sha256": variant, "lexical_exact_both": False, "flow_temperature": 0.0}
    results, groups = endings(tmp_path, [pair, pair])
    assert len(results) == 2
    assert groups["provider"]["measured"] == 0 and groups["native-0"]["max_active_s"] is None


def test_opening_comparison_excludes_equal_scripts_and_incomplete_windows(tmp_path):
    from hashlib import sha256

    import soundfile
    from weight_synthetic_pairs import openings

    rows = []
    for i in range(3):
        entry = {"family": "first" if i < 2 else "second"}
        for kind in ("provider", "native"):
            path = tmp_path / f"{kind}-{i}.wav"
            signal = np.arange(2400, dtype=float) / 4800 + 0.01 * i + (0.1 if kind == "native" else 0.0)
            soundfile.write(path, signal, 24000)
            entry[kind] = {"file": path.name, "speaker": "voice", "sha256": sha256(path.read_bytes()).hexdigest()}
        rows.append(entry)
    clips, groups = openings(tmp_path, rows + [rows[0]])
    assert len(clips) == 6
    assert groups["provider-voice"][0]["different_text_pairs"] == 2
    assert groups["native-voice"][0]["median_correlation"] == pytest.approx(1, abs=1e-6)
    assert groups["native-voice"][1]["median_correlation"] is None
    path.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="Unverified"):
        openings(tmp_path, rows)
