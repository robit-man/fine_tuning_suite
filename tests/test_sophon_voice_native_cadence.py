from math import log
from pathlib import Path

import numpy as np


def test_cadence_retimes_only_aligned_words_and_gaps(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    from probe_native_cadence import frame_targets, segments

    def anchor(index, start, stop, confidence=1.):
        return {"word_index": index, "native": {
            "start_s": start * .02, "end_s": stop * .02, "posterior_mean": confidence,
        }}

    anchors = [anchor(0, 2, 12), anchor(1, 14, 24), anchor(2, 25, 28, .5), anchor(3, 30, 40)]
    spans, used = segments(anchors, 42)
    assert [kind for _, _, kind in spans] == ["stock", "word", "gap", "word", "stock", "word", "stock"]
    assert list(used) == [0, 1, 3]
    amounts = {"word": log(1.5), "gap": log(2.)}
    assert frame_targets(spans, amounts, 0.) == [2, 10, 2, 10, 6, 10, 2]
    assert frame_targets(spans, amounts, 1.) == [2, 15, 5, 15, 6, 15, 2]


def test_packet_cadence_preserves_pitch_and_never_reads_the_next_packet(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    from probe_native_cadence_pcm import RATE, packet_scale

    samples = np.rint(10000 * np.sin(2 * np.pi * 200 * np.arange(16000) / RATE)).astype("<i2")
    clock, target = [0, 8000, 16000], [0, 11200, 19200]
    np.testing.assert_array_equal(packet_scale(samples, clock, clock, clock), samples)
    stretched = packet_scale(samples, clock, clock, target)
    assert len(stretched) == target[-1]
    audible = np.abs(np.fft.rfft(stretched[:11200] * np.hanning(11200)))
    pitch = audible.argmax() * RATE / 11200
    assert abs(pitch - 200) < 3
    changed = samples.copy()
    changed[8000:] = 20000
    np.testing.assert_array_equal(packet_scale(changed, clock, clock, target)[:11200], stretched[:11200])
    np.testing.assert_array_equal(stretched[11200:], samples[8000:])


def test_word_interior_cadence_copies_every_protected_sample(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    from probe_native_cadence_pcm import HOP, RATE, scale_word_interiors

    samples = np.rint(10000 * np.sin(2 * np.pi * 180 * np.arange(28 * HOP) / RATE)).astype("<i2")
    spans = [(0, 2, "stock"), (2, 15, "word"), (15, 18, "gap"), (18, 26, "word"), (26, 28, "stock")]
    packets = [0, 7 * HOP, 17 * HOP, len(samples)]
    output, changes = scale_word_interiors(samples, packets, spans, [length * HOP for length in (2, 16, 3, 7, 2)])
    assert len(changes) == 2
    before, after = 0, 0
    for edit in changes:
        start, end = edit["source"]
        left, right = edit["output"]
        assert any(lo <= start < end <= hi for lo, hi in zip(packets, packets[1:]))
        np.testing.assert_array_equal(output[after:left], samples[before:start])
        assert output[left] == samples[start] and output[right - 1] == samples[end - 1]
        before, after = end, right
    np.testing.assert_array_equal(output[after:], samples[before:])
    zero, edits = scale_word_interiors(samples, packets, spans, [length * HOP for length in (2, 13, 3, 8, 2)])
    assert zero is samples and not edits


def test_pitch_period_splice_keeps_pitch_and_skips_aperiodic_audio(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    from probe_native_cadence_pcm import pitch_period_splice, RATE

    phase = 2 * np.pi * 200 * np.arange(2400) / RATE
    source = np.rint(12000 * np.sin(phase)).astype("<i2")
    for delta in (225, -225):
        output, match = pitch_period_splice(source, delta)
        assert abs(len(output) - len(source) - delta) <= 24
        assert match > .98
        np.testing.assert_array_equal(output[:240], source[:240])
        np.testing.assert_array_equal(output[-240:], source[-240:])
        assert abs(np.std(output) - np.std(source)) < 60
    noise = np.random.default_rng(42).integers(-12000, 12000, len(source), dtype=np.int16)
    assert pitch_period_splice(noise, 225) is None
    assert pitch_period_splice(source, 0) is None

    for direction in (-1, 1):
        amounts = []
        for request in range(50, 700, 50):
            result = pitch_period_splice(source, direction * request, ordered=True)
            amounts.append(direction * (len(result[0]) - len(source)) if result is not None else 0)
        assert all(left <= right for left, right in zip(amounts, amounts[1:]))
        assert amounts[-1] > amounts[0]
        calibrated = [pitch_period_splice(source, direction * request, ordered=True, peak_delta=direction * 1800)
                      for request in (600, 1200, 1800)]
        durations = [direction * (len(result[0]) - len(source)) for result in calibrated]
        assert 0 < durations[0] < durations[1] < durations[2] <= len(source) // 4


def test_cadence_response_requires_both_recognizers_to_preserve_words(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    from fit_native_cadence_response import ARMS, select

    row = {"script": "one"}
    for recognizer in ("ctc", "whisper"):
        speech = {}
        for arm in ARMS:
            result = {"reference": "the same phrase", "reference_words": 3,
                      "word_edits": int(arm == "strong" and recognizer == "ctc")}
            speech[arm] = result if recognizer == "ctc" else {
                "normalized": result, "baked_voice_cosine": .9,
            }
        errors = dict.fromkeys(ARMS, 1.) | {"half": .75, "strong": .25}
        row[recognizer] = {"speech": speech, "timing": [("word", {"error": errors}), ("gap", {"error": errors})]}
    selected, results = select([row])
    assert selected == "half"
    assert results["strong"]["retention"]["whisper"]["word_edits_delta"] == 0
    assert not results["strong"]["eligible"]


def test_cadence_clock_transport_uses_only_verified_pcm_boundaries(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    from audit_native_cadence_clocks import compare_interval, RATE, transport_endpoint

    edit = {"source": [2400, 4800], "output": [2400, 5280], "applied_delta_samples": 480}
    assert transport_endpoint(.1, [edit], RATE) == (.1, None)
    assert transport_endpoint(.15, [edit], RATE) == (None, "endpoint_inside_edit")
    mapped, reason = transport_endpoint(.2, [edit], RATE)
    assert reason is None and abs(mapped - .22) < 1e-12
    spans = {"stock": (.3, .4), "matched": (.3, .4), "local": (.32, .44),
             "human_neutral": (.3, .4), "human_directed": (.3, .4)}
    result = compare_interval("word", spans, [edit], RATE)
    assert result["category"] == "protected_interval"
    assert result["transported_error"] == 0 and result["recognized_error"] > 0
    assert abs(result["duration_difference_ms"] - 20) < 1e-10


def test_emitted_pause_features_stop_at_sample_and_decoder_packet_boundaries(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    from fit_emitted_pause_boundary import HOP, acoustic_features, packet_context

    pcm = np.zeros(40 * HOP, dtype=np.int16)
    pcm[21 * HOP:] = 6000
    ends, features = acoustic_features(pcm)
    packet_edges = [0, 20 * HOP, len(pcm)]
    later = packet_context(pcm, ends, packet_edges, features[:, 0])
    np.testing.assert_array_equal(acoustic_features(pcm[:20 * HOP])[1], features[ends <= 20 * HOP])
    assert np.isfinite(later[ends == 14 * HOP]).all()
    assert np.isnan(later[(ends > 14 * HOP) & (ends <= 20 * HOP)]).all()
    assert np.isfinite(later[ends == 21 * HOP]).all()
    pcm[20 * HOP:] = -2000
    changed = packet_context(pcm, ends, packet_edges, features[:, 0])
    np.testing.assert_array_equal(changed[ends <= 20 * HOP], later[ends <= 20 * HOP])


def test_emitted_pause_token_cues_use_one_neighbor_in_the_available_text(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    from native_pause_support import NATIVE_FEATURES, native_context

    class Tokenizer:
        def decode(self, ids, **kwargs):
            return {1: "Start", 2: " here", 3: " somewhere", 4: "."}[ids[0]]

    row = {
        "id": "one-packet",
        "text_alignment": {"token_ids": [1, 2, 3], "pre_step_cursors": [0]},
        "advance_dynamics": [[0, 0, 0., 0, 1, 1., 0, -4.]],
    }
    baseline = native_context(row, np.array([1200]), Tokenizer())
    np.testing.assert_array_equal(baseline[0, len(NATIVE_FEATURES):len(NATIVE_FEATURES) + 2], [0., 0.])
    row["text_alignment"]["token_ids"] = [1, 2, 4]
    np.testing.assert_array_equal(native_context(row, np.array([1200]), Tokenizer()), baseline)
    row["text_alignment"]["token_ids"] = [1, 4, 3]
    assert native_context(row, np.array([1200]), Tokenizer())[0, -2] == 1.


def test_qualification_selects_once_in_each_quiet_run(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    from qualify_native_pause_support import action_indices

    quiet = np.array([False, True, True, True, False, True, True])
    scores = np.array([-np.inf, .9, .1, 1., -np.inf, .2, .8])
    np.testing.assert_array_equal(action_indices(quiet, scores, .7), [1, 6])


def test_pause_trigger_never_reads_the_next_ready_packet(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    from fit_native_pause_interior import HOP, buffered_centers, centered_quiet, first_packet_groups, span_triggers

    ends = np.arange(1, 11) * HOP
    edges = np.array([0, 5 * HOP, 10 * HOP])
    packets = np.searchsorted(edges, ends, side="left")
    quiet = np.ones(10, dtype=bool)
    eligible = centered_quiet(quiet, ends, edges, width=3)
    np.testing.assert_array_equal(np.flatnonzero(eligible), [1, 2, 3, 6, 7, 8])
    groups = first_packet_groups(eligible, quiet, np.full(10, "line"), packets)
    np.testing.assert_array_equal(buffered_centers(groups, np.zeros(10))["midpoint"], [2])

    scores = np.zeros(10)
    scores[6:9] = 1.
    np.testing.assert_array_equal(span_triggers(scores, groups, .5)["any_frame"], [False])
    scores[[1, 3]] = 1.
    np.testing.assert_array_equal(span_triggers(scores, groups, .5)["any_frame"], [True])
    np.testing.assert_array_equal(span_triggers(scores, groups, .5)["two_adjacent_frames"], [False])
    scores[2] = 1.
    np.testing.assert_array_equal(span_triggers(scores, groups, .5)["two_adjacent_frames"], [True])


def test_supplemental_pause_training_keeps_primary_frame_denominators(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    import fit_native_pause_interior as interior

    monkeypatch.setattr(interior, "ACOUSTIC_PCA_RANK", 1)
    labels = np.array(["gap", "speech"] * 3)
    parents = np.array(["first", "first", "second", "second", "extra", "extra"])
    eligible = np.ones(6, dtype=bool)
    splits = [(np.array([2, 3, 4, 5]), np.array([0, 1])), (np.array([0, 1, 4, 5]), np.array([2, 3]))]
    vectors = np.arange(12, dtype=float).reshape(6, 2)
    result = interior.report_variant(vectors, vectors, labels, np.array([1, -1] * 3), parents,
                                     np.array([240, 480] * 3), eligible, eligible, splits,
                                     primary_count=4, supplemental_share=.25)
    assert result["eligible_sites"] == 2
    assert result["physical_centers"] == 2
    assert result["frame_at_trigger_threshold"]["categories"]["speech"]["frames"] == 2
    assert result["frame_at_trigger_threshold"]["categories"]["gap"]["frames"] == 2


def test_phone_teacher_uses_the_acoustic_receptive_field_center(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    from capture_native_pause_phones import convolution_clock
    from fit_native_pause_phone_student import PHONE_HORIZON, phone_statistics

    stride, field = convolution_clock([10, 3, 3, 3, 3, 2, 2], [5, 2, 2, 2, 2, 2, 2])
    assert (stride, field) == (320, 400)
    posterior = np.array([[.95, .05], [.20, .80], [.95, .05]])
    point = np.array([.030])
    summary = phone_statistics(posterior, point, 16000, stride, field, 0, [1])[0]
    np.testing.assert_allclose(summary[[0, 1, 3]], [.8, .8, .8])
    assert summary[4] == 1.
    assert np.isclose(summary[5], ((320 + (400 - 1) / 2) / 16000 - .030) / PHONE_HORIZON)


def test_phone_alignment_requires_a_blank_between_repeated_phones(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    from align_native_pause_phones import best_phone_path, word_boundaries

    blank = np.array([.03, .98, .03])
    phones = np.array([[.97, .97], [.02, .02], [.97, .97]])
    np.testing.assert_array_equal(best_phone_path(blank, phones, ("S", "S")), [1, 2, 3])
    assert best_phone_path(blank[[0, 2]], phones[[0, 2]], ("S", "S")) is None
    longer = best_phone_path(np.full(70, .01), np.eye(70) * .99, ("S", "T") * 35)
    np.testing.assert_array_equal(longer, np.arange(1, 140, 2))

    spans, receipt = word_boundaries(np.ones((3, 1)), "unknown", {}, {"0": "<pad>"}, 0, 320, 400, 16000)
    assert spans == []
    assert receipt == {"missing": ["unknown"], "status": "unmapped"}


def test_segment_pause_targets_require_two_clocks_at_the_same_boundary(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    from fit_native_segment_pause import observed_targets
    from prepare_native_segment_pause import boundary_positions

    boundaries = boundary_positions(("That was the last train. ", "The station is closing."))
    assert boundaries == [{"right_word": 5, "kind": "sentence", "segment_words": 5, "number": 0}]
    pair = {"neutral": "a", "directed": "b", "style": "sad", "script_sha256": "script",
            "speaker": "reader", "split": "train", "boundaries": boundaries}

    def clock(gap):
        return {4: {"end_s": 1.}, 5: {"start_s": 1. + gap}}

    observations = {"a": {"ctc": clock(.1), "whisper": clock(.12)}, "b": {"ctc": clock(.3), "whisper": {}}}
    kept, missed = observed_targets({"pairs": [pair]}, observations)
    assert kept == []
    assert missed[0]["available_clocks"] == ["ctc"]
    observations["b"]["whisper"] = clock(.36)
    kept, missed = observed_targets({"pairs": [pair]}, observations)
    assert missed == []
    assert np.isclose(kept[0]["target"]["ctc"]["delta_s"], .2)
    assert np.isclose(kept[0]["target"]["whisper"]["delta_s"], .24)


def test_robust_pacing_keeps_offsets_inside_the_editable_gap(monkeypatch):
    import pytest

    scripts_path = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts_path))
    from fit_native_segment_pause import fit_worst_clock
    from training_suite.sophon_segment_pacing import STOCK_GAP_S, context_offset

    features = {"style": "whisper", "boundary_kind": "sentence", "prior_segment_words": 3.}
    rows = [{"features": features, "script_sha256": str(index),
             "target": {"ctc": {"delta_s": -.22}, "whisper": {"delta_s": -.33}}} for index in range(4)]
    model = fit_worst_clock(rows)
    assert context_offset(features, model) == pytest.approx(-STOCK_GAP_S)


def test_matched_boundary_intake_keeps_misses_and_disjoint_readers(tmp_path, monkeypatch):
    from argparse import Namespace
    from hashlib import sha256
    import json
    import wave

    import numpy as np
    import pytest

    scripts_path = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts_path))
    from prepare_matched_boundary_reads import prepare

    def sealed(name, data):
        path = tmp_path / name
        content = json.dumps(data).encode()
        path.write_bytes(content)
        return path, sha256(content).hexdigest()

    registration, pin = sealed("registration.json", {
        "scope": "Input validation fixture", "prior_readers": [], "excluded_audio_sha256": [], "server_sha256": "fixture",
        "cases": [
            {"id": "training", "style": "whisper", "split": "train", "text": "A training line.",
             "script_sha256": "training", "boundaries": [{"number": 0}, {"number": 1}]},
            {"id": "optimizer", "style": "whisper", "split": "dev", "text": "An optimizer line.",
             "script_sha256": "optimizer", "boundaries": [{"number": 0}, {"number": 1}]},
        ],
    })
    recordings = []
    for index, (case, reader, take) in enumerate((
        ("training", "speaker-a", "neutral"), ("training", "speaker-a", "directed"),
        ("optimizer", "speaker-b", "neutral"),
    )):
        path = tmp_path / f"waveform-{index}.wav"
        with wave.open(str(path), "wb") as stream:
            stream.setparams((1, 2, 24000, 0, "NONE", "PCM"))
            stream.writeframes(np.full(72000, 100 * (index + 1), dtype="<i2").tobytes())
        recordings.append({"case": case, "reader": reader, "take": take, "path": path.name,
                           "sha256": sha256(path.read_bytes()).hexdigest()})
    capture, capture_pin = sealed("recordings.json", {"registration_sha256": pin, "recordings": recordings})
    args = Namespace(registration=registration, registration_sha256=pin, capture=capture,
                     capture_sha256=capture_pin, out=tmp_path / "prepared")
    prepare(args)
    corpus = json.loads((args.out / "manifest.json").read_bytes())
    assert corpus["candidate_boundaries_by_split"] == {"train": 2}
    assert corpus["scripts_without_complete_pair"] == ["optimizer"]
    assert corpus["omissions"] == [{"case": "optimizer", "reader": "speaker-b", "missing_or_invalid_takes": ["directed"]}]
    assert {row["source_sha256"] for row in corpus["review"]} == {row["sha256"] for row in recordings[:2]}

    recordings[-1]["reader"] = "speaker-a"
    args.capture, args.capture_sha256 = sealed("invalid.json", {"registration_sha256": pin, "recordings": recordings})
    args.out = tmp_path / "rejected"
    with pytest.raises(ValueError, match="cannot span the training and optimizer groups"):
        prepare(args)
    assert not args.out.exists()


def test_segment_pause_render_changes_only_confirmed_gap_samples(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    from render_native_segment_pause import joined_pcm, verify_join
    import pytest

    parts = [bytes([1, 3, 0, 10]), bytes([2, 4]), bytes([248, 255])]
    original = joined_pcm(parts, [2, 1])
    longer = joined_pcm(parts, [4, 1])
    assert len(longer) - len(original) == 4
    verify_join(original, parts, [2, 1])
    verify_join(longer, parts, [4, 1])
    with pytest.raises(ValueError, match="voiced source segment"):
        verify_join(bytes([1, 255]) + longer[2:], parts, [4, 1])


def test_acoustic_pause_features_follow_the_emitted_frame_clock(monkeypatch, tmp_path):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    from audit_opening_breath import digest
    from native_pause_support import projected_acoustic_context
    from safetensors.numpy import save_file

    frames = np.array([[1., 3.], [4., 8.], [9., 12.]], dtype=np.float32)
    path = tmp_path / "position.safetensors"
    save_file({"frames": frames}, str(path))
    stock = {
        "id": "position", "latent_sha256": digest(path), "latent_shape": [3, 2], "replay_samples": 11520,
        "text_alignment": {"pre_step_cursors": [0, 1, 2]},
        "advance_dynamics": [[0, 0, 0., 0, 1, 1., 0, -4.],
                             [1, 1, 1., 0, 2, 2., 0, -4.],
                             [2, 2, 2., 0, 3, 3., 0, -4.]],
    }
    current, previous = projected_acoustic_context(stock, np.array([3840, 3841]), tmp_path, np.eye(2))
    np.testing.assert_array_equal(current, frames[:2])
    np.testing.assert_array_equal(previous, [[0., 0.], [1., 3.]])


def test_fractional_training_clock_retains_subtoken_progress(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    from audit_native_training_clock import fractional_clock

    row = {"id": "native-reference", "text_alignment": {"pre_step_cursors": [0, 0, 1]},
           "advance_dynamics": [[0, 0, 0., 0, 0, .81, 1, -4.], [1, 0, .81, 1, 1, 1.27, 0, -4.],
                                [2, 1, 1.27, 0, 1, 1.82, 1, -4.], [3, 1, 1.82, 1, 1, 1.92, 2, 3.]]}
    np.testing.assert_array_equal(fractional_clock(row), [0., .81, 1.27, 1.82])


def test_pause_gate_reads_previous_emitted_frame_and_protects_terminal_token():
    from types import SimpleNamespace

    import torch

    from training_suite.training.sophon_voice.pause_advance import (
        CLOCK_FEATURES, PREVIOUS_FRAME_RANK, PROJECTION_SEED, TOKEN_FEATURES,
        PreviousFramePauseGate, previous_frame_projection,
    )

    names = [*TOKEN_FEATURES, *CLOCK_FEATURES, *(f"previous_frame_{n:02d}" for n in range(PREVIOUS_FRAME_RANK))]
    fit = {"previous_frame_projection": {"rank": PREVIOUS_FRAME_RANK, "seed": PROJECTION_SEED},
           "models": {"previous_frame": {"features": names, "coefficients": [float(name == "previous_frame_00") for name in names],
                                         "threshold": .5, "intercept": -1.}}}
    previous = torch.as_tensor(previous_frame_projection(8)[:, 0].copy())[None] * 100
    state = SimpleNamespace(pos=torch.tensor([0]), cur=torch.tensor([0]), n=torch.tensor([3]), fprev=previous, Smax=8)
    tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens: " word")
    gate = PreviousFramePauseGate(state, fit, tokenizer)
    gate.load_tokens([0, 1, 2])
    assert not gate().item()
    state.pos.fill_(1)
    assert gate().item()
    state.cur.fill_(2)
    assert not gate().item()


def test_pause_progress_scaling_changes_expected_advance_even_at_high_confidence():
    import torch

    from training_suite.training.sophon_voice.advance import expected_advance
    from training_suite.training.sophon_voice.pause_advance import scale_pause_progress

    logits = torch.tensor([[-8., 5., -8.], [-8., 5., -8.]])
    levels = torch.tensor([0., log(.7)])
    modified = scale_pause_progress(logits, levels)
    torch.testing.assert_close(modified[0], logits[0], atol=0, rtol=0)
    torch.testing.assert_close(expected_advance(modified), expected_advance(logits) * levels.exp())


def test_pause_gate_uses_frozen_context_and_protection_threshold():
    from types import SimpleNamespace

    import torch

    from training_suite.training.sophon_voice.pause_advance import (
        CLOCK_FEATURES, PREVIOUS_FRAME_RANK, PROJECTION_SEED, TOKEN_FEATURES, PreviousFramePauseGate,
    )

    features = [*TOKEN_FEATURES, *CLOCK_FEATURES, *(f"previous_frame_{n:02d}" for n in range(PREVIOUS_FRAME_RANK)),
                *(f"{side}_{field}" for side in ("left", "right") for field in TOKEN_FEATURES)]
    fit = {"selected_on_training_folds": "text_context",
           "previous_frame_projection": {"rank": PREVIOUS_FRAME_RANK, "seed": PROJECTION_SEED},
           "models": {"text_context": {"features": features,
                                       "coefficients": [4. if name == "right_punctuation" else 0. for name in features],
                                       "threshold": .3, "protected_threshold": .9, "intercept": 0.}}}
    state = SimpleNamespace(pos=torch.tensor([0]), cur=torch.tensor([0]), n=torch.tensor([3]),
                            fprev=torch.zeros((1, 8)), Smax=8)
    tokenizer = SimpleNamespace(decode=lambda ids, skip_special_tokens: (" word", ",", "other")[ids[0]])
    gate = PreviousFramePauseGate(state, fit, tokenizer)
    gate.load_tokens([0, 1, 2])
    assert gate().item()
    state.pos.fill_(1)
    state.cur.fill_(1)
    assert not gate().item()


def test_native_advance_tilt_keeps_zero_exact_and_bounds_the_control():
    import torch

    from training_suite.training.sophon_voice.advance import MAX_TILT, controls_digest, tilt_logits

    hidden = torch.tensor([[.1, -.5], [.7, .9]], dtype=torch.bfloat16)
    logits = torch.tensor([[.2, -.5, 2., -1.], [0., .6, 1., -2.]], dtype=torch.bfloat16)
    coeff = torch.zeros(3)
    torch.testing.assert_close(tilt_logits(hidden, logits, coeff), logits.float(), rtol=0, atol=0)
    coeff[-1] = 100.
    expected = logits.float() + MAX_TILT * torch.arange(4)
    torch.testing.assert_close(tilt_logits(hidden, logits, coeff), expected, rtol=0, atol=0)
    assert controls_digest({"b": coeff, "a": -coeff}) == controls_digest({"a": -coeff, "b": coeff})
    assert controls_digest({"b": coeff, "a": -coeff}) != controls_digest({"a": coeff, "b": -coeff})


def test_advance_cadence_fades_before_the_terminal_lookahead():
    import torch

    from training_suite.training.sophon_voice.advance import terminal_advance_scale, tilt_logits

    cursor = torch.tensor([3, 4, 5, 6, 8, 9, 10])
    scale = terminal_advance_scale(cursor, torch.tensor(11), 3)
    torch.testing.assert_close(scale, torch.tensor([1., 1., 2. / 3, 1. / 3, 0., 0., 0.]))
    torch.testing.assert_close(terminal_advance_scale(cursor, torch.tensor(1_000_011), 3), torch.ones(7))
    previous = torch.zeros((7, 4))
    result = tilt_logits(torch.ones((7, 2)), previous, torch.tensor([0., 0., .45]), scale=scale)
    torch.testing.assert_close(result[-3:], previous[-3:], rtol=0, atol=0)
    assert result[:4, -1].min() > 0


def test_terminal_phase_restoration_stays_within_the_current_token():
    import torch

    from training_suite.training.sophon_voice.advance import terminal_fractional_progress

    progress = torch.tensor([9.1167, 9.55, 5.2, 12.0])
    cursor = torch.tensor([9, 9, 5, 12])
    result = terminal_fractional_progress(progress, cursor, torch.tensor([-.2318, -.7, -.1, .25]),
                                          torch.tensor([0., 0., .4, 0.]))
    torch.testing.assert_close(result, torch.tensor([9.3485, 9.55, 5.2, 12.0]))


def test_native_cursor_target_preserves_zero_and_changes_in_requested_direction(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "experiments/sophon-voice"
    monkeypatch.syspath_prepend(str(scripts))
    from fit_native_cadence_advance import retimed_native_cursor

    native = [0, 0, 1, 2, 2, 3, 4]
    anchor = {"word_index": 0, "native": {"start_s": .16, "end_s": .64, "posterior_mean": .99}}
    case = {"anchors": [anchor], "amounts": {}}
    np.testing.assert_array_equal(retimed_native_cursor(native, case), native[1:])
    case["amounts"]["word"] = log(1.5)
    slower = retimed_native_cursor(native, case)
    assert slower[0] == native[1]
    assert np.all(np.diff(slower) >= 0) and slower[2] < native[3]
    case["amounts"]["word"] = log(.75)
    faster = retimed_native_cursor(native, case)
    assert faster[3] > native[4] and faster[-1] == native[-1]
