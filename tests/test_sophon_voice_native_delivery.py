from collections import defaultdict
from concurrent.futures import Future
import csv
import json
from pathlib import Path
import re
import sys
from threading import Thread, current_thread
from types import SimpleNamespace
import wave

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("soundfile")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
from audit_opening_breath import digest
from audit_phrase_lexical_crosscheck import edit_views
from capture_point_cue_rehearsal import insert_cue
from fit_point_cue_detector import alarm_cutoff, features
from observe_prism_fit_remaining import forecast, remaining_times, validation_reference_seconds
from phrase_group_gradients import verify_registration
from propose_contextual_cue_boundaries import acoustic_window, protected_gap
from review_point_cue_boundaries import adjudicate, controls
from score_native_delivery import SETTINGS, capture_rows, measure_contrast
from score_phosphor_directed import opening_description
from score_point_cue_rehearsal import boundary_interval
from voice_parity_review import preference, prepare, register, score


def test_fixed_decoder_preserves_gain_and_stitches_native_packet_prefixes():
    torch = pytest.importorskip("torch")
    from fit_fixed_effort_decoder import BANDS, KNOTS, transform
    from render_fixed_effort_decoder import packet_control

    stock = torch.randn(BANDS, 7, generator=torch.Generator().manual_seed(7))
    weights = {"center": torch.zeros(KNOTS), "scale": torch.ones(KNOTS), "activity_floor": torch.tensor(-4.),
               "coefficients": torch.vstack((torch.linspace(-.3, .3, KNOTS), .1 * torch.eye(KNOTS)))}
    expected = transform(stock, weights, 1.5)
    assert transform(stock, weights, 0.) is stock
    assert not torch.equal(expected, stock)
    torch.testing.assert_close((expected * 2).logsumexp(0), (stock * 2).logsumexp(0), atol=1e-6, rtol=1e-6)
    silence = torch.full_like(stock, -10.)
    assert torch.equal(transform(silence, weights, 1.5), silence)

    output = SimpleNamespace(mel_cum=stock[None, :, :3])

    def original(hift, windows):
        return windows[0][0].mel_cum.clone()

    assert packet_control(original, 0., weights) is original
    wrapped = packet_control(original, 1.5, weights)
    torch.testing.assert_close(wrapped(None, [(output, 0, False)]), expected[None, :, :3])
    assert output.mel_cum.shape[-1] == 3
    output.mel_cum = stock[None]
    torch.testing.assert_close(wrapped(None, [(output, 2, True)]), expected[None])
    assert torch.equal(output.mel_cum[0], stock)


def test_affect_character_alignment_pairs_nonuniform_word_timing():
    torch = pytest.importorskip("torch")
    from fit_character_aligned_affect import matched_word_clocks, paired_targets

    span = {"word": "at", "start_s": .02, "end_s": .38, "posterior_mean": .98}

    def clock(first, second, glyph="T"):
        return {"word_spans": [span], "character_spans": [
            {"character": "A", "start_s": first - .01, "end_s": first + .01, "posterior_peak": .99},
            {"character": glyph, "start_s": second - .01, "end_s": second + .01, "posterior_peak": .99},
        ]}

    clocks = [clock(.10, .26), clock(.10, .26), clock(.20, .30)]
    anchors = matched_word_clocks("at", [span] * 3, clocks)
    np.testing.assert_allclose(anchors[2], [.02, .20, .30, .38])
    signal = torch.linspace(0., 1., 80)[:, None] * torch.arange(20)
    native, targets, count = paired_targets(signal, signal, signal, ["at"], clocks)
    assert count == 1 and native.shape[-1] == targets["anchored"].shape[0]
    assert targets["anchored"].abs().max() > 0
    assert torch.count_nonzero(targets["relative"]) == 0
    invalid = [*clocks[:2], clock(.20, .30, "S")]
    assert matched_word_clocks("at", [span] * 3, invalid) is None


def test_affect_spectral_envelope_preserves_only_broad_modes():
    torch = pytest.importorskip("torch")
    from fit_character_aligned_affect import KNOTS, smooth_envelope

    position = (torch.arange(KNOTS, dtype=torch.float64) + .5) * (torch.pi / KNOTS)
    broad = position.cos() + (2 * position).cos()
    fine = (7 * position).cos()
    projected = smooth_envelope(torch.stack((broad + fine + 1., fine)))
    torch.testing.assert_close(projected[0], broad)
    torch.testing.assert_close(projected[1], torch.zeros_like(fine))


def test_fixed_decoder_optimizer_opens_only_the_pinned_protected_fit(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import evaluate_fixed_effort_optimizer as optimizer

    def record(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        return {"path": str(path), "sha256": digest(path)}

    checkpoint = tmp_path / "control.safetensors"
    checkpoint.write_bytes(b"registered control")
    protection = Path(optimizer.__file__).with_name("protect_native_affect_phones.py")
    fit = {"selection": optimizer.SELECTION, "checkpoint_sha256": digest(checkpoint)}
    reservation = record("reservation.json", {"revision": "test"})

    def access_receipt():
        search = record("search.json", fit)
        metadata = record("metadata.json", {"search": search, "reservation": reservation, "cases": 1, "readers": ["a"],
                                           "parent": record("parent.json", {"styles": ["anger"]}),
                                           "registry": record("registry.json", {}), "independent": record("independent.json", {})})
        decision = record("decision.json", {"search_sha256": search["sha256"], "updated_styles": ["anger"]})
        receipt = record("access.json", {"metadata": metadata, "reservation": reservation, "fitting_decision": decision,
                                         "optimizer_audio_opened": False, "cases": 1, "readers": ["a"], "styles": ["anger"],
                                         "decoder_checkpoint": {"path": str(checkpoint), "sha256": fit["checkpoint_sha256"]}})
        return Path(receipt["path"]), receipt["sha256"]

    monkeypatch.setattr(optimizer, "checked_inventory", lambda *args: {"script": {"speaker": "a"}})
    root = tmp_path / "audio"
    access, pin = access_receipt()
    with pytest.raises(ValueError, match="excitation-protected"):
        optimizer.acquire(SimpleNamespace(root=root, access=access, access_sha256=pin))
    assert not root.exists()

    fit["phonetic_protection_sha256"] = digest(protection)
    access, pin = access_receipt()
    assert optimizer.authorization(access, pin)[2] == {"script": {"speaker": "a"}}
    checkpoint.write_bytes(b"changed control")
    with pytest.raises(ValueError, match="excitation-protected"):
        optimizer.acquire(SimpleNamespace(root=root, access=access, access_sha256=pin))
    assert not root.exists()


def test_affect_timing_requires_improvement_on_both_omitted_reader_clocks():
    from fit_affect_word_timing import evaluate

    rows = [{"actor": actor, "script_sha256": f"text-{actor}", "ratios": {"ctc": .16, "whisper": .18}}
            for actor in ("a", "b", "c", "d")]
    actors = {row["actor"] for row in rows}
    passing = evaluate(rows, actors)
    assert passing["fit_passed"]
    assert passing["graded_duration_ratios"]["0"] == 1.
    assert passing["graded_duration_ratios"]["150"] > passing["graded_duration_ratios"]["100"] > 1.
    rows[-1]["ratios"]["whisper"] = -.18
    failing = evaluate(rows, actors)
    assert not failing["fit_passed"]
    assert failing["graded_duration_ratios"] is None


def test_native_cadence_warp_keeps_emitted_prefix_and_protected_clock():
    torch = pytest.importorskip("torch")
    from render_native_cadence_mask import warp

    mel = torch.arange(24., dtype=torch.float32).reshape(1, 2, 12)
    weights = np.array([0., 0., 1., 1., .5, .5, 0., 0., 1., .5, 0., 0.])
    final, edges = warp(mel, weights, 1.28, True)
    before, previous_edges = warp(mel[..., :6], weights[:6], 1.28, False)
    assert final.shape[-1] == round(edges[-1])
    np.testing.assert_array_equal(previous_edges, edges[:7])
    torch.testing.assert_close(before, final[..., :before.shape[-1]], atol=0., rtol=0.)
    np.testing.assert_allclose(np.diff(edges)[weights == 0.], 1.)
    neutral, stock_edges = warp(mel, weights, 1., True)
    assert neutral is mel
    np.testing.assert_array_equal(stock_edges, np.arange(13))


def test_cadence_warp_preserves_transition_frames_and_the_same_output_clock():
    torch = pytest.importorskip("torch")
    from render_native_cadence_mask import warp

    mel = torch.tensor([[[0., 0., 10., 12., 14., 14.]]])
    weights = np.ones(6)
    transitions = np.array([False, False, True, False, False, False])
    protected, edges = warp(mel, weights, 1.5, True, transitions=transitions)
    baseline, original_edges = warp(mel, weights, 1.5, True)
    np.testing.assert_array_equal(edges, original_edges)
    assert 0 < baseline[0, 0, 2] < 10 and 0 < baseline[0, 0, 3] < 10
    assert protected[0, 0, 2:4].tolist() == [0., 10.]
    torch.testing.assert_close(protected[..., 4:], baseline[..., 4:])
    prefix, _ = warp(mel[..., :4], weights[:4], 1.5, False, transitions=transitions[:4])
    torch.testing.assert_close(protected[..., :prefix.shape[-1]], prefix, atol=0., rtol=0.)
    zero, _ = warp(mel, weights, 1., True, transitions=transitions)
    assert zero is mel


def test_cadence_transition_predictions_are_stable_when_new_mel_frames_arrive():
    pytest.importorskip("sklearn")
    from fit_native_cadence_transitions import adjacent_features, transition_mask

    rng = np.random.default_rng(23)
    mel = rng.normal(size=(80, 19))
    width = adjacent_features(mel).shape[1]
    profile = {"center": [0.] * width, "scale": [1.] * width, "coefficients": rng.normal(size=width), "intercept": 0.}
    result = transition_mask(mel, profile)
    assert not result[0] and result.any()
    for length in (1, 2, 8, 17):
        np.testing.assert_array_equal(transition_mask(mel[:, :length], profile), result[:length])


def test_cadence_interval_fit_accounts_for_partial_frames_and_sustained_quiet():
    pytest.importorskip("scipy")
    from fit_native_cadence_intervals import interval_weights, quiet_gap_intervals

    contributions = interval_weights([(.01, .05), (.06, .08), (-.01, .021)], 3)
    np.testing.assert_allclose(contributions, [[.01, .02, .01], [0., 0., 0.], [.02, .001, 0.]])
    np.testing.assert_allclose(contributions @ np.array([.25, .5, 1.]), [.0225, 0., .0055])

    sample_ends = np.arange(1, 10) * 240
    quiet = np.array([True, True, True, True, False, True, False, True, True])
    result = quiet_gap_intervals([(.01, .07), (.07, .09)], sample_ends, quiet)
    np.testing.assert_allclose(result, [[.01, .04]])


def test_cadence_pcm_reference_keeps_zero_exact_and_preserves_a_sustained_pitch():
    pytest.importorskip("scipy")
    from render_native_cadence_pcm_reference import HOP, retime_pcm

    frames = 30
    frequency = 200.
    time = np.arange(frames * HOP) / 24000.
    pcm = np.rint(7000. * np.sin(2. * np.pi * frequency * time)).astype(np.int16)
    edges = np.arange(frames + 1) * HOP
    assert retime_pcm(pcm, edges, edges, len(pcm)) is pcm

    warped_edges = edges.astype(np.float64)
    warped_edges[10:21] += np.linspace(0., 4. * HOP, 11)
    warped_edges[21:] += 4 * HOP
    result = retime_pcm(pcm, edges, warped_edges, 34 * HOP)
    assert result.shape == (34 * HOP,) and result.dtype == np.int16
    body = result[4 * HOP:-4 * HOP].astype(np.float64)
    spectrum = abs(np.fft.rfft(body * np.hanning(len(body))))
    dominant = np.fft.rfftfreq(len(body), 1 / 24000.)[np.argmax(spectrum)]
    assert abs(dominant - frequency) < 3.


def test_affect_pitch_uses_the_same_voiced_words_on_both_readings():
    pytest.importorskip("torch")
    from fit_human_affect_pitch import contrasts

    neutral = {0: np.array([80., 81., 82.]), 1: np.array([84., 85., 86.]), 2: np.full(30, 100.)}
    directed = {0: np.array([81., 82., 83.]), 1: np.array([85., 86., 87.]), 3: np.full(30, 50.)}
    result = contrasts(neutral, directed)
    assert result == {"matched_voiced_words": 2, "neutral_frames": 6, "directed_frames": 6,
                      "pitch_center_delta_st": 1., "pitch_range_log_ratio": 0.}


def test_robust_affect_pitch_respects_the_low_range_reader():
    pytest.importorskip("scipy")
    from fit_robust_affect_pitch import robust_target

    small = np.array([1., 1., 1.])
    wide = np.array([8., 9., 10.])
    amount = robust_target([small, wide])
    assert 1. < amount < 2.
    assert robust_target([small, -small]) == 0.


def test_affect_level_targets_are_invariant_to_recording_gain():
    pytest.importorskip("scipy")
    from fit_human_affect_dynamics import contrasts

    a = {0: (-24., 7.), 1: (-22., 8.), 2: (-20., 9.)}
    b = {0: (-24., 8.), 1: (-20., 9.), 2: (-16., 10.)}
    expected = contrasts(a, b)
    shifted = contrasts({key: (level + 9., spread) for key, (level, spread) in a.items()},
                        {key: (level - 6., spread) for key, (level, spread) in b.items()})
    assert shifted["matched_word_dynamics"] == expected["matched_word_dynamics"]
    assert shifted["neutral_level_ranges_db"] == pytest.approx(expected["neutral_level_ranges_db"])
    for axis in expected["neutral_level_ranges_db"]:
        assert shifted[axis] == pytest.approx(expected[axis])
    assert expected["word_to_word_level_log_ratio"] > 0.
    assert expected["within_word_level_log_ratio"] > 0.


def test_voiced_cadence_preserves_its_boundaries_when_the_duration_budget_overflows():
    pytest.importorskip("scipy")
    from audit_cadence_voiced_interiors import verify_copy
    from render_cadence_voiced_interiors import HOP, distribute, extend_interiors, voiced_interiors

    silence = np.zeros(8 * HOP, dtype=np.int16)
    pulse = np.rint(5000. * np.sin(2. * np.pi * np.arange(30 * HOP) / 120.)).astype(np.int16)
    stock = np.concatenate((silence, pulse, silence))
    regions = voiced_interiors(stock)
    assert len(regions) == 1
    start, end = regions[0]
    assert len(silence) < start < end < len(silence) + len(pulse)
    weights = np.ones(len(stock))
    assert distribute(regions, weights, HOP).tolist() == [HOP]
    added = distribute(regions, weights, len(stock))
    assert added.tolist() == [(end - start) // 2]
    retimed, edits = extend_interiors(stock, regions, added)
    assert verify_copy(stock, retimed, edits) == len(stock) - (end - start)
    assert len(retimed) == len(stock) + added[0]
    assert retimed[start] == stock[start]
    assert retimed[end + added[0] - 1] == stock[end - 1]
    retimed[1] = 1
    with pytest.raises(ValueError, match="outside an admitted voiced region"):
        verify_copy(stock, retimed, edits)


def test_stationary_cadence_excludes_every_protected_frame_from_eligible_regions():
    pytest.importorskip("scipy")
    from fit_cadence_stationary_support import MEL_HOP, masked_regions

    frames = 18
    active = np.ones(frames, dtype=bool)
    permit = active.copy()
    permit[7:9] = False
    row = {"baseline": [(5 * MEL_HOP, 12 * MEL_HOP)], "active": active,
           "change": np.zeros(frames), "weights": np.ones(frames * MEL_HOP)}
    assert masked_regions(row, permit) == [(MEL_HOP, 7 * MEL_HOP), (9 * MEL_HOP, 17 * MEL_HOP)]


def test_word_audit_reuses_only_identical_recognition_inputs():
    from deduplicate_playback_word_audit import group_cases, reproduce_rows

    original = {"id": "stock", "file": "stock.wav", "language": "en", "text": "Same words.",
                "waveform_sha256": "a", "samples": 24000, "max_arrival_gap_ms": 4.}
    alias = {**original, "id": "neutral", "file": "neutral.wav"}
    variant = {**alias, "id": "different-reference", "text": "Other words."}
    cases = [alias, original, variant]
    reps, aliases = group_cases(cases)
    assert [row["id"] for row in reps] == [alias["id"], variant["id"]]
    full = reproduce_rows(cases, {"rows": [{"id": row["id"], "input_sha256": "a", "words": [row["text"]]}
                                            for row in reps]}, aliases)
    assert [row["id"] for row in full] == [row["id"] for row in cases]
    assert full[0]["words"] == full[1]["words"]
    assert full[1]["words"] != full[2]["words"]


def test_pitch_clock_measures_expansion_without_changing_sample_support():
    from audit_affect_pitch_clock import compare_pitch

    original = np.linspace(48., 56., 81)
    shifted = 52. + (original - 52.) * 1.25 + .4
    voiced = np.ones(len(original), dtype=bool)
    result = compare_pitch((original, voiced), (shifted, voiced), [(0., 1.)])
    assert result["shared"]["frames"] == 81
    assert result["steady"]["frames"] == 79
    assert result["shared"]["log_range_ratio"] == pytest.approx(np.log(1.25))
    assert result["steady"]["range_slope"] == pytest.approx(.25)
    assert result["steady"]["median_shift_st"] == pytest.approx(.4)


def test_pcm_pitch_prototype_moves_fundamental_at_fixed_sample_count():
    pytest.importorskip("scipy")
    from probe_pcm_affect_pitch import FADE_SAMPLES, RATE, resynthesize_region

    signal = np.rint(6000 * np.cos(2 * np.pi * 160 * np.arange(RATE) / RATE)).astype(np.int16)
    original, target = np.full(RATE, 160.), np.full(RATE, 176.)
    shifted = resynthesize_region(signal, original, target)
    assert shifted.shape == signal.shape
    assert shifted[[0, -1]].tolist() == signal[[0, -1]].tolist()
    assert resynthesize_region(signal, original, original) is signal
    stable = shifted[2 * FADE_SAMPLES:-2 * FADE_SAMPLES]
    hz = np.fft.rfftfreq(len(stable), 1 / RATE)
    spectrum = np.abs(np.fft.rfft(stable * np.hanning(len(stable))))
    assert hz[np.argmax(spectrum)] == pytest.approx(176., abs=2.)


def test_contextual_dynamics_fits_a_monotone_neutral_range_curve():
    pytest.importorskip("scipy")
    from fit_affect_dynamics_context import model, predict

    axis = "within_word_level_log_ratio"
    ranges = [("a", 2.), ("a", 5.), ("b", 3.), ("b", 8.)]
    rows = [{"actor": actor, axis: .6 - .45 * np.log(value), "neutral_level_ranges_db": {axis: value}}
            for actor, value in ranges]
    fitted = model(rows, axis)
    assert -.5 < fitted["slope"] < -.4
    np.testing.assert_allclose(predict(rows, axis, fitted), [row[axis] for row in rows], atol=1e-7)


def test_level_dynamics_preserves_zero_and_uses_only_completed_audio_blocks():
    from replay_affect_dynamics import HOP, level_gain

    blocks = np.repeat(np.tile([2000, 4500, 9500, 6500], 8), HOP).astype(np.int16)
    profile = {"neutral_center_log_db": np.log(8.), "offset": .2, "slope": -.4, "max_target_magnitude": .45}
    zero, limited = level_gain(blocks, profile, 0.)
    assert zero is blocks and limited == 0
    full, _ = level_gain(blocks, profile, 1.5)
    cut = 13 * HOP + 17
    short, _ = level_gain(blocks[:cut], profile, 1.5)
    assert full.dtype == np.int16 and full.shape == blocks.shape and not np.array_equal(full, blocks)
    np.testing.assert_equal(short, full[:cut])


def test_native_affect_range_protects_unvoiced_frames_and_reuses_ready_pitch():
    torch = pytest.importorskip("torch")
    from native_affect_pitch_range import PitchRangeState, pitch_range_vocoder

    pitch = torch.tensor([0., 100., 130., 150., 40., 100., 170.], dtype=torch.float64)
    profile = PitchRangeState(np.log(1.15), 65.)
    first = profile.shift(pitch[:4], 0)
    later = profile.shift(pitch[2:], 2)
    contiguous = PitchRangeState(np.log(1.15), 65.).shift(pitch, 0)
    torch.testing.assert_close(first, contiguous[:4])
    torch.testing.assert_close(later, contiguous[2:])
    assert contiguous[0] == 0. and contiguous[4] == 40.
    assert contiguous[1] == 100. and contiguous[-1] > pitch[-1]
    original = lambda *args: None
    assert pitch_range_vocoder(original, 0., None) is original


def test_voiced_affect_preserves_neutral_excitation_and_transition_frames():
    torch = pytest.importorskip("torch")
    from fit_fixed_effort_decoder import BANDS, KNOTS
    from protect_native_affect_phones import protected_packet_control, voiced_interiors

    stock = torch.zeros(1, BANDS, 9)
    pitch = torch.tensor([[0., 120., 122., 124., 125., 127., 128., 0., 0.]])
    allowed = voiced_interiors(pitch, stock.shape[-1], 50.)
    assert allowed.nonzero().tolist() == [[0, 3], [0, 4]]
    weights = {"center": torch.zeros(KNOTS), "scale": torch.ones(KNOTS), "activity_floor": torch.tensor(-3.),
               "coefficients": torch.vstack((torch.linspace(-.3, .3, KNOTS), torch.zeros(KNOTS, KNOTS)))}

    class Pitch(torch.nn.Module):
        def forward(self, mel, finalize):
            return pitch + (mel[:, 0] - stock[:, 0]) * 10

    predictor = Pitch()
    hift = SimpleNamespace(f0_predictor=predictor, m_source=SimpleNamespace(l_sin_gen=SimpleNamespace(voiced_threshold=50.)))
    hift.inference = lambda speech_feat, finalize: (speech_feat, predictor(speech_feat, finalize))

    def native(vocoder, windows):
        return vocoder.inference(speech_feat=stock, finalize=True)

    assert protected_packet_control(native, 0., weights) is native
    controlled, observed = protected_packet_control(native, 1., weights)(hift, [])
    assert torch.equal(observed, pitch)
    assert torch.equal(controlled[0, :, ~allowed[0]], stock[0, :, ~allowed[0]])
    assert not torch.equal(controlled, stock)
    assert torch.equal(native(hift, [])[0], stock)


def test_native_cadence_clock_distinguishes_recognizer_drift_from_unchanged_gaps():
    from audit_native_cadence_mask_clock import duration_attribution

    result = duration_attribution((.02, .04), (.031, .054), np.asarray([0., 1.5, 2.5, 3.5]))
    assert result["mapped_change_s"] == pytest.approx(0.)
    assert result["observed_change_s"] == pytest.approx(.003)
    assert result["clock_disagreement_s"] == pytest.approx(.003)


def test_cadence_pitch_compares_the_same_points_after_nonuniform_retiming():
    from audit_native_cadence_pitch import compare_pitch

    stock = np.array([100., 110., 120., 140., 160.])
    replay = np.array([100., 110., 120., 84., 140., 85., 160.])
    all_stock = np.ones(len(stock), dtype=bool)
    all_replay = np.ones(len(replay), dtype=bool)
    comparison = compare_pitch((stock, all_stock), (replay, all_replay), np.array([0., 1., 3.]))
    assert comparison["paired_voiced_frames"] == len(stock)
    assert comparison["voiced_iou"] == 1.
    assert comparison["median_absolute_pitch_drift_st"] == 0.
    all_replay[4] = False
    comparison = compare_pitch((stock, all_stock), (replay, all_replay), np.array([0., 1., 3.]))
    assert comparison["paired_voiced_frames"] == 4
    assert comparison["voiced_iou"] == .8


def test_cadence_agreement_uses_only_stretch_allowed_by_both_masks():
    from fit_native_cadence_mask import classify, features

    mel = np.tile(np.linspace(-7., 1., 20), (80, 1))
    size = features(mel).shape[1]
    first = {"variant": "coarse", "center": np.zeros(size), "scale": np.ones(size),
             "coefficients": np.r_[1., np.zeros(size - 1)], "intercept": 2., "threshold": 0., "ramp_logits": 1.}
    second = {**first, "coefficients": -first["coefficients"], "intercept": 1.}
    left, right = classify(mel, first), classify(mel, second)
    result = classify(mel, {"agreement": [first, second]})
    assert (left > right).any() and (right > left).any() and result.max() > 0
    np.testing.assert_equal(result, np.minimum(left, right))


def test_cadence_consensus_leaves_disagreement_outside_the_protected_gap():
    from fit_native_cadence_consensus import consensus_labels

    ctc = {"decoded": "here we", "word_spans": [{"word": "here", "start_s": .16, "end_s": .38, "posterior_mean": .98},
                                                    {"word": "we", "start_s": .60, "end_s": .80, "posterior_mean": .98}]}
    whisper = {"words": [{"word": "here", "start_s": .14, "end_s": .35}, {"word": "we", "start_s": .64, "end_s": .82}],
               "duration_s": 1.}
    labels, count = consensus_labels("Here we.", ctc, whisper, 50)
    assert count == 2
    assert labels[12] == 1
    assert labels[25] == 0
    assert labels[18] == -1
    assert labels[31] == -1
    assert labels[48] == 0


def test_fitting_duration_respects_human_timing_and_the_existing_baseline():
    from score_native_effort_search import duration_misses

    grades = [50, 100, 150]
    arms = {arm: {str(grade): f"{arm}-{grade}" for grade in grades} for arm in ("guarded", "half")}
    plan = {"styles": ["sadness"], "proposals": list(arms), "strengths": grades,
            "cases": [{"id": "one", "style": "sadness", "stock": "stock", "arms": arms,
                       "target_duration_ratio": 1.2}]}
    clips = {name: {"samples": samples} for name, samples in {
        "stock": 24_000, "guarded-50": 24_000, "guarded-100": 32_000, "guarded-150": 24_000,
        "half-50": 21_000, "half-100": 32_500, "half-150": 34_000,
    }.items()}
    misses = duration_misses(plan, clips)["sadness"]

    assert misses["guarded"] == []
    assert [row["grade"] for row in misses["half"]] == [150]


@pytest.mark.parametrize("closed", [{"speaker": "fitting-reader"}, {"script_sha256": "fitting-script"}])
def test_emitted_fit_rejects_closed_readers_and_scripts(closed):
    from prepare_emitted_effort_fit import fitting_examples

    row = {"case": "match", "native_reference": "source", "split": "train", "actor": "fitting-reader",
           "script_sha256": "fitting-script"}
    reference = {"id": "source", "speaker": "fitting-reader", "script_sha256": "fitting-script", "split": "train"}
    with pytest.raises(ValueError, match="fitting-only"):
        fitting_examples([row], [{"cases": [reference]}], [closed])


def test_fresh_audio_requires_a_selected_fit_that_passed_every_inner_word_guard():
    from fit_native_delivery import LEXICAL_GUARDS
    from prepare_fresh_native_effort import check_selected

    grades = [.5, 1., 1.5]
    response = {str(grade): dict.fromkeys(LEXICAL_GUARDS, .1) for grade in grades}
    fit = {
        "inherit_strength_curve": True, "graded_lexical_common_descent": True,
        "initial_fit_sha256": "baseline", "audit_sha256": "audit", "registration_sha256": "registry",
        "targets_sha256": "targets", "native_lexical_replay_sha256": "replay", "styles": ["anger"],
        "graded_latent_strengths": grades, "graded_lexical_guards": list(LEXICAL_GUARDS),
        "baseline": {"loss": .4, "graded_response": response},
        "best": {"metrics": {"loss": .39, "graded_response": {grade: dict(row) for grade, row in response.items()}}},
    }
    inputs = ("baseline", "audit", "registry", "targets", "replay", ["anger"])
    check_selected(fit, *inputs)

    fit["best"]["metrics"]["graded_response"]["1.5"][LEXICAL_GUARDS[1]] = .11
    with pytest.raises(ValueError, match="passed every original inner guard"):
        check_selected(fit, *inputs)


def test_fresh_render_plan_retains_unchanged_cases_and_shared_seeds(tmp_path):
    import torch

    from audit_opening_breath import read_pinned
    from score_native_effort_search import validation_arms
    from search_native_effort import BASELINE, VALIDATION_CANDIDATE, write_trial_plan

    styles = ["anger", "sadness"]
    original = torch.tensor([[.5, .4], [.3, .4]])
    updated = original.clone()
    updated[0, 0] += .1
    curve = torch.zeros_like(original)
    examples = [
        ({"case": f"held-{style}", "style": style, "script_sha256": "script", "actor": "held",
          "waveform_effort_delta_db": 2.}, {"id": "held", "text": "One held script."})
        for style in styles
    ]
    out = tmp_path / "render"
    write_trial_plan(out, {}, {BASELINE: (original, curve), VALIDATION_CANDIDATE: (updated, curve)},
                     styles, examples, 2, validation={"phase": "optimizer-validation", "changed_styles": ["anger"],
                                                      "optimizer_validation_audio_opened": True})
    path = out / "search.json"
    plan = read_pinned(path, digest(path))
    changed, unchanged = plan["cases"]

    assert validation_arms(plan) == {"anger": [VALIDATION_CANDIDATE], "sadness": []}
    assert len(plan["cases"]) == plan["optimizer_validation_count"] == 2
    assert plan["optimizer_validation_audio_opened"] is True
    assert changed["stock"] == unchanged["stock"]
    assert changed["zero"] == unchanged["zero"]
    assert len(set(plan["seeds"].values())) == 1


def test_sharded_word_receipt_preserves_original_order_and_input_hashes():
    from shard_playback_word_audit import combine

    cases = [{"id": key, "waveform_sha256": f"pcm-{key}"} for key in ("a", "b", "c")]
    contract = {"scope": "Original PCM", "device": "cpu", "gpu": None, "compute_type": "int8",
                "temperature_fallback": False, "asr_model_sha256": "model"}
    receipts = []
    for keys in (["a", "c"], ["b"]):
        pin = keys[0]
        receipt = {**contract, "catalog_sha256": pin,
                   "rows": [{"id": key, "input_sha256": f"pcm-{key}"} for key in keys]}
        receipts.append((pin, receipt, keys))
    merged = combine(cases, receipts, "full-catalog", "model")
    assert [row["id"] for row in merged["rows"]] == ["a", "b", "c"]
    assert merged["catalog_sha256"] == "full-catalog"
    receipts[1][1]["rows"][0]["input_sha256"] = "wrong"
    with pytest.raises(ValueError, match="changed waveform"):
        combine(cases, receipts, "full-catalog", "model")


def test_sharded_audit_resumes_completed_shards(tmp_path, monkeypatch):
    import shard_playback_word_audit as audit

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    cases = [{"id": key, "waveform_sha256": f"pcm-{key}"} for key in ("a", "b", "c")]
    catalog = tmp_path / "catalog.json"
    out = tmp_path / "whisper.json"
    work = tmp_path / "whisper-shards"
    work.mkdir()
    audit.write_json(catalog, {"cases": cases})

    def receipt(path, entries, pin):
        audit.write_json(path, {"scope": "Original PCM", "device": "cpu", "gpu": None,
                               "compute_type": "int8", "temperature_fallback": False,
                               "asr_model_sha256": "model", "catalog_sha256": pin,
                               "rows": [{"id": row["id"], "input_sha256": row["waveform_sha256"]}
                                        for row in entries]})

    first_catalog = tmp_path / ".whisper-catalog-0.json"
    audit.write_json(first_catalog, {"cases": cases[::2]})
    receipt(work / "shard-0.json", cases[::2], audit.digest(first_catalog))
    torn = work / "shard-1.checkpoint.json"
    torn.write_bytes(b'{"contract":')
    launched = []

    class Completed:
        def poll(self):
            return 0

        def wait(self):
            return 0

    def start(command, **kwargs):
        from pathlib import Path
        path = lambda option: Path(command[command.index(option) + 1])
        shard = path("--catalog")
        pin = command[command.index("--catalog-sha256") + 1]
        assert path("--checkpoint") == work / "shard-1.checkpoint.json"
        launched.append(shard.name)
        receipt(path("--out"), audit.read_pinned(shard, pin)["cases"], pin)
        return Completed()

    monkeypatch.setattr(audit.subprocess, "Popen", start)
    for _ in range(2):
        audit.run(catalog, audit.digest(catalog), tmp_path, "model", out, 2)
    assert launched == [".whisper-catalog-1.json"]
    assert (work / "shard-1.checkpoint.json.attempt-1").read_bytes() == b'{"contract":'
    assert [row["id"] for row in audit.read_pinned(out, audit.digest(out))["rows"]] == ["a", "b", "c"]


def test_graded_warm_start_can_retain_the_registered_strength_curve(tmp_path):
    from safetensors.torch import save_file
    import torch

    from audit_opening_breath import write_json
    from fit_native_delivery import GRADED_STRENGTHS, initialize_conditions

    weights = tmp_path / "conditions.safetensors"
    summary = tmp_path / "summary.json"
    condition, curve = torch.tensor([[.2, -.3]]), torch.tensor([[.1, .4]])
    save_file({"global_condition": condition, "strength_curvature": curve}, weights)
    write_json(summary, {"styles": ["anger"], "audit_sha256": "native", "voice_sha256": "voice",
                         "graded_latent_strengths": list(GRADED_STRENGTHS),
                         "best": {"condition_sha256": digest(weights)}})
    args = SimpleNamespace(initial_fit=summary, initial_fit_sha256=digest(summary), audit_sha256="native",
                           inherit_strength_curve=False)
    controls = SimpleNamespace(residual=torch.zeros_like(condition), curvature=torch.zeros_like(curve))
    audit = {"conditioning": {"sha256": "voice"}}

    initialize_conditions(controls, args, audit, ["anger"])
    assert torch.equal(controls.residual, condition)
    assert torch.equal(controls.curvature, torch.zeros_like(curve))

    args.inherit_strength_curve = True
    initialize_conditions(controls, args, audit, ["anger"])
    assert torch.equal(controls.curvature, curve)


def test_affect_word_check_uses_only_each_excluded_readers_unit_choice():
    from confirm_four_affect_strength import signed_panels

    panel = {"cases": {f"{reader}-{index}": {"text_sha256": f"script-{index}", "fold": reader}
                       for reader in ("reader-one", "reader-two") for index in (1, 2)}}
    results = {"proposed_schedule": ["0", "75", "125", "175"], "folds": [
        {"reader": reader, "schedule": ["0", "50", gain, "150"],
         "cases": [{"case": f"{reader}-{index}", "script": f"script-{index}", "reader": reader} for index in (1, 2)]}
        for reader, gain in (("reader-one", "75"), ("reader-two", "100"))]}
    registration = {"panels": {"anger": panel}}
    acoustic = {"by_style": {"anger": results}}

    choices = signed_panels(registration, acoustic)

    assert choices["anger", "reader-one-1"] == {"stock": "stock", "held_reader": "75", "original": "100", "proposed": "125"}
    assert choices["anger", "reader-two-1"]["held_reader"] == "100"
    results["folds"][0]["cases"][0]["reader"] = "reader-two"
    with pytest.raises(ValueError, match="Incomplete held-reader pairing"):
        signed_panels(registration, acoustic)


def test_affect_word_check_keeps_script_clusters_and_requires_complete_clock():
    from confirm_four_affect_strength import clock_transcripts, word_change

    rows = [
        {"script": "shared", "reference_words": 10, "edits": {"stock": 0, "held_reader": 1}},
        {"script": "shared", "reference_words": 10, "edits": {"stock": 1, "held_reader": 0}},
        {"script": "separate", "reference_words": 10, "edits": {"stock": 0, "held_reader": 0}},
    ]
    result = word_change(rows, "held_reader")
    assert result["script_clusters"] == 2
    assert result["reference_words"] == 30
    assert result["change_ci95_pp"] == [0, 0]
    clips = {"stock": {"file": "stock.wav", "waveform_sha256": "audio-sha"}}
    ctc = {"rows": [{"parent": "stock", "file": "stock.wav", "hash": "audio-sha", "decoded": ""}]}
    assert clock_transcripts(ctc, clips, "ctc") == {"stock": ""}
    ctc["rows"].append(ctc["rows"][0])
    with pytest.raises(ValueError, match="every registered audio identity once"):
        clock_transcripts(ctc, clips, "ctc")


@pytest.mark.parametrize(("miss", "admitted"), [("none", True), ("effort", False), ("whisper", False)])
def test_native_effort_held_gate_keeps_the_fitting_choice(tmp_path, miss, admitted):
    from safetensors.torch import load_file, save_file
    import torch

    from audit_opening_breath import write_json
    from score_native_effort_search import decide
    from search_native_effort import PARAMETERS, SELECTION, seal_validation

    guarded = {grade: f"guarded-{grade}" for grade in ("50", "100", "150")}
    chosen = {grade: f"chosen-{grade}" for grade in guarded}
    unchanged = {grade: f"unchanged-{grade}" for grade in guarded}
    selected = {"anger": "curvature-backward", "happiness": "guarded"}
    inputs = {}
    for name, value in (
        ("guarded", {"seed": 126, "voice_sha256": "test-voice"}),
        ("registration", {"review": []}),
        ("audit", {}),
        ("hold", {}),
    ):
        path = tmp_path / f"{name}.json"
        write_json(path, value)
        inputs[name] = {"path": str(path), "sha256": digest(path)}
    bank = tmp_path / "proposals.safetensors"
    save_file({f"selected.{kind}": torch.arange(4, dtype=torch.float32).reshape(2, 2) for kind in PARAMETERS}, bank)
    plan = {"phase": "optimizer-validation", "styles": list(selected), "changed_styles": ["anger"],
            "chosen_by_style": selected, "strengths": [50, 100, 150], "proposals": ["guarded", "selected"],
            "optimizer_validation_count": 2, "selection": SELECTION, "inputs": inputs,
            "fitting_search_sha256": "training-plan", "fitting_decision_sha256": "training-decision",
            "proposals_sha256": digest(bank),
            "cases": [
                {"style": "anger", "arms": {"guarded": guarded, "selected": chosen}},
                {"style": "happiness", "arms": {"guarded": unchanged, "selected": unchanged}},
            ]}
    write_json(tmp_path / "search.json", plan)
    clips = [{"id": uid, "text": "Clear skies", "language": "en", "file": f"{uid}.wav", "waveform_sha256": uid}
             for uid in (*guarded.values(), *chosen.values())]
    write_json(tmp_path / "whisper-catalog.json", {"cases": clips})
    write_json(tmp_path / "ctc-input.json", {})
    inputs_sha = {"whisper": digest(tmp_path / "whisper-catalog.json"), "ctc": digest(tmp_path / "ctc-input.json")}
    (tmp_path / "ctc").mkdir()
    write_json(tmp_path / "ctc/summary.json", {
        "device": "cpu", "aligner_sha256": "aligner", "input_sha256": inputs_sha["ctc"],
        "rows": [{"parent": row["id"], "file": row["file"], "hash": row["waveform_sha256"], "decoded": "clear skies"}
                 for row in clips],
    })
    write_json(tmp_path / "whisper.json", {
        "device": "cpu", "asr_model_sha256": "asr", "catalog_sha256": inputs_sha["whisper"],
        "temperature_fallback": False,
        "rows": [{"id": row["id"], "input_sha256": row["waveform_sha256"], "reference": row["text"], "language": "en",
                  "transcript": "skies" if miss == "whisper" and row["id"] == chosen["150"] else "clear skies"}
                 for row in clips],
    })
    acoustic = {"search_sha256": digest(tmp_path / "search.json"), "cases": 2,
                "zero_misses": [], "word_inputs": inputs_sha,
                "shortlist": {"anger": [] if miss == "effort" else ["selected"], "happiness": []},
                "word_candidates": {"anger": ["selected"], "happiness": []}}
    write_json(tmp_path / "acoustic.json", acoustic)
    decide(SimpleNamespace(root=tmp_path, search_sha256=acoustic["search_sha256"],
                           acoustic_sha256=digest(tmp_path / "acoustic.json"), ctc=tmp_path / "ctc/summary.json",
                           ctc_sha256=digest(tmp_path / "ctc/summary.json"), aligner_sha256="aligner",
                           whisper=tmp_path / "whisper.json", whisper_sha256=digest(tmp_path / "whisper.json"),
                           asr_sha256="asr"))
    path = tmp_path / "validation-decision.json"
    result = json.loads(path.read_bytes())
    assert result["passed_optimizer_validation"] is admitted
    assert result["chosen_by_style"] == selected
    assert result["gates"] == {"zero_pcm": True, "effort": miss != "effort", "ctc_words": True,
                               "whisper_words": miss != "whisper"}
    assert result["lexical"]["anger"]["selected"]["word_clocks"]["whisper"]["150"]["words"] == 2
    assert not (tmp_path / "fitting-decision.json").exists()
    output = tmp_path / "candidate"
    args = SimpleNamespace(root=tmp_path, out=output, search_sha256=acoustic["search_sha256"],
                           validation_decision_sha256=digest(path))
    if admitted:
        seal_validation(args)
        tensors = load_file(output / "fit/conditions.safetensors")
        assert all(torch.equal(tensors[kind], load_file(bank)[f"selected.{kind}"]) for kind in PARAMETERS)
        staged = json.loads((output / "preflight.json").read_bytes())
        assert staged["eligible"] and staged["independent_audio_opened"] is False
    else:
        with pytest.raises(ValueError, match="complete passing optimizer-validation"):
            seal_validation(args)
        assert not output.exists()


def test_native_spectral_batch_step_preserves_every_registered_guard():
    import torch

    from fit_native_spectral_batches import OBJECTIVES, accepts, update_batch

    before = torch.ones(3, len(OBJECTIVES))
    lower_effort = before.clone()
    lower_effort[:, 0] -= .1
    assert accepts(before, lower_effort)
    for objective in range(1, len(OBJECTIVES)):
        worse = lower_effort.clone()
        worse[-1, objective] += .0001
        assert not accepts(before, worse)
    assert not accepts(before, before)

    def measured(current, strength, *, protect_timing):
        assert protect_timing
        distance = (current[0, 0] - strength).square()
        return (distance,) * len(OBJECTIVES), distance

    original = torch.zeros(2, 2)
    gradient_pairs = []
    updated, trace = update_batch([measured, measured], original, (4., .1),
                                  gradient_progress=gradient_pairs.append)
    assert gradient_pairs == [1, 2]
    assert trace["accepted_radius"] == .1
    assert [trial["accepted"] for trial in trace["trials"]] == [False, True]
    assert updated[0, 0].item() == pytest.approx(.1)
    assert torch.equal(original, torch.zeros(2, 2))


def test_native_spectral_radius_refinement_preserves_fitting_registration():
    from refine_native_spectral_radii import feasible_interval, refine

    assert feasible_interval([[-1., .2]], [[-1., .3]]) is None
    assert feasible_interval([[0., -.1]], [[0., -.2]]) is None
    groups = [{"style": "anger", "cases": ["a"]}, {"style": "sadness", "cases": ["s"]}]
    plan = {"batches": groups, "strengths": [.5, 1., 1.5], "line_search_l2_radii": [2., 1.],
            "inputs": {"guarded": {"sha256": "guard"}}, "optimizer_validation_audio_opened": False}
    fit = {"contract": {"plan_sha256": "plan"}, "initial_fit_sha256": "guard",
           "graded_latent_strengths": plan["strengths"], "objectives": ["native_mel_effort", "words"],
           "optimizer_validation_audio_opened": False, "batches": [
               {**groups[0], "before": [[1., 1.]] * 3, "accepted_radius": None, "trials": [
                   {"condition_step_l2": 2., "losses": [[1.2, .6]] * 3, "accepted": False},
                   {"condition_step_l2": 1., "losses": [[.6, 1.2]] * 3, "accepted": False},
               ]},
               {**groups[1], "before": [[1., 1.]] * 3, "accepted_radius": 2., "trials": [
                   {"condition_step_l2": 2., "losses": [[.9, 1.]] * 3, "accepted": True},
               ]},
           ]}

    adjusted = refine(plan, fit, "plan", "fit")
    assert adjusted["batches"] == groups
    assert adjusted["optimizer_validation_audio_opened"] is False
    assert plan["line_search_l2_radii"] == [2., 1.]
    assert adjusted["line_search_l2_radii"] == pytest.approx([2., 1.58333333, 1.5, 1.41666667])
    proposal, = adjusted["radius_refinement"]["proposals"]
    assert proposal["measured_endpoints"] == [1., 2.]
    with pytest.raises(ValueError, match="sealed whole-affect fit"):
        refine(plan, fit, "different", "fit")


def test_joint_held_plan_preserves_guarded_rows_and_selects_only_fitting_winners(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    import torch
    import prepare_joint_native_effort_validation as joint

    styles = ["anger", "happiness", "sadness"]
    cases = [{"id": style, "style": style, "actor": "reader", "script_sha256": style, "target_effort_delta_db": 1.}
             for style in styles]
    common = {"inputs": {"guarded": {"sha256": "guard"}}, "styles": styles, "cases": cases,
              "optimizer_validation_count": 42}
    base = torch.zeros(3, 2)

    def review(name, selections, scores):
        return SimpleNamespace(root=tmp_path / name, plan=common, decision={"selected": selections},
                               acoustic={"by_style": {style: {selections[style]: {"ordered": value, "steps": 3,
                                                                                "unit_mae_db": error}}
                                                      for style, (value, error) in scores.items()}},
                               changed=list(scores), search_pin=name + "-search", decision_pin=name + "-decision",
                               evidence_pin=name + "-receipt")

    def stage_branch(args):
        args.out.mkdir()
        tensor = base.clone()
        if args.fitting_root.name == "direct":
            tensor[:2] = 2.
        else:
            tensor[0] = 1.
        save_file({f"guarded.{kind}": base.clone() for kind in joint.PARAMETERS}
                  | {f"selected.{kind}": tensor.clone() for kind in joint.PARAMETERS},
                  args.out / "proposals.safetensors")

    observed = {}

    def stage_joint(out, inputs, *, bank, validation):
        out.mkdir()
        observed.update(bank=bank, validation=validation)

    monkeypatch.setattr(joint, "prepare_validation", stage_branch)
    monkeypatch.setattr(joint, "prepare_panel", stage_joint)
    reviews = {"refined": review("refined", {"anger": "selected"}, {"anger": (2, .5)}),
               "direct": review("direct", {"anger": "probe", "happiness": "half"},
                                {"anger": (2, .8), "happiness": (3, 1.)})}
    output = tmp_path / "joint"
    winners = joint.prepare(reviews, output)
    assert {style: item["review"] for style, item in winners.items()} == {"anger": "refined", "happiness": "direct"}
    assert observed["validation"]["chosen_by_style"]["sadness"] == "guarded"
    assert observed["validation"]["changed_styles"] == ["anger", "happiness"]
    for tensor in observed["bank"]["selected"]:
        torch.testing.assert_close(tensor, torch.tensor([[1., 1.], [2., 2.], [0., 0.]]))
    assert observed["validation"]["fitting_decision_sha256"] == joint.digest(output / "fitting-selection.json")


def test_effort_upper_damping_preserves_unit_and_contracts_only_the_upper_difference():
    import torch
    from prepare_native_effort_upper_damping import damp_curve
    from training_suite.training.sophon_voice.affect_strength import apply_strength

    guarded = torch.tensor([.25, -.125]), torch.tensor([.5, .125])
    parent = torch.tensor([.5, .125]), torch.tensor([.25, -.25])
    upper = 1.5
    guarded_upper = apply_strength(guarded[0], upper, guarded[1])
    parent_upper = apply_strength(parent[0], upper, parent[1])
    for amount in (.25, .5, .75, 1.):
        unit, curve = damp_curve(guarded, parent, upper, amount)
        assert torch.equal(apply_strength(unit, 1., curve), parent[0])
        assert torch.equal(apply_strength(unit, 0., curve), torch.zeros_like(unit))
        torch.testing.assert_close(apply_strength(unit, upper, curve), parent_upper.lerp(guarded_upper, amount))


def test_effort_interpolation_uses_complete_near_miss_directions():
    from prepare_native_effort_interpolation import CLOCK_FILES, near_directions
    from search_native_effort import SELECTION, STRENGTHS

    def result(extra_edits):
        return {"passed": False, "word_clocks": {
            clock: {str(grade): {"baseline_edits": 2, "trial_edits": 2 + extra_edits * (grade == 150)}
                    for grade in STRENGTHS}
            for clock in CLOCK_FILES
        }}

    arms = {"near": result(1), "far": result(2)}
    review = SimpleNamespace(plan={"selection": SELECTION}, acoustic={"shortlist": {"happiness": list(arms)}},
                             decision={"lexical": {"happiness": arms}})
    assert near_directions(review) == {"near": ["happiness"]}
    del arms["near"]["word_clocks"]["ctc"]["150"]
    with pytest.raises(ValueError, match="at every strength"):
        near_directions(review)


def test_equivalent_rejection_requires_frozen_inputs_and_a_rejected_review(tmp_path, monkeypatch):
    import certify_equivalent_native_effort_rejection as review

    def seal(path, files):
        path.write_text("".join(f"{review.digest(item)}  {item}\n" for item in files))
        return path

    runtime = []
    for name in review.RUNTIME_FILES:
        path = tmp_path / name
        path.write_text(name)
        runtime.append(path)

    def build(name):
        root = tmp_path / name
        panel = root / "plan"
        panel.mkdir(parents=True)
        fit = tmp_path / f"{name}-fit"
        (fit / "fit").mkdir(parents=True)
        condition = fit / "fit/conditions.safetensors"
        condition.write_bytes(b"fixed condition")
        fit_summary = fit / "fit/summary.json"
        review.write_json(fit_summary, {"best": {"condition_sha256": review.digest(condition), "styles": ["happiness"]},
                                        "optimizer_validation_audio_opened": False, "contract": {"plan_sha256": name}})
        seal(fit / "fitting-evidence.sha256", [condition, fit_summary])
        plan = {"batch_fit_sha256": review.digest(fit_summary), "batch_plan_sha256": name,
                "declared_changed_styles": ["happiness"], "cases": ["pair"], "trials": ["clip"], "seeds": {"clip": 5}}
        for file, field in review.PANEL_FILES.items():
            path = panel / file
            path.write_text(file)
            plan[field] = review.digest(path)
        for manifest in ("execution-plan.sha256", "score-plan.sha256", "render-evidence.sha256"):
            seal(root / manifest, runtime)
        return root, fit, plan

    archive, archive_fit, original = build("archive")
    repeat, repeat_fit, current = build("repeat")
    accepted = SimpleNamespace(changed=[], plan=original, search_pin="original-search", decision_pin="original-decision")
    monkeypatch.setattr(review, "read_review", lambda *_: accepted)
    search = repeat / "plan/search.json"

    def check(plan):
        search.write_text(json.dumps(plan))
        return review.certify(archive, repeat, archive_fit, repeat_fit, "evidence", review.digest(search))

    assert check(current)["waveforms"] == 1
    with pytest.raises(ValueError, match="evaluation inputs differ"):
        check(current | {"seeds": {"clip": 8}})
    accepted.changed = ["happiness"]
    with pytest.raises(ValueError, match="requires a completed waveform rejection"):
        check(current)


def test_native_render_reuse_requires_seed_condition_and_two_exact_archives(tmp_path):
    from safetensors.torch import save_file
    import torch
    import reuse_native_effort_waveforms as reuse

    latent = reuse.latent_targets
    gpu = "GPU-test"
    voice = "voice"
    renderer = {"capture_code_sha256": reuse.digest(Path(latent.__file__)), "independent_render_phase": True,
                "waveform_seed": "pinned_per_utterance", "seed": 20261214, "decoder_steps": 2,
                "sample_rate_hz": 24000, "cursors": "pre_step_native_cursor_for_each_emitted_frame",
                "dtype": "native_stream_frames", "scope": "Native-generated latent and waveform pairs",
                "audit_sha256": "audit", "voice_sha256": voice}
    fixed = torch.tensor([.25])

    def make_plan(root, jobs):
        root.mkdir(parents=True)
        panel = [(take, "en", "Original words.") for take, _, _ in jobs]
        reuse.write_json(root / "panel.json", panel)
        vectors = {take: vector for take, _, vector in jobs}
        seeds = {take: seed for take, seed, _ in jobs}
        save_file({take: vector.clone() for take, vector in vectors.items() if vector is not None}, root / "vectors.safetensors")
        plan = {"optimizer_validation_audio_opened": False, "inputs": {"audit": {"sha256": "audit"}},
                "cases": [{"id": "registered-fitting-case"}], "seeds": seeds,
                "panel_sha256": reuse.digest(root / "panel.json"), "vectors_sha256": reuse.digest(root / "vectors.safetensors"),
                "delivery_panel_sha256": latent.delivery_panel_digest(vectors, seeds),
                "trials": {take: {"source_case": "pair", "condition_sha256": latent.delivery_condition_digest(vector)
                                  if vector is not None else None} for take, _, vector in jobs}}
        reuse.write_json(root / "search.json", plan)
        return plan, reuse.digest(root / "search.json")

    def make_archive(name, drifting_latent):
        root = tmp_path / name
        jobs = [(f"{name}-neutral", 1, None), (f"{name}-directed", 2, fixed)]
        plan, pin = make_plan(root / "plan", jobs)
        render = root / "plan" / "render"
        render.mkdir()
        reuse.write_json(render / "source.json", renderer | {"search_sha256": pin, **{
            key: plan[key] for key in ("panel_sha256", "delivery_panel_sha256")}})
        reuse.write_json(render / "ready.json", {"gpu": gpu})
        rows = []
        for take, _, vector in jobs:
            row = {"id": take, "native_replay_exact": True}
            for suffix, key in reuse.ARTIFACTS:
                path = render / f"{take}{suffix}"
                path.write_bytes(drifting_latent if vector is not None and suffix == ".safetensors" else b"matched bytes")
                row[key] = reuse.digest(path)
            rows.append(row)
        reuse.write_json(render / "summary.json", {"rows": rows, "planned": 2, "completed": 2, "replay_exact": 2})
        evidence = root / "render-evidence.sha256"
        evidence.write_text("".join(f"{reuse.digest(path)}  {path}\n" for path in
                                    (render / "source.json", render / "summary.json")))
        return root, reuse.digest(evidence)

    earlier = make_archive("earlier", b"one latent")
    later = make_archive("later", b"another latent")
    target = tmp_path / "target"
    _, pin = make_plan(target, [("match", 1, None), ("changed-seed", 3, None),
                                ("changed-condition", 1, fixed), ("inconsistent-latent", 2, fixed)])
    result = reuse.stage(target, pin, [earlier, later], gpu)
    assert (result["matched"], result["fresh"]) == (1, 3)
    assert sorted(path.name for path in (target / "render").glob("*.wav")) == ["match-replay.wav", "match.wav"]
    assert reuse.read_pinned(target / "render" / "match.json", reuse.digest(target / "render" / "match.json"))["id"] == "match"


def test_batch_waveform_review_binds_only_measured_condition_updates(tmp_path, monkeypatch):
    from safetensors.torch import save_file
    import torch

    from audit_opening_breath import write_json
    import search_native_effort as search

    def receipt(path, data):
        write_json(path, data)
        return {"path": str(path), "sha256": digest(path)}

    styles = ["anger", "happiness"]
    audit = receipt(tmp_path / "audit.json", {"conditioning": {"sha256": "voice"},
                                            "representation": {"talker_hidden_width": 2}})
    for name in ("guarded", "fit"):
        (tmp_path / name).mkdir()
    warm = {name: torch.zeros(2, 2) for name in search.PARAMETERS}
    changed = {name: tensor.clone() for name, tensor in warm.items()}
    changed["global_condition"][0, 0] = .2
    guard_path = tmp_path / "guarded/conditions.safetensors"
    candidate_path = tmp_path / "fit/conditions.safetensors"
    save_file(warm, guard_path)
    save_file(changed, candidate_path)
    guarded = receipt(guard_path.with_name("summary.json"), {"styles": styles, "voice_sha256": "voice",
                                                           "best": {"condition_sha256": digest(guard_path)}})
    inputs = {"audit": audit, "guarded": guarded, "registration": {"sha256": "registered"}}
    basis = receipt(tmp_path / "waveform-plan.json", {"selection": search.SELECTION, "styles": styles,
                                                    "cases": [{"id": "fitting-one"}], "inputs": inputs})
    batch = receipt(tmp_path / "batch-plan.json", {"inputs": {"guarded": guarded, "optimizer": inputs["registration"]},
                                                  "batches": [{"cases": ["fitting-one"]}],
                                                  "optimizer_validation_audio_opened": False})
    outcome = {"styles": styles, "voice_sha256": "voice", "best": {"condition_sha256": digest(candidate_path), "styles": ["anger"]},
               "contract": {"plan_sha256": batch["sha256"]}, "batches": [{"cases": ["fitting-one"]}],
               "optimizer_validation_audio_opened": False, "initial_fit_sha256": guarded["sha256"],
               "registration_sha256": "registered", "audit_sha256": audit["sha256"],
               "fitting_envelope": {"anger": {"accepted": True}}}
    summary = receipt(candidate_path.with_name("summary.json"), outcome)
    captured = {}
    monkeypatch.setattr(search, "prepare_panel", lambda path, inputs, **data: captured.update(data))
    args = SimpleNamespace(waveform_plan=Path(basis["path"]), waveform_plan_sha256=basis["sha256"],
                           batch_plan=Path(batch["path"]), batch_plan_sha256=batch["sha256"],
                           fit_summary=Path(summary["path"]), fit_summary_sha256=summary["sha256"],
                           out=tmp_path / "review")
    search.prepare_batch_review(args)
    assert captured["review"]["declared_changed_styles"] == ["anger"]
    assert torch.equal(captured["bank"][search.VALIDATION_CANDIDATE][0], changed["global_condition"])
    outcome["fitting_envelope"]["anger"]["accepted"] = False
    args.fit_summary.unlink()
    args.fit_summary_sha256 = receipt(args.fit_summary, outcome)["sha256"]
    with pytest.raises(ValueError, match="complete fitting sweep"):
        search.prepare_batch_review(args)


def test_whisper_pair_requires_two_overlapping_word_clocks():
    from admit_whisper_word_pairs import supported_words

    reference = "Let’s keep precise words."
    ctc = {"word_spans": [{"word": word, "start_s": .3 * index, "end_s": .3 * index + .2,
                          "posterior_mean": .68 if word == "keep" else .98}
                         for index, word in enumerate(("let's", "keep", "precise", "words"))]}
    whisper = {"duration_s": 1.5,
               "words": [{"word": word, "start_s": .3 * index + .02, "end_s": .3 * index + .24}
                         for index, word in enumerate(("Let's", "keep", "precise", "words."))]}
    whisper["words"][2].update(start_s=.83, end_s=.88)

    supported = supported_words(reference, ctc, whisper)

    assert sorted(supported) == [0, 3]
    assert supported[0]["start_s"] == .02
    assert supported[0]["end_s"] == .2


@pytest.mark.parametrize(("ctc_start", "ctc_end", "whisper_end", "expected"), [
    (.38, .44, .42, True),
    (.38, .44, .419999, False),
    (.38, .44, .40, False),
    (.38, .48, .42, True),
    (.38, .480001, .42, False),
])
def test_word_clock_inclusive_threshold_uses_measured_time(ctc_start, ctc_end, whisper_end, expected):
    from admit_whisper_word_pairs import supported_words

    ctc = {"word_spans": [{"word": "the", "start_s": ctc_start, "end_s": ctc_end, "posterior_mean": .98}]}
    whisper = {"duration_s": 1., "words": [{"word": "the", "start_s": .28, "end_s": whisper_end}]}

    assert bool(supported_words("The.", ctc, whisper)) is expected


def test_whisper_lexical_loss_depends_on_phone_order_within_the_word_clock():
    from whisper_lexical_targets import lexical_score

    observed = np.array([[.05, .90, .05], [.90, .05, .05], [.05, .05, .90]])
    loss = lexical_score([(0, 3, ("N", "V"), ((1,), (2,)))], blank=0, frame_count=3)
    assert loss(observed) < loss(observed[::-1])
    with pytest.raises(ValueError, match="registered training word clock"):
        loss(observed[:2])


def test_smoothed_whisper_residual_only_blends_output_frequency_bands():
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    from compare_expanded_whisper_spectrum import smooth_spectral_weights

    weights = {"coef": np.full((80, 2), [2., 0.]), "bias": np.full(80, .25)}
    weights["coef"][40, 1] = 1.

    result = smooth_spectral_weights(weights, 2.)

    np.testing.assert_allclose(result["coef"][:, 0], 2.)
    np.testing.assert_allclose(result["bias"], .25)
    assert 0 < result["coef"][39, 1] < result["coef"][40, 1] < 1
    assert weights["coef"][39, 1] == 0.


def test_whisper_transition_fit_excludes_word_joins_and_keeps_frame_bias():
    pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    from fit_whisper_spectral_dynamics import aligned_arrays, fit_dynamics

    first = np.array([[0., 1.], [1., 1.], [1., 3.]])
    second = np.array([[6., -4.], [7., -4.], [7., -2.]])
    coefficients = np.array([[2., -3.], [4., 1.]])
    bias = np.array([1.5, -2.5])
    matches = [(frames, frames @ coefficients.T + bias) for frames in (first, second)]
    examples = [("test-script", "reader", matches)]

    changes, slopes, _ = aligned_arrays(examples, changes=True)
    np.testing.assert_array_equal(changes, [[1., 0.], [0., 2.], [1., 0.], [0., 2.]])
    np.testing.assert_array_equal(slopes, changes @ coefficients.T)
    fitted = fit_dynamics(examples, alpha=1e-10, change_weight=4.)
    np.testing.assert_allclose(fitted["coef"], coefficients, atol=1e-8)
    np.testing.assert_allclose(fitted["bias"], bias, atol=1e-8)


def test_whisper_phone_gradient_preserves_both_strength_objectives():
    torch = pytest.importorskip("torch")
    from probe_whisper_phone_retention import common_descent

    half = torch.tensor([1., 0.])
    unit = torch.tensor([0., 2.])
    joint = common_descent(half, unit)
    torch.testing.assert_close(joint, torch.tensor([.8, .4]))
    torch.testing.assert_close(joint @ half, joint @ unit)
    torch.testing.assert_close(common_descent(half, -unit.flip(0)), torch.zeros_like(half))


def test_trajectory_pitch_strength_keeps_near_and_material_word_classes(monkeypatch):
    torch = pytest.importorskip("torch")
    import native_delivery_pitch as pitch

    anchor = SimpleNamespace(target_st=torch.tensor([1.2, 0.8]), reference_st=torch.zeros(2))
    native_st = torch.zeros(2)
    monkeypatch.setattr(pitch, "render_relative_pitch", lambda core, anchor, predicted, **_: predicted)

    for strength in (0.5, 1.0, 1.5):
        output = torch.tensor([1.2 * strength, 0.0], requires_grad=True)
        loss, terms = pitch.trajectory_pitch_loss(None, anchor, output, native_st, training=True, strength=strength)
        assert terms["pitch_material_contexts"].item() == 1
        assert terms["pitch_near_contexts"].item() == 1
        assert loss.item() == pytest.approx(0)
        torch.testing.assert_close(torch.autograd.grad(loss, output)[0], torch.zeros(2))


def test_whisper_phone_distillation_learns_offsets_on_guarded_frames():
    torch = pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    from fit_native_whisper_spectrum import frame_context
    from fit_whisper_phone_targets import fit_correction

    mel = torch.tensor([[1., 2., 4., 3.], [2., 1., 0., 5.]])
    original = np.array([[.3, .2, 0., .4], [-.3, -.2, 0., -.4]])
    active = np.any(original != 0, axis=0)
    features = frame_context(mel.T.numpy())
    offset = features[active, :1] * np.array([[.02, -.02]])
    target = original.copy()
    target[:, active] += offset.T
    examples = [{"id":"reader-one", "actor":"reader-one", "mel":mel, "original":original, "target":target},
                {"id":"reader-two", "actor":"reader-two", "mel":mel, "original":original, "target":target}]

    fit = fit_correction(examples, alpha=1e-10)

    np.testing.assert_allclose(features[active] @ fit["coef"].T + fit["bias"], offset, atol=1e-8)


def test_shared_phone_objective_matches_the_exported_native_residual():
    torch = pytest.importorskip("torch")
    from compare_expanded_whisper_spectrum import smooth_spectral_weights
    from fit_native_whisper_spectrum import SpectralStreamState, apply_adapter
    from fit_whisper_phone_objective import band_basis, spectral_update

    rng = np.random.default_rng(19)
    mel = torch.from_numpy(rng.normal(size=(80, 8)).astype(np.float32))
    mel[:, 3] = -15.
    weights = {"coef": rng.normal(size=(80, 160)) * .01, "bias": rng.normal(size=80) * .01}
    plan = {"smoothing_mel_bins": 2., "max_log_mel_delta": .8, "inactive_log_mel_margin": 5., "activity_floor_log_mel": -9.5}
    basis = band_basis()
    smoothing = torch.from_numpy(smooth_spectral_weights({"identity":np.eye(80)}, 2.)["identity"])
    parameters = torch.linspace(-.03, .04, 6, dtype=basis.dtype)
    differentiable = spectral_update(mel, weights, plan, None, basis, smoothing)(parameters)
    gains = (1 + basis @ parameters).numpy()
    exported = smooth_spectral_weights({"coef": weights["coef"] * gains[:, None], "bias": weights["bias"] * gains}, 2.)
    expected = apply_adapter(mel, exported, .8, 5., causal_floor=-9.5, state=SpectralStreamState()) - mel

    torch.testing.assert_close(differentiable, expected, atol=1e-6, rtol=1e-5)
    assert torch.count_nonzero(differentiable[:, 3]) == 0


def test_paired_band_search_keeps_the_original_total_update_budget():
    torch = pytest.importorskip("torch")
    from fit_whisper_phone_objective import band_basis, search_directions

    single = search_directions(band_basis())
    combined = search_directions(band_basis(), paired_bands=True)
    torch.testing.assert_close(combined[:12], single)
    assert combined.unique(dim=0).shape == (72, 6)
    assert ((combined[12:] != 0).sum(dim=1) == 2).all()
    assert (combined.abs().sum(dim=1) == 1).all()


@pytest.mark.parametrize(("source", "seconds"), [
    ('{\n  "earlier_validation_seconds": 2664\n}\n', 2664),
    ('{"earlier_validation_seconds": 2000}\n\n{"earlier_validation_seconds": 3000}\n', 2500),
])
def test_eta_accepts_a_pretty_printed_receipt_or_json_lines(tmp_path, source, seconds):
    receipt = tmp_path / "reference.json"
    receipt.write_text(source)
    assert validation_reference_seconds(receipt) == seconds


def test_fit_forecast_counts_final_validation_until_it_is_measured():
    fit = {"status": "running", "done": 431, "total": 432, "eta_samples": 19, "eta_seconds": 17}
    validation = {"status": "pending", "done": 0, "total": 317}
    assert forecast(fit, validation, 1200) == {
        "optimizer_updates": 431, "optimizer_seconds": 17, "validation_seconds": 1200,
        "validation_basis": "previous matched validation",
    }
    validation.update(status="running", done=64, eta_samples=6, eta_seconds=981)
    assert forecast(fit, validation, 1200) == {
        "optimizer_updates": 432, "optimizer_seconds": 0, "validation_seconds": 981,
        "validation_basis": "live",
    }
    validation.update(status="done", done=317)
    assert forecast(fit, validation, 1200)["validation_seconds"] == 0


def test_fit_forecast_waits_for_the_first_validation_counter():
    fit = {"status": "running", "done": 32, "total": 432, "eta_samples": 6, "eta_seconds": 5000}
    validation = {"status": "running"}

    assert forecast(fit, validation, 1200) == {
        "optimizer_updates": 32, "optimizer_seconds": 5000, "validation_seconds": 1200,
        "validation_basis": "previous matched validation",
    }
    fit.update(eta_samples=1, eta_seconds=None)
    assert forecast(fit, validation, 1200) is None


def test_fit_remaining_time_distinguishes_live_phase_from_historical_reference():
    estimate = {"optimizer_seconds": 600, "validation_seconds": 1200,
                "validation_basis": "previous matched validation"}
    assert remaining_times(estimate) == (30, 600)
    assert remaining_times({**estimate, "optimizer_basis": "previous matched pace"}) == (30, 0)
    assert remaining_times({**estimate, "optimizer_seconds": 0, "validation_basis": "live"}) == (20, 1200)


def test_prism_forecast_excludes_initial_validation_from_optimizer_throughput():
    history = [[100, 0], [200, 0]] + [[2800 + 6 * step, step] for step in range(1, 7)]
    fit = {"status": "running", "done": 6, "total": 576, "eta_samples": 6, "eta_seconds": 54000,
           "history": history}
    assert forecast(fit, {"status": "pending"}, 2664) == {
        "optimizer_updates": 6, "optimizer_seconds": 3420, "validation_seconds": 2664,
        "validation_basis": "previous matched validation",
    }
    prior_forecast = forecast(fit, {"status": "pending"}, 2664, (15, 144))
    assert prior_forecast["optimizer_seconds"] == 8550
    assert "144-update replay cycle" in prior_forecast["optimizer_basis"]
    complete_cycle = {"status": "running", "done": 144, "total": 576,
                      "history": [[6000 + 6 * step, step] for step in range(139, 145)]}
    assert forecast(complete_cycle, {"status": "pending"}, 2664, (15, 144))["optimizer_seconds"] == 2592


def test_parallel_native_scores_keep_the_frozen_prompt_order(tmp_path, monkeypatch):
    import score_shared_talker as native

    panel = tmp_path / "panel.json"
    panel.write_text(json.dumps([["prose", "en", "First."], ["control", "en", "Second."]]))
    cohorts = tmp_path / "cohorts.json"
    cohorts.write_text(json.dumps({"arms": ["stock", "candidate"], "development_lexical_ids": ["prose"],
                                 "fixed_word_playback_ids": ["control"]}))
    captures = {arm: ({}, {key: {} for key in ("prose", "control")}) for arm in ("stock", "candidate")}
    monkeypatch.setattr(native, "load_runs", lambda *_: captures)
    monkeypatch.setattr(native, "as_completed", reversed)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")

    class CompletedPool:
        def __init__(self, *, max_workers, **kwargs):
            assert max_workers == 3

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def submit(self, operation, args, prompt, inputs):
            future = Future()
            scores = {arm: {"word_edits": 0, "baked_voice_cosine": .9, "audio_seconds": 1.} for arm in inputs}
            future.set_result({"id": prompt[0], "reference_words": 1, "arms": scores})
            return future

    monkeypatch.setattr(native, "ProcessPoolExecutor", CompletedPool)
    out = tmp_path / "scores"
    native.run(SimpleNamespace(panel=panel, cohorts=cohorts, comparison=tmp_path, out=out, cpu_workers=3,
                               asr_device="cpu", voice_sha256="voice", asr_sha256="asr",
                               speaker_model_sha256="speaker", word_timestamps=True))

    result = json.loads((out / "summary.json").read_text())
    assert [row["id"] for row in result["rows"]] == ["prose", "control"]
    assert result["asr_compute_type"] == "int8"
    assert result["asr_cpu_workers"] == 3


def test_typed_quotation_observer_keeps_misses_in_the_pass_denominator(tmp_path, monkeypatch):
    import observe_quotation_typed as observer
    from training_suite.observatory.summary import workflow_line

    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    records = [{"id": "match", "passed": True}, {"id": "miss", "passed": False}]
    (evaluation / "typed-frozen.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    reported = {}

    def report(workflow, **fields):
        reported[workflow] = {"id": workflow, **fields}
        return {}

    monkeypatch.setattr(observer.client, "report", report)
    monkeypatch.setattr(observer.subprocess, "run", lambda *args: SimpleNamespace(returncode=1))
    observer.observe(SimpleNamespace(run=tmp_path, unit="finished-evaluation", stage="quoted-role-stage",
                                     owner="quotation-evaluation", gpu=2, typical_typed_minutes=23,
                                     cases_per_arm=2, acoustic_cases=4))
    observed = reported["quotation-evaluation-typed-frozen"]
    assert (observed["done"], observed["passed"], observed["failed"]) == (2, 1, 1)
    assert "pass 1/2" in workflow_line(observed)


def test_typed_quotation_observer_keeps_parent_active_between_acoustic_arms(tmp_path, monkeypatch):
    from os import utime

    import observe_quotation_typed as observer

    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    receipts = {
        "ready.json": ("{}", 1000),
        "frozen.json": ("{}", 1120),
        "expression-attempts.jsonl": ('{"arm":"frozen"}\n{"arm":"frozen"}\n', 1120),
        "typed-frozen.jsonl": ('{"id":"one","passed":true}\n{"id":"two","passed":false}\n', 1360),
    }
    for name, (data, timestamp) in receipts.items():
        path = evaluation / name
        path.write_text(data)
        utime(path, (timestamp, timestamp))
    reported = {}
    updates = []
    statuses = iter((0, 1))

    def report(workflow, **fields):
        reported[workflow] = fields
        return {}

    monkeypatch.setattr(observer.client, "report", report)
    monkeypatch.setattr(observer.client, "call", lambda _, fields: updates.append(fields))
    monkeypatch.setattr(observer.subprocess, "run", lambda *args: SimpleNamespace(returncode=next(statuses)))
    monkeypatch.setattr(observer.time, "sleep", lambda _: None)
    observer.observe(SimpleNamespace(run=tmp_path, unit="live-evaluation", stage="quoted-role-stage",
                                     owner="quotation-evaluation", gpu=2, typical_typed_minutes=23,
                                     cases_per_arm=4, acoustic_cases=4))
    assert reported["quotation-evaluation"]["status"] == "running"
    assert reported["quotation-evaluation"]["done"] == 2
    assert "frozen typed holdout" in reported["quotation-evaluation"]["log"]
    assert updates[0]["measured_remaining_seconds"] == 360
    assert updates[0]["remaining_minutes"] == 29


@pytest.mark.parametrize("historical_receipt, expected_minutes", [(False, 25), (True, 34)])
def test_quotation_forecast_counts_measured_acoustic_and_planned_typed_time(
        tmp_path, monkeypatch, historical_receipt, expected_minutes):
    from os import utime

    import observe_quotation_typed as observer

    evaluation = tmp_path / "evaluation"
    evaluation.mkdir()
    receipts = {
        "ready.json": ("{}", 1000),
        "frozen.json": ("{}", 1120),
        "typed-frozen.jsonl": ('{"id":"one","passed":true}\n{"id":"two","passed":false}\n', 1360),
        "expression-attempts.jsonl": ('{"arm":"frozen"}\n{"arm":"frozen"}\n{"arm":"adapted"}\n', 1440),
    }
    for name, (data, timestamp) in receipts.items():
        path = evaluation / name
        path.write_text(data)
        utime(path, (timestamp, timestamp))
    updates = []
    statuses = iter((0, 1))
    monkeypatch.setattr(observer.client, "report", lambda *args, **kwargs: {})
    monkeypatch.setattr(observer.client, "call", lambda _, fields: updates.append(fields))
    monkeypatch.setattr(observer.subprocess, "run", lambda *args: SimpleNamespace(returncode=next(statuses)))
    monkeypatch.setattr(observer.time, "sleep", lambda _: None)
    timing_receipt = None
    if historical_receipt:
        baseline = tmp_path / "prior-timing.json"
        baseline.write_text(json.dumps({"typed_cases_per_arm": 2,
                                        "typed_seconds_by_arm": {"frozen": 2665, "adapted": 1920}}))
        timing_receipt = (baseline, digest(baseline))
    observer.observe(SimpleNamespace(run=tmp_path, unit="live-evaluation", stage="quoted-role-stage",
                                     owner="quotation-evaluation", gpu=2, typical_typed_minutes=23,
                                     cases_per_arm=2, acoustic_cases=4, timing_receipt=timing_receipt))
    assert updates[0]["measured_remaining_seconds"] == pytest.approx(200 / 3)
    assert updates[0]["remaining_minutes"] == expected_minutes


@pytest.mark.parametrize("admitted", [False, True])
def test_waveform_review_opens_reserved_cases_only_after_transfer(tmp_path, admitted):
    torch = pytest.importorskip("torch")
    from safetensors.torch import save_file
    import review_native_pitch_checkpoints as review

    def pin(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        return {"path": str(path), "sha256": digest(path)}

    original = pin("data.json", {"groups": {"validation": ["reserved-case"]}})
    plan = pin("guard-plan.json", {"protected_optimizer_validation": ["reserved-case"]})
    contract = {"audit_sha256": "audit", "styles": ["sad"], "native_model_revision": "native",
                "voice_sha256": "voice", "initial_fit_sha256": "initial", "phrase_fit_sha256": "phrase",
                "registration_sha256": original["sha256"]}
    source = {**contract, "phrase_waveform_guard_sha256": plan["sha256"]}
    deltas = tmp_path / "deltas.safetensors"
    save_file({"delta": torch.tensor([[.1]])}, deltas)
    delta_pin = {"path": str(deltas), "sha256": digest(deltas)}
    proposal = pin("proposal.json", {"contract": source, "proposal_deltas_sha256": delta_pin["sha256"]})
    result = pin("guard-result.json", {"contract": source, "admit_optimizer_validation": admitted,
        "unsupported_styles": [], "styles_passed": int(admitted), "styles_proposed": 1,
        "proposal_sha256": proposal["sha256"], "rows": {"sad": {"selected": True, "passed": admitted}}})
    register = {"guard": result, "guard_plan": plan, "proposal": proposal, "deltas": delta_pin}
    args = SimpleNamespace(registration=Path(original["path"]), out=tmp_path)
    score_calls = []

    def measure(candidates, **_):
        score_calls.append(candidates)
        torch.testing.assert_close(candidates["guarded"], torch.tensor([[1.1]]))
        fields = (*review.PHRASE_FIELDS, "replay_code_loss")
        return {"parent": dict.fromkeys(fields, 2.), "guarded": dict.fromkeys(fields, 1.)}

    if admitted:
        review.review_waveform_conditions(args, register, contract, None, lambda _: torch.ones(1, 1), measure)
        assert len(score_calls) == 1
        assert (tmp_path / "conditions.safetensors").is_file()
    else:
        with pytest.raises(ValueError, match="complete transfer pass"):
            review.review_waveform_conditions(args, register, contract, None, lambda _: torch.ones(1, 1), measure)
        assert score_calls == []


def test_phrase_checkpoint_review_keeps_endpoint_controls_and_checks_every_gate(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from safetensors.torch import load_file
    import review_native_pitch_checkpoints as review

    parent = dict.fromkeys(review.PHRASE_FIELDS, 2.0)
    voice_fit = {**parent, "phrase_voiced_error": 1.9, "phrase_energy_error_db": 2.1}
    energy_fit = {**parent, "phrase_energy_error_db": 1.8, "pitch_mae_st": 2.1}
    left = {"name": "voice", "sha256": "a"}
    right = {"name": "energy", "sha256": "b"}
    endpoints = {
        "voice": (torch.tensor([[4.0, 0.0]]), {"baseline": parent, "history": [voice_fit]}),
        "energy": (torch.tensor([[0.0, 4.0]]), {"baseline": parent, "history": [energy_fit]}),
    }
    monkeypatch.setattr(review, "endpoint_conditions", lambda item, *_: endpoints[item["name"]])
    registration = {
        "scope": "reserved phrase optimizer validation", "endpoints": [left, right],
        "fractions": [.125, .25], "parent_fit_sha256": "parent",
    }
    monkeypatch.setattr(review, "read_pinned", lambda *_: registration)
    contract = {"initial_fit_sha256": "parent", "phrase_fit_sha256": "phrase"}
    args = SimpleNamespace(checkpoint_review=None, checkpoint_review_sha256=None, out=tmp_path)

    def scores(tables):
        torch.testing.assert_close(tables["arm-2"], torch.tensor([[3.5, .5]]))
        torch.testing.assert_close(tables["arm-3"], torch.tensor([[3.0, 1.0]]))
        return {
            "parent": parent, "arm-1": voice_fit, "arm-4": energy_fit,
            "arm-2": {**dict.fromkeys(parent, 1.0), "pitch_mae_st": 2.0},
            "arm-3": dict.fromkeys(parent, 1.5),
        }

    review.run(args, contract, None, lambda _: torch.zeros((1, 2)), scores)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["best"]["fraction"] == .25
    assert [arm["admitted"] for arm in summary["review"]] == [False, False, True, False]
    torch.testing.assert_close(load_file(tmp_path / "conditions.safetensors")["global_condition"],
                               torch.tensor([[3.0, 1.0]]))

    def mismatched_scores(tables):
        return {**scores(tables), "arm-1": parent}

    with pytest.raises(ValueError, match="does not reproduce"):
        review.run(args, contract, None, lambda _: torch.zeros((1, 2)), mismatched_scores)

    registration.update(scope="fit phrase blend on registered training scripts", training_cases=["train-script"])
    fitted = tmp_path / "trained"
    fitted.mkdir()
    args.out = fitted

    def fit_and_validate(tables, *, subset=None, phase):
        if phase == "phrase-blend-training":
            assert subset == ["train-script"]
            return {**scores(tables), "arm-2": dict.fromkeys(parent, 1.0)}
        assert phase == "phrase-blend-validation"
        assert subset is None and list(tables) == ["parent", "arm-1", "arm-2", "arm-4"]
        return {"parent": parent, "arm-1": voice_fit, "arm-2": parent, "arm-4": energy_fit}

    review.run(args, contract, None, lambda _: torch.zeros((1, 2)), fit_and_validate, training_keys=["train-script"])
    summary = json.loads((fitted / "summary.json").read_text())
    assert summary["training"]["selection"]["fraction"] == .125
    assert [arm["fraction"] for arm in summary["review"]] == [0, .125, 1]
    assert summary["best"] is None
    with pytest.raises(ValueError, match="original training split"):
        review.run(args, contract, None, lambda _: torch.zeros((1, 2)), fit_and_validate, training_keys=["another-script"])


@pytest.mark.parametrize("transfer_passes", [True, False])
def test_phrase_style_mixture_probes_combined_rows_before_optimizer(tmp_path, monkeypatch, transfer_passes):
    torch = pytest.importorskip("torch")
    import review_native_pitch_checkpoints as review

    styles = ["happy", "sad"]
    registration = {
        "scope": "fit separate phrase mixtures by style", "parent_fit_sha256": "parent",
        "endpoints": [{"name": "energy", "sha256": "a"}, {"name": "pitch", "sha256": "b"}],
        "fit_by_style": {style: [f"fit-{style}"] for style in styles},
        "probe_by_style": {style: [f"probe-{style}"] for style in styles},
    }
    links = {f"{split}-{style}": {"style": style, "text_sha256": f"{split}-{style}"}
             for split in ("fit", "probe") for style in styles}
    monkeypatch.setattr(review, "read_pinned", lambda path, *_: registration if path == "plan" else {"links": links})
    warm = torch.zeros(2, 2)
    endpoint_tables = {"energy": torch.tensor([[2., 0.], [2., 0.]]),
                       "pitch": torch.tensor([[0., 2.], [0., 2.]])}
    monkeypatch.setattr(review, "endpoint_conditions", lambda item, *_: (endpoint_tables[item["name"]], {}))
    monkeypatch.setattr(review, "verify_phrase_controls", lambda *_: None)
    target = torch.tensor([[2., 0.], [0., 2.]])
    phases = []

    def score(tables, *, subset=None, phase, allow_unmeasured_pitch=False):
        phases.append(phase)
        assert allow_unmeasured_pitch is (phase == "phrase-style-selection")
        if phase == "phrase-style-selection":
            assert len(subset) == 1 and subset[0].startswith("fit-")
            indices = [styles.index(links[subset[0]]["style"])]
        else:
            torch.testing.assert_close(tables["fitted"], target)
            indices = [0, 1]
            if phase == "phrase-style-transfer":
                assert subset == ["probe-happy", "probe-sad"]
            else:
                assert phase == "phrase-style-validation" and subset is None and transfer_passes
        metrics = {name: dict.fromkeys(review.PHRASE_FIELDS, 1.0 + float((table[indices] - target[indices]).square().mean()))
                   for name, table in tables.items()}
        if subset == ["fit-sad"]:
            for measured in metrics.values():
                measured.pop("pitch_mae_st")
        if phase == "phrase-style-transfer" and not transfer_passes:
            metrics["fitted"]["phrase_energy_error_db"] = metrics["parent"]["phrase_energy_error_db"]
        return metrics

    contract = {"styles": styles, "initial_fit_sha256": "parent", "phrase_fit_sha256": "phrase",
                "registration_sha256": "pairs"}
    args = SimpleNamespace(checkpoint_review="plan", checkpoint_review_sha256="pin", registration="pairs", out=tmp_path)
    review.run(args, contract, None, lambda _: warm, score, training_keys=links)
    result = json.loads((tmp_path / "summary.json").read_text())
    assert result["style_selection"]["happy"]["weights"] == [1., 0.]
    assert result["style_selection"]["sad"]["weights"] == [0., 1.]
    assert "pitch_mae_st" not in result["style_selection"]["sad"]["fields"]
    assert result["training_transfer"]["admitted"] is transfer_passes
    assert ("phrase-style-validation" in phases) is transfer_passes
    assert (result["best"] is not None) is transfer_passes


def test_absolute_pitch_supervision_keeps_validation_loss_and_metrics(monkeypatch):
    torch = pytest.importorskip("torch")
    import native_delivery_pitch as pitch

    anchor = SimpleNamespace(target_st=torch.tensor([.0, .0]), reference_st=torch.zeros(2))
    predicted = torch.tensor([.25, -.50], requires_grad=True)
    monkeypatch.setattr(pitch, "render_relative_pitch", lambda *_args, **_kw: predicted)
    baseline, original = pitch.pitch_loss(None, anchor, predicted, training=False)
    measured, validation = pitch.pitch_loss(None, anchor, predicted, training=False, absolute_error=True)
    training, metrics = pitch.pitch_loss(None, anchor, predicted, training=True, absolute_error=True)
    torch.testing.assert_close(measured, baseline)
    torch.testing.assert_close(validation["pitch_error_sum_st"], original["pitch_error_sum_st"])
    torch.testing.assert_close(metrics["pitch_error_sum_st"], original["pitch_error_sum_st"])
    torch.testing.assert_close(training, predicted.abs().mean() * pitch.PITCH_LOSS_WEIGHT / pitch.PITCH_SCALE_ST)
    slope, = torch.autograd.grad(training, predicted)
    torch.testing.assert_close(slope, predicted.sign() * pitch.PITCH_LOSS_WEIGHT / (2 * pitch.PITCH_SCALE_ST))


def test_contextual_cue_measurement_protects_words_on_both_clocks():
    reference = ["we", "should", "try", "again"]
    ctc = {0: {"end_s": .2}, 1: {"end_s": .42}, 2: {"start_s": .9}, 3: {"start_s": 1.1}}
    whisper = {0: {"end_s": .22}, 1: {"end_s": .48}, 2: {"start_s": .94}, 3: {"start_s": 1.12}}
    gap, status = protected_gap(reference, (ctc, whisper), 2, 1.4)
    assert status is None
    assert gap == pytest.approx((.52, .86))
    audio = np.zeros((1400, 1))
    audio[340:500] = .8
    audio[600:720] = .2
    audio[900:1100] = .8
    assert acoustic_window(audio, 1000, gap) == {
        "start_s": .60, "end_s": .72, "active_frames": 6, "reaches_window_edge": False,
    }
    assert protected_gap(reference, (ctc, {0: whisper[0], 1: whisper[1]}), 2, 1.4) == (
        None, "neighbor_words_unavailable",
    )


def test_native_point_cue_preserves_contractions_and_rejects_ambiguous_boundaries():
    text = "We’ll try again."
    assert insert_cue(text, 0, "sigh") == "[sigh] We’ll try again."
    assert insert_cue(text, 1, "laughter") == "We’ll [laughter] try again."
    assert insert_cue(text, 3, "sigh") == "We’ll try again. [sigh]"
    clock = {0: {"end_s": .3}, 1: {"start_s": .7}, 2: {"start_s": 1.0}}
    assert boundary_interval(["we'll", "try", "again"], clock, 1, 1.2) == 400
    assert boundary_interval(["we'll", "try", "again"], {0: clock[0], 1: clock[1]}, 1, 1.2) is None
    assert boundary_interval(["we'll", "try", "again", "we'll"], clock, 1, 1.2) is None


def test_cue_detector_keeps_the_trailing_window_and_honors_tied_alarm_cutoffs():
    values = np.r_[np.zeros(17), np.repeat(.8, 3)]
    cut = alarm_cutoff(values, .1)
    assert cut > .8 and np.count_nonzero(values >= cut) == 0
    distinct = np.linspace(0, 1, 20)
    assert np.count_nonzero(distinct >= alarm_cutoff(distinct, .1)) == 2
    vector = np.sin(np.arange(16_000) / 12) * .1
    observation, intervals, peak = features(vector, 16_000)
    assert len(observation) == len(intervals) == len(peak)
    assert intervals[-1][1] >= .99
    assert np.isfinite(observation).all()


def test_cue_boundary_worksheet_keeps_the_proposal_in_the_organizer_key():
    worksheet = controls({"id": "cue-01", "file": "audio/cue-01.wav", "duration_s": 7.5,
                          "expected_cue": "laughter", "protected_gap_s": [2.1, 4.3], "text": "Private transcript"})
    assert 'src="audio/cue-01.wav"' in worksheet
    assert 'value="laughter" selected' not in worksheet
    assert "Proposed location" not in worksheet
    assert "2.10" not in worksheet and "4.30" not in worksheet
    assert "Private transcript" not in worksheet


def test_cue_boundary_targets_require_two_agreed_nonoverlapping_judgments():
    case = {"expected_cue": "sigh"}
    first = {"event": "sigh", "overlap": "no", "interval_s": [.62, 1.11]}
    second = {"event": "sigh", "overlap": "no", "interval_s": [.65, 1.14]}
    result = adjudicate(case, [first, second], .1)
    assert result["status"] == "agreed_nonoverlapping_interval"
    assert result["duration_s"] == pytest.approx(.49)
    assert adjudicate(case, [first, None], .1)["status"] == "pending_independent_judgments"
    assert adjudicate(case, [first, {**second, "overlap": "yes"}], .1)["status"] == "review_identity_overlap_or_extent"
    assert adjudicate(case, [first, {**second, "interval_s": [.8, 1.14]}], .1)["status"] == "review_boundary_disagreement"


def test_plain_cue_control_requires_two_no_event_judgments():
    case = {"expected_cue": "none"}
    plain = {"event": "none", "overlap": None}
    assert adjudicate(case, [plain, plain], .1) == {"status": "agreed_no_event"}
    assert adjudicate(case, [plain, None], .1)["status"] == "pending_independent_judgments"
    assert adjudicate(case, [plain, {"event": "unclear"}], .1)["status"] == "review_identity_overlap_or_extent"


def test_independent_phrase_recognizers_preserve_first_word_and_agreed_tail_edits():
    result = edit_views("Start here", {"transcript": "Start here again", "word_edits": 1}, "BEGIN HERE AGAIN")
    assert result["first_word"] == {"whisper": True, "ctc": False}
    assert result["agreed_edits"] == [{"region": "tail", "edit": "insert", "reference_index": 2,
                                        "reference": None, "transcript": "again"}]
    with pytest.raises(ValueError, match="original word error count"):
        edit_views("Start here", {"transcript": "Start here again", "word_edits": 0}, "BEGIN HERE AGAIN")


def test_directed_description_requires_agreed_words_in_original_audio():
    reply = "*(a quiet inhale)* Now we can open the shutters."
    reference = "Now we can open the shutters."
    ctc = "QUIET INHALE NOW WE CAN OPEN THE SHUTTERS"
    assert opening_description(reply, reference, {"ctc": ctc, "whisper": f"Quiet inhale. {reference}"})["heard_on_both"]
    assert not opening_description(reply, reference, {"ctc": ctc, "whisper": reference})["heard_on_both"]
    assert not opening_description("[breath] " + reference, reference, {"ctc": ctc})["present"]


def test_delivery_clock_can_align_a_spoken_digit_span_with_one_recognized_word():
    pytest.importorskip("librosa")
    from score_phosphor_local_delivery import locate

    case = {"text": "The code was three seven two before she left.", "focus": "three seven two"}
    observations = [
        {"word": word, "start_s": start, "end_s": stop}
        for word, start, stop in (("was", .2, .29), ("372", .31, .81), ("before", .85, 1.13))
    ]
    match = locate(case, observations)
    assert match["focus"] == (.31, .81)
    assert match["neighbors"] == [(.2, .29), (.85, 1.13)]
    assert locate(case, observations * 2) is None


def test_causal_spectral_residual_preserves_quiet_frames_and_frame_power_offset():
    pytest.importorskip("librosa")
    torch = pytest.importorskip("torch")
    from fit_native_whisper_spectrum import apply_adapter

    original = torch.tensor([[1., 2., -9.], [2., 3., -8.], [3., 4., -7.]])
    coefficient = np.full((3, 6), .2)
    coefficient[0, 3] = 1.2
    weights = {"coef": coefficient, "bias": np.array([2., -1., -1.])}
    adapted = apply_adapter(original, weights, .8, 5.)
    torch.testing.assert_close(adapted.mean(dim=0), original.mean(dim=0))
    assert torch.equal(adapted[:, -1], original[:, -1])
    assert (adapted - original).abs().max() <= .800001
    assert torch.equal(adapted[:, :2], apply_adapter(original[:, :2], weights, .8, 5.))
    loud_tail = torch.cat((original, torch.full((3, 1), 12.)), dim=1)
    causal = apply_adapter(original, weights, .8, 5., causal_floor=-9.5)
    assert torch.equal(causal, apply_adapter(loud_tail, weights, .8, 5., causal_floor=-9.5)[:, :3])
    assert torch.equal(original, apply_adapter(original, weights, .8, 5., strength=0., causal_floor=-9.5))


def test_whisper_streaming_state_keeps_history_through_zero_strength_and_empty_packets():
    torch = pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    from fit_native_whisper_spectrum import SpectralStreamState, apply_adapter

    original = torch.tensor([[1., 2., -6., 4.], [3., 5., -6., 2.], [2., 3., -6., 3.]])
    rng = np.random.default_rng(5)
    weights = {"coef": rng.normal(size=(3, 6)), "bias": rng.normal(size=3)}
    base = apply_adapter(original, weights, .8, 5., causal_floor=-9.5, state=SpectralStreamState())
    state = SpectralStreamState()
    first = apply_adapter(original[:, :2], weights, .8, 5., strength=0., causal_floor=-9.5, state=state)
    empty = apply_adapter(original[:, :0], weights, .8, 5., causal_floor=-9.5, state=state)
    second = apply_adapter(original[:, 2:], weights, .8, 5., causal_floor=-9.5, state=state)

    assert torch.equal(first, original[:, :2])
    assert empty.shape == (3, 0)
    assert torch.equal(second, base[:, 2:])
    assert torch.equal(second[:, :1], original[:, 2:3])


def test_whisper_spectral_projection_matches_single_frame_and_batched_packets():
    torch = pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    from fit_native_whisper_spectrum import SpectralStreamState, apply_adapter

    rng = np.random.default_rng(12)
    original = torch.from_numpy(rng.normal(size=(80, 20)).astype(np.float32))
    weights = {"coef": rng.normal(size=(80, 160)).astype(np.float32), "bias": rng.normal(size=80).astype(np.float32)}
    expected = apply_adapter(original, weights, 2., 5., causal_floor=-9.5, state=SpectralStreamState())
    state = SpectralStreamState()
    streamed = torch.cat([apply_adapter(frame, weights, 2., 5., causal_floor=-9.5, state=state)
                          for frame in original.split(1, dim=1)], dim=1)

    assert torch.equal(streamed, expected)


def test_whisper_voicing_texture_history_is_exact_across_packet_boundaries():
    from whisper_guard_features import HISTORY_FRAMES, band_texture, with_history

    rng = np.random.default_rng(41)
    texture = band_texture(rng.normal(size=(29, 160)).astype(np.float32))
    for frames in HISTORY_FRAMES:
        expected, _ = with_history(texture, frames)
        for width in (1, 3, 12):
            history = None
            chunks = []
            for start in range(0, len(texture), width):
                projected, history = with_history(texture[start:start + width], frames, history)
                chunks.append(projected)
            assert np.array_equal(np.concatenate(chunks), expected)
        assert np.array_equal(expected[:, :176], texture)


def test_whisper_relative_envelope_is_causal_and_ignores_inactive_frames():
    from whisper_guard_features import EnvelopeState, difference

    shapes = np.array([[10., -10.], [1., -1.], [3., -3.], [-10., 10.], [4., -4.]], dtype=np.float32)
    levels = np.array([-10., -1., -1., -10., -1.])
    whole = difference(shapes, levels, .5, -9.5, 5., EnvelopeState())
    state = EnvelopeState()
    pieces = [difference(shapes[start:end], levels[start:end], .5, -9.5, 5., state)
              for start, end in ((0, 2), (2, 4), (4, 5))]
    assert np.array_equal(whole, np.concatenate(pieces))
    assert np.array_equal(whole, [[0., 0.], [0., 0.], [2., -2.], [0., 0.], [2., -2.]])


def test_ravdess_grade_order_requires_two_supported_intervals():
    from prepare_ravdess_listener_grades import permutation_p, rank_group

    low, middle, high = [1] * 10, [3] * 10, [5] * 10
    assert permutation_p(low, high) == pytest.approx(2 / 184756)
    rows = [{"file": name, "matched_intensity": ratings}
            for name, ratings in (("A", low), ("B", middle), ("C", middle), ("D", high))]
    chosen, pairs = rank_group(rows)
    names, steps = chosen
    assert names == ("A", "B", "D")
    assert all(step["gap"] == 2 and step["holm_p"] < 0.05 for step in steps)
    assert len(pairs) == 6
    rows[-1]["matched_intensity"] = middle
    assert rank_group(rows)[0] is None


def test_ravdess_ordinal_fit_counts_ties_and_preserves_rating_direction():
    from fit_ravdess_listener_readout import fit
    from fit_ravdess_ordinal_strength import stronger_probability

    assert stronger_probability([1, 3], [2, 3]) == .625
    assert stronger_probability([2, 3], [1, 3]) == .375
    rows = [{"actor": actor, "style": "anger"} for actor in (1, 2, 3)]
    values = np.array([[1.], [2.], [3.]])
    probabilities = np.array([.625, .875, .75])
    coefficients = fit(rows, values, probabilities)
    assert coefficients[0] > 0
    np.testing.assert_allclose(fit(rows, values, 1 - probabilities), -coefficients)
    np.testing.assert_allclose(fit(rows, values, np.full(3, .5)), [0.])


def test_paced_reading_pairs_use_the_same_script_and_nearest_annotated_control(tmp_path):
    from prepare_paced_reading_source import nearest_pairs, quiet_takes

    specifications = [
        ("0001", "normal", "120000", "nature", None),
        ("0002", "normal", "120400", "nature", None),
        ("0003", "slow", "120350", "nature", None),
        ("0004", "normal", "120349", "technology", None),
        ("0005", "normal", "120351", "nature", "Exaggerated style"),
        ("0006", None, "120350", "nature", None),
        ("0007", "fast", "120002", "nature", None),
    ]
    rows = []
    for name, pace, time, script, note in specifications:
        row = {"id": name, "audio": f"audio/{name}.wav", "sample_file": f"{script}.txt",
               "recorded_at": f"20251209_{time}"}
        if pace:
            row["annotations"] = {"pace": pace, "background_noise": "none", "mic_distance": "normal", "notes": note}
        rows.append(row)
    metadata = tmp_path / "metadata.jsonl"
    metadata.write_text("\n".join(map(json.dumps, rows)))
    assert [(neutral["id"], directed["id"]) for neutral, directed in nearest_pairs(quiet_takes(metadata))] == [
        ("0002", "0003"), ("0001", "0007")]


def test_pacing_directions_preserve_numerical_ties():
    from score_paced_reading_source import delta_direction

    assert delta_direction(-1e-14) == delta_direction(1e-14) == 0
    assert delta_direction(-.02) == -1
    assert delta_direction(.02) == 1


def test_natural_pacing_selection_requires_both_clocks_at_later_gaps():
    from fit_natural_pace_targets import advancement

    metrics = {
        "stock": {"all": {"ctc": .6, "whisper": .4}, "later": {"ctc": .7, "whisper": .5}},
        "ordinary_median": {"all": {"ctc": .4, "whisper": .36}, "later": {"ctc": .5, "whisper": .42}},
        "text_context": {"all": {"ctc": .2, "whisper": .2}, "later": {"ctc": .4, "whisper": .5}},
    }
    assert advancement(metrics) == "ordinary_median"
    metrics["ordinary_median"]["all"]["whisper"] = .45
    assert advancement(metrics) is None


def test_pacing_quiet_run_is_bounded_to_the_measured_interval():
    from audit_pacing_clock_disagreement import quiet_run

    signal = np.r_[np.ones(100), np.zeros(300), np.ones(100)]
    assert quiet_run(signal, 1000, .205, .39) == {"-25": 180., "-30": 180., "-35": 180.}


def test_pacing_clock_diagnostic_reports_common_denominators():
    from compare_pacing_recognizers import summarize

    rows = [
        {"gap_seconds": {"ctc": .4, "whisper": 0., "parakeet": .3, "whisper-vad": .28},
         "original_zero_gap_disagreement": True},
        {"gap_seconds": {"ctc": .4, "whisper": 0., "parakeet": None, "whisper-vad": .32},
         "original_zero_gap_disagreement": True},
    ]
    result = summarize(rows)
    assert result["common_whisper_comparisons"] == 1
    assert result["common_whisper_parakeet_median_difference_ms"] == {"whisper": 300., "whisper-vad": 20.}
    assert result["diagnostic_gaps_at_disagreements"]["parakeet"]["measured"] == 1
    assert result["diagnostic_gaps_at_disagreements"]["whisper-vad"]["at_least_250_ms"] == 2


def test_whisper_forecast_counts_fresh_recordings_for_each_voice_and_clock(tmp_path):
    from observe_whisper_comparison import progress, recording_totals

    for voice, ctc, whisper in (("default", 3, 2), ("enrolled", 1, 0)):
        bank = tmp_path / voice
        bank.mkdir()
        (bank / "word-clock-reuse.json").write_text(json.dumps({"clocks": {
            "ctc": {"fresh": list(range(ctc))}, "whisper": {"fresh": list(range(whisper))},
        }}))
    assert recording_totals(tmp_path, ("default", "enrolled"), 4, fresh_only=True) == {
        ("default", "ctc"): 3, ("default", "whisper"): 2, ("enrolled", "ctc"): 1, ("enrolled", "whisper"): 0,
    }
    assert progress(tmp_path / "enrolled", "whisper", 0, fresh_only=True) == (0, "done")


def test_whisper_continuity_resets_at_the_next_active_span():
    from fit_whisper_voicing_continuity import continuity

    scores = np.array([2., 0., -2., 0., 0.])
    active = np.array([True, True, False, True, True])
    start = np.array([True, False, True, True, False])
    parameters = {"prior": .5, "enter": .2, "retain": .8}
    assert np.array_equal(continuity(scores, active, start, parameters, 0.), scores)
    adjusted = continuity(scores, active, start, parameters, 1.)
    assert adjusted[1] > 0.
    np.testing.assert_allclose(adjusted[[0, 2, 3, 4]], scores[[0, 2, 3, 4]])


def test_whisper_calibration_preserves_recall_in_each_fitting_voice():
    from audit_whisper_voice_calibration import threshold_for_scores

    scores = np.r_[np.arange(20), -10_000, np.arange(-10, 10), -20_000]
    voices = np.repeat(["first", "second"], 21)
    labels = np.tile(np.r_[np.ones(20, dtype=bool), False], 2)

    thresholds = threshold_for_scores(scores, labels, voices)

    assert thresholds == {"first": 1.0, "second": -9.0}
    for voice in thresholds:
        assert (scores[(voices == voice) & labels] >= min(thresholds.values())).mean() >= .95


def test_whisper_balanced_weights_preserve_mass_for_each_voice():
    from fit_whisper_balanced_calibration import frame_weights

    data = SimpleNamespace(
        scripts=np.array(["a", "a", "a", "a", "b", "b", "c", "c", "c"]),
        voices=np.array(["first"] * 6 + ["second"] * 3),
        truth=np.array([True, True, True, False, True, False, False, False, True]),
        steady=np.array([False, True, True, False, True, True, False, True, True]),
    )

    weights = frame_weights(data, boundary_weight=1.5)

    for voice, label_mass in (("first", 1.0), ("second", .5)):
        for label in (True, False):
            assert weights[(data.voices == voice) & (data.truth == label)].sum() == pytest.approx(label_mass)
    assert weights[0] / weights[1] == pytest.approx(1.5)
    assert weights[6] / weights[7] == pytest.approx(1.5)


def test_whisper_tail_weight_targets_opposite_ends_without_changing_label_mass():
    from fit_whisper_tail_calibration import emphasize_tails

    data = SimpleNamespace(
        voices=np.repeat(["first", "second"], 8),
        truth=np.tile([True] * 4 + [False] * 4, 2),
    )
    scores = np.r_[np.tile(np.arange(4), 2), np.tile(np.arange(4) + 10, 2)]
    base = np.repeat([.25, .5], 8)

    weights = emphasize_tails(data, scores, base)

    np.testing.assert_allclose(weights.reshape(4, 4).sum(axis=1), [1., 1., 2., 2.])
    np.testing.assert_allclose(weights[[0, 7, 8, 15]], 2. * weights[[1, 6, 9, 14]])


def test_whisper_periodicity_uses_original_mel_centers_and_waveform_structure():
    from audit_whisper_periodicity import MEL_HOP, RATE, waveform_evidence

    samples = np.arange(MEL_HOP * 14)
    tone = np.sin(2. * np.pi * 180. * samples / RATE)
    noise = np.random.default_rng(3).normal(size=samples.size)
    delayed = np.r_[np.zeros(MEL_HOP), tone[:-MEL_HOP]]

    regular, level = waveform_evidence(tone)
    irregular, _ = waveform_evidence(noise)
    _, delayed_level = waveform_evidence(delayed)

    assert regular.shape == irregular.shape == level.shape == (14,)
    assert regular[3:-3].min() > .85
    assert irregular[3:-3].max() < .2
    np.testing.assert_allclose(delayed_level[1:10] - delayed_level[7], level[:9] - level[6], atol=1e-7)


def test_whisper_local_pitch_peak_distinguishes_repetition_from_linear_trend():
    from audit_whisper_pitch_range import MEL_HOP, RATE, local_pitch_peak

    samples = np.arange(MEL_HOP * 14)
    tone = np.sin(2. * np.pi * 180. * samples / RATE)
    trend = samples / samples[-1]

    strength, frequency = local_pitch_peak(tone + trend)
    trend_strength, _ = local_pitch_peak(trend)

    assert strength[3:-3].min() > .85
    np.testing.assert_allclose(frequency[3:-3], 180., atol=3.)
    assert trend_strength[3:-3].max() < 1e-6


def test_whisper_peak_agreement_weights_keep_each_recording_in_the_fit():
    from fit_whisper_peak_calibration import agreement_weights

    frames = SimpleNamespace(
        scripts=np.array([1, 1, 1, 2, 2, 2]),
        voices=np.repeat("voice", 6),
        truth=np.array([True, True, False, True, False, False]),
    )
    weights = agreement_weights(frames, np.array([.9, .1, .1, .1, .9, .1]))

    assert (weights > 0.).all()
    np.testing.assert_allclose(weights.reshape(2, 3).sum(axis=1), [1., 1.])
    assert weights[0] == pytest.approx(weights[2])
    assert weights[0] > weights[1]
    assert weights[5] > weights[4]


def test_whisper_timing_distinguishes_utterance_onset_from_new_active_spans():
    from fit_whisper_timing_calibration import timing_masks

    active = np.r_[False, False, np.ones(11, dtype=bool), False, True, True, True, True]
    timing = timing_masks(active)

    np.testing.assert_array_equal(np.flatnonzero(active & timing["utterance-onset"]), np.arange(2, 12))
    np.testing.assert_array_equal(np.flatnonzero(active & timing["span-onset"]), [2, 3, 4, 14, 15, 16])


def test_whisper_envelope_peak_release_recovers_on_the_same_frame_across_packets():
    from whisper_guard_features import EnvelopeState, difference

    shapes = np.arange(5, dtype=np.float32)[:, None]
    levels = np.array([0., -4., -4., -4., -4.])

    unchanged = difference(shapes, levels, .5, -8., 2., EnvelopeState())
    released = difference(shapes, levels, .5, -8., 2., EnvelopeState(), peak_release=1.)
    packet_state = EnvelopeState()
    first = difference(shapes[:2], levels[:2], .5, -8., 2., packet_state, peak_release=1.)
    final = difference(shapes[2:], levels[2:], .5, -8., 2., packet_state, peak_release=1.)

    np.testing.assert_array_equal(unchanged, np.zeros_like(shapes))
    np.testing.assert_array_equal(released[:3, 0], [0., 0., 2.])
    np.testing.assert_array_equal(released, np.concatenate((first, final)))


def test_whisper_nonlinear_export_preserves_scores_across_packet_sizes():
    import torch
    from sklearn.preprocessing import StandardScaler

    from fit_whisper_nonlinear_guard import VoicingNet, portable_logits, portable_parameters

    data = np.random.default_rng(14).normal(2., .25, size=(15, 7)).astype(np.float32)
    scale = StandardScaler().fit(data)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20)
        candidate = VoicingNet(7, 8)
    with torch.no_grad():
        expected = candidate(torch.from_numpy(scale.transform(data))).numpy()

    exported = portable_parameters(candidate, scale)
    actual = portable_logits(data, exported)
    packet_scores = np.concatenate([portable_logits(chunk, exported) for chunk in np.array_split(data, 5)])

    np.testing.assert_allclose(actual, expected, atol=2e-6)
    np.testing.assert_array_equal(actual, packet_scores)


def test_whisper_tail_alignment_uses_only_voiced_scores_from_each_fitting_speaker():
    import torch

    from fit_whisper_nonlinear_guard import voiced_tail_penalty

    speaker = torch.tensor([0] * 9 + [1] * 9)
    voiced = torch.tensor(([True] * 8 + [False]) * 2)
    logits = torch.cat((torch.arange(9.), torch.arange(9.)))
    logits[8] = 100.
    logits[17] = -100.
    assert voiced_tail_penalty(logits, voiced, speaker).item() == pytest.approx(0.)

    shifted = (logits + 2. * speaker).requires_grad_()
    penalty = voiced_tail_penalty(shifted, voiced, speaker)
    penalty.backward()

    assert penalty.item() > 0.
    assert shifted.grad[voiced & (speaker == 0)].sum() < 0.
    assert shifted.grad[voiced & (speaker == 1)].sum() > 0.
    assert torch.equal(shifted.grad[~voiced], torch.zeros(2))


def test_whisper_nonlinear_hysteresis_holds_voicing_and_resets_at_quiet_spans():
    from fit_whisper_nonlinear_hysteresis import hysteresis

    scores = np.array([.2, -.15, .4, -.2, .2, -.35, -.4])
    active = np.array([True, True, False, True, True, True, True])
    start = np.array([True, False, True, True, False, False, False])

    all_frames, _ = hysteresis(scores, active, start, 0., .1, .35)
    first, carry = hysteresis(scores[:3], active[:3], start[:3], 0., .1, .35)
    final, _ = hysteresis(scores[3:], active[3:], start[3:], 0., .1, .35, carry)

    np.testing.assert_array_equal(all_frames, [True, True, True, False, True, True, False])
    assert not carry
    np.testing.assert_array_equal(all_frames, np.concatenate((first, final)))


def test_whisper_recall_audit_respects_boundaries_in_the_full_mel_clock():
    from audit_whisper_hysteresis_errors import location_counts

    frames = SimpleNamespace(truth=np.ones(13, dtype=bool), eligible=np.ones(13, dtype=bool),
                             start=np.r_[True, np.zeros(9, dtype=bool), True, False, False])
    opened = np.ones(13, dtype=bool)
    opened[[1, 4, 8, 10]] = False

    assert location_counts(frames, opened) == {
        "short_run": {"frames": 3, "missed": 1}, "onset": {"frames": 3, "missed": 1},
        "offset": {"frames": 3, "missed": 1}, "interior": {"frames": 4, "missed": 1},
    }


def test_whisper_score_trend_uses_only_the_previous_active_frame_across_packets():
    from fit_whisper_nonlinear_hysteresis import trend_scores

    scores = np.array([-1., .5, -2.5, 3., .3, .4])
    active = np.array([True, True, True, False, True, True])
    start = np.array([True, False, False, True, True, False])

    rising, _ = trend_scores(scores, active, start, "rising")
    signed, _ = trend_scores(scores, active, start, "signed")
    first, carry = trend_scores(scores[:2], active[:2], start[:2], "signed")
    second, carry = trend_scores(scores[2:4], active[2:4], start[2:4], "signed", carry)
    last, _ = trend_scores(scores[4:], active[4:], start[4:], "signed", carry)

    np.testing.assert_allclose(rising, [-1., 1.25, -2.5, 3., .3, .45])
    np.testing.assert_allclose(signed, [-1., 1.25, -3.5, 3., .3, .45])
    assert carry is None
    np.testing.assert_array_equal(signed, np.concatenate((first, second, last)))


def test_whisper_score_history_retains_its_window_across_packets_and_clears_on_silence():
    from fit_whisper_nonlinear_hysteresis import trend_scores

    scores = np.array([-1., -.5, 0., .5, 3., .5, 1.])
    active = np.array([True, True, True, True, False, True, True])
    start = np.array([True, False, False, False, True, True, False])
    full, _ = trend_scores(scores, active, start, "rising-60ms")
    first, carry = trend_scores(scores[:2], active[:2], start[:2], "rising-60ms")
    middle, carry = trend_scores(scores[2:5], active[2:5], start[2:5], "rising-60ms", carry)
    tail, _ = trend_scores(scores[5:], active[5:], start[5:], "rising-60ms", carry)

    assert carry is None
    np.testing.assert_allclose(full, [-1., -.25, .375, 1., 3., .5, 1.25])
    np.testing.assert_array_equal(full, np.concatenate((first, middle, tail)))


def test_whisper_onset_supervision_labels_the_start_of_each_contiguous_voiced_run():
    from fit_whisper_nonlinear_hysteresis import voiced_onset_classes

    frames = SimpleNamespace(
        truth=np.array([True, True, True, True, True, True, True, True, True, True, False, True]),
        eligible=np.array([True, True, True, True, True, True, True, False, True, True, True, True]),
        start=np.array([True, False, False, False, False, True, False, False, False, False, False, False]),
    )

    np.testing.assert_array_equal(voiced_onset_classes(frames), [1, 1, 1, 2, 2, 1, 1, 0, 1, 1, 0, 1])


def test_whisper_opening_phone_loss_keeps_the_original_whole_utterance_score():
    from whisper_lexical_targets import lexical_score

    posterior = np.array([[.2, .8], [.2, .8], [.9, .1], [.8, .2]])
    opening = (0, 2, ("N",), ((1,),))
    ending = (2, 4, ("N",), ((1,),))

    whole, early = lexical_score([opening, ending], 0, 4, opening_indices=[0])(posterior)

    assert whole == pytest.approx(lexical_score([opening, ending], 0, 4)(posterior))
    assert early == pytest.approx(lexical_score([opening], 0, 4)(posterior))
    assert early < whole


def test_whisper_direction_plan_keeps_the_original_spectral_radius():
    from fit_whisper_phone_objective import band_basis, planned_directions

    basis = band_basis()
    direction = [0., .5, 0., 0., -.5, 0.]
    valid = {"radius": .04, "directions": [direction]}

    np.testing.assert_array_equal(planned_directions(valid, basis).numpy(), [direction])
    with pytest.raises(ValueError, match="spectral update bound"):
        planned_directions({**valid, "directions": [[0., 1., 0., 0., -1., 0.]]}, basis)


def test_whisper_opening_contrast_preserves_norm_and_native_packet_boundaries():
    import torch

    from fit_native_whisper_spectrum import OpeningContrast, OpeningContrastProfile, SpectralStreamState, adapter_change, apply_adapter

    rng = np.random.default_rng(6)
    weights = {"bias": rng.normal(0., .03, size=80), "coef": rng.normal(0., .002, size=(80, 160))}
    mel = torch.as_tensor(rng.normal(0., .8, size=(80, 14)), dtype=torch.float32)
    mel[:, :2] = -12.
    mel[:, 4] = -12.
    contrast = OpeningContrast(7, (.06, -.06))
    profile = OpeningContrastProfile(7, (.375, .75), ((.06, -.06), (.06, .06)))
    assert profile.at_strength(.375) == contrast
    assert profile.at_strength(.75) == OpeningContrast(7, (.06, .06))
    assert profile.at_strength(.5625) == OpeningContrast(7, (.06, 0.))

    def options():
        return {"causal_floor": -9.5, "state": SpectralStreamState()}

    parent = adapter_change(mel, weights, 1.5, 5., **options())
    changed = adapter_change(mel, weights, 1.5, 5., opening=contrast, **options())
    assert not torch.equal(changed[:, 2:9], parent[:, 2:9])
    assert torch.equal(changed[:, 9:], parent[:, 9:])
    assert not changed[:, [0, 1, 4]].any()
    torch.testing.assert_close(changed.norm(dim=0), parent.norm(dim=0), atol=1e-12, rtol=1e-12)
    torch.testing.assert_close(changed.mean(dim=0), torch.zeros(14, dtype=changed.dtype), atol=1e-12, rtol=0.)
    assert changed.abs().max() <= 1.5

    for strength in (0., .375, .5625, .75):
        opening = profile.at_strength(strength)
        full = apply_adapter(mel, weights, 1.5, 5., strength=strength, opening=opening, **options())
        streaming = options()
        packets = [apply_adapter(chunk, weights, 1.5, 5., strength=strength, opening=opening, **streaming)
                   for chunk in mel.split(3, dim=-1)]
        assert torch.equal(full, torch.cat(packets, dim=-1))
        if strength == 0.:
            assert torch.equal(full, mel)


def test_whisper_phonation_gain_preserves_packet_boundaries_and_guard():
    import torch

    from fit_native_whisper_spectrum import SpectralStreamState, adapter_change, apply_adapter
    from whisper_phonation_gain import WhisperPhonationGain

    rng = np.random.default_rng(4)
    mel = torch.as_tensor(rng.normal(size=(80, 17)), dtype=torch.float32)
    mel[:, :3] = -12.
    weights = {"coef": rng.normal(0., .03, (80, 160)), "bias": rng.normal(0., .2, 80)}
    gain = WhisperPhonationGain(rng.normal(0., .4, 16), -.4, -.5, .2, .2)
    options = {"causal_floor": -9.5, "guard": lambda context: context[:, 0] > 0}

    base = adapter_change(mel, weights, .8, 5., state=SpectralStreamState(), **options)
    full = adapter_change(mel, weights, .8, 5., state=SpectralStreamState(), phonation=gain, **options)
    state = SpectralStreamState()
    packets = [adapter_change(chunk, weights, .8, 5., state=state, phonation=gain, **options)
               for chunk in mel.split(3, dim=1)]
    assert torch.equal(full, torch.cat(packets, dim=1))
    assert not torch.equal(base, full)
    assert torch.equal(base.ne(0).any(dim=0), full.ne(0).any(dim=0))
    assert full.abs().max() <= .8 + 1e-12
    neutral = apply_adapter(mel, weights, .8, 5., strength=0., state=SpectralStreamState(), phonation=gain, **options)
    assert torch.equal(neutral, mel)


def test_whisper_joint_direction_respects_both_objectives_and_the_l1_budget():
    from probe_whisper_joint_opening_direction import minimax_direction

    gradients = np.array([[-1., .2], [.2, -1.]])
    chosen = minimax_direction(gradients, np.zeros_like(gradients))
    incompatible = np.array([[-1., 1.]])

    np.testing.assert_allclose(chosen, [.5, .5])
    assert np.abs(chosen).sum() <= 1.
    assert (chosen @ gradients < 0.).all()
    np.testing.assert_allclose(minimax_direction(incompatible, np.zeros_like(incompatible)), [0.])


def test_whisper_nonlinear_replay_matches_the_fitting_decision_and_keeps_packet_state():
    from fit_native_whisper_spectrum import SpectralStreamState, WhisperVoicingGuard, frame_context
    from whisper_guard_features import (
        BAND_TEXTURE_RELATIVE_ENVELOPE, EnvelopeState, band_texture, difference, hysteresis,
        portable_logits, trend_scores, with_history,
    )

    rng = np.random.default_rng(83)
    levels = np.array([-2., -2., -3., -8., -3., -2., -3., -3.], dtype=np.float32)
    context = frame_context(rng.normal(0., .5, (len(levels), 80)).astype(np.float32) + levels[:, None])
    gate = {
        "linear_coef": rng.normal(0., .1, 344), "linear_bias": .1,
        "hidden_coef": rng.normal(0., .1, (2, 344)), "hidden_bias": np.array([.1, .2]),
        "output_coef": np.array([.4, -.5]), "threshold": 0., "hysteresis_margins": [.1, .35],
        "score_trend": {"mode": "rising-40ms", "gain": .5, "limit": 2., "history_frames": 2},
    }
    receipt = {"feature": BAND_TEXTURE_RELATIVE_ENVELOPE, "history_frames": 4, "envelope_time_ms": 250,
               "activity_floor_log_mel": -9.5, "inactive_log_mel_margin": 5., "gate": gate}
    runtime = WhisperVoicingGuard(receipt)
    texture, _ = with_history(band_texture(context), 4)
    relative = difference(context[:, :80], levels, np.exp(-20. / 250), -9.5, 5., EnvelopeState())
    active = levels >= np.maximum(-9.5, np.maximum.accumulate(levels) - 5.)
    start = np.r_[True, ~active[:-1]] | ~active
    scores = portable_logits(np.column_stack((texture, relative)), gate)
    scored, _ = trend_scores(scores, active, start, "rising-40ms")
    expected, _ = hysteresis(scored, active, start, 0., .1, .35)

    state = SpectralStreamState()
    streamed = np.concatenate([runtime(context[a:b], levels=levels[a:b], state=state)
                               for a, b in ((0, 2), (2, 4), (4, 5), (5, 8))])

    np.testing.assert_array_equal(runtime(context, levels=levels), expected)
    np.testing.assert_array_equal(streamed, expected)
    assert expected.any() and not expected.all()


def test_esd_effort_expansion_assigns_unique_scripts_across_reader_roles():
    from register_esd_effort_expansion import allocate_scripts

    fit_one = ("train", "reader-a", "short", 1)
    fit_two = ("train", "reader-b", "short", 1)
    held = ("optimizer-validation", "reader-c", "short", 1)
    choices = {fit_one: ["shared", "fit"], fit_two: ["shared", "extra"], held: ["shared", "extra"]}
    result = allocate_scripts(choices)
    assert len(set(result.values())) == 3
    assert all(script in choices[slot] for slot, script in result.items())
    with pytest.raises(ValueError, match="Insufficient unused matched scripts"):
        allocate_scripts({slot: ["shared"] for slot in choices})


def test_expanded_effort_measurement_retains_only_fitting_targets(tmp_path, monkeypatch):
    import torch
    import prepare_expanded_esd_effort_targets as targets

    def store(path, value):
        path.write_text(json.dumps(value))
        return {"path": str(path), "sha256": digest(path)}

    run, expanded = tmp_path / "previous", tmp_path / "expanded"
    (run / "plan").mkdir(parents=True)
    (expanded / "pcm").mkdir(parents=True)
    store(expanded / "optimizer-registration.json", {"metadata_only": True})
    calibration = store(run / "calibration.json", {
        "features": ["test"], "accepted_for_native_gradient_preflight": True, "coefficients": [1.],
    })
    baseline = {"case": "old", "split": "train", "style": "happiness", "script_sha256": "old-text",
                "actor": "fit-reader", "waveform_effort_delta_db": 1.0}
    old = store(run / "targets.json", {"calibration_sha256": calibration["sha256"],
                                      "rows": [baseline, baseline | {"case": "held", "split": "validation"}]})
    plan = store(run / "plan/search.json", {
        "inputs": {"calibration": calibration, "targets": old}, "styles": ["happiness"],
        "cases": [{"id": "old"}],
    })
    takes = {}
    for style, value in (("neutral", 4), ("happiness", 7)):
        path = expanded / "pcm" / f"{style}.wav"
        path.write_bytes(bytes([value]))
        takes["fresh", style] = {"file": str(path.relative_to(expanded)), "sha256": digest(path),
                                 "script_sha256": "new-text"}
    exact = {"ctc_exact": True, "whisper_exact": True}
    verdict = {"rows": [{"case": "fresh", "reader": "fit-reader", "script_sha256": "new-text", "direction": "happiness",
                         "neutral_words": exact, "directed_words": exact, "admitted_twin_clock": True}],
               "summary": {"admitted_pairs": 1}}
    cases = {"fresh": {"speaker": "fit-reader", "script_sha256": "new-text"}}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(targets, "read_source", lambda *_: (verdict, cases, takes))
    monkeypatch.setattr(targets, "FEATURES", ["test"])
    monkeypatch.setattr(targets, "decode", lambda data: data[0])
    monkeypatch.setattr(targets, "features", lambda value: torch.tensor([value], dtype=torch.float64))
    out = expanded / "effort.json"
    targets.prepare(run, plan["sha256"], expanded, "screen-pin", out)
    result = json.loads(out.read_bytes())
    assert [row["case"] for row in result["rows"]] == ["old", "fresh-happiness"]
    assert result["rows"][1]["waveform_effort_delta_db"] == 3.0
    assert result["held_audio_accessed"] is False


def test_native_word_identity_ignores_take_labels_but_preserves_both_recognizer_inputs(tmp_path):
    from compare_native_effort_word_inputs import native_key, recognition_output

    def take(directory, name):
        directory.mkdir()
        path = directory / f"{name}.wav"
        path.write_bytes(b"same original PCM")
        checksum = digest(path)
        plan = {"trials": {name: {"source_case": "registered-a"}}}
        catalogs = {
            "ctc": {name: {
                "parent": name, "annotation": "Original words.", "speaker": "default",
                "playback": {"file": path.name, "sha256": checksum},
            }},
            "whisper": {name: {
                "id": name, "language": "en", "text": "Original words.", "file": path.name,
                "waveform_sha256": checksum,
            }},
        }
        return plan, catalogs, path

    first_plan, first_catalogs, _ = take(tmp_path / "first", "a")
    second_plan, second_catalogs, pcm = take(tmp_path / "second", "b")
    expected = native_key(tmp_path / "first", first_plan, first_catalogs, "a")
    assert native_key(tmp_path / "second", second_plan, second_catalogs, "b") == expected
    second_catalogs["ctc"]["b"]["annotation"] = "Other words."
    assert native_key(tmp_path / "second", second_plan, second_catalogs, "b") != expected
    pcm.write_bytes(b"other original PCM")
    with pytest.raises(ValueError, match="WAV changed"):
        native_key(tmp_path / "second", second_plan, second_catalogs, "b")
    assert recognition_output({"parent": "b", "file": "b.wav", "decoded": "Original words"}, "ctc") == {
        "decoded": "Original words",
    }


def test_whisper_word_clock_reuse_checks_pcm_and_keeps_both_decode_sources(tmp_path):
    from reuse_native_word_clocks import CLOCKS, merge, prepare

    def put(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    source, target = (tmp_path / name for name in ("prior", "candidate"))
    for root, directed in ((source, b"old candidate"), (target, b"new candidate")):
        root.mkdir()
        clips = {"neutral": b"same recording", "directed": directed}
        for identity, audio in clips.items():
            (root / f"{identity}.wav").write_bytes(audio)
        put(root / "native-ctc.json", {"review": [
            {"parent": identity, "annotation": "Keep the words.",
             "playback": {"file": f"{identity}.wav", "sha256": digest(root / f"{identity}.wav")}}
            for identity in clips]})
        put(root / "native-whisper.json", {"cases": [
            {"id": identity, "text": "Keep the words.", "file": f"{identity}.wav",
             "waveform_sha256": digest(root / f"{identity}.wav")} for identity in clips]})
    decision = source / "pilot-decision.json"
    put(decision, {"audio_tracks": 2})
    for clock in CLOCKS.values():
        put(source / clock["score"], {
            **dict.fromkeys(clock["config"], "pinned"),
            clock["pin"]: digest(source / clock["catalog"]),
            "rows": [{clock["id"]: identity, clock["wav"]: digest(source / f"{identity}.wav")}
                     for identity in ("neutral", "directed")],
        })
    prepare(target, source, digest(decision))
    plan = target / "word-clock-reuse.json"
    for key, clock in CLOCKS.items():
        selected = json.loads(plan.read_text())["clocks"][key]
        assert selected["reused"] == ["neutral"] and selected["fresh"] == ["directed"]
        put(target / f"new-{clock['score']}", {
            **dict.fromkeys(clock["config"], "pinned"),
            clock["pin"]: digest(target / f"new-{clock['catalog']}"),
            "rows": [{clock["id"]: "directed", clock["wav"]: digest(target / "directed.wav")}],
        })
    merge(target, source, digest(plan))
    for clock in CLOCKS.values():
        result = json.loads((target / clock["score"]).read_text())
        assert result[clock["pin"]] == digest(target / clock["catalog"])
        assert result["reused_identical_inputs"]["count"] == 1
        assert [row[clock["wav"]] for row in result["rows"]] == [
            digest(target / f"{identity}.wav") for identity in ("neutral", "directed")]


@pytest.mark.parametrize("use_opening", [False, True])
def test_native_whisper_vocoder_applies_only_new_frames_and_restores_original_mels(use_opening):
    torch = pytest.importorskip("torch")
    pytest.importorskip("sklearn")
    from fit_native_whisper_spectrum import OpeningSpectrum, SpectralStreamState, apply_adapter
    from render_native_whisper_packets import whisper_vocoder

    plan = {"max_log_mel_delta": .8, "inactive_log_mel_margin": 5., "activity_floor_log_mel": -9.5}
    original = torch.tensor([[[-12., 2., -6., 4., 1.], [-12., 5., -6., 2., 0.], [-12., 3., -6., 3., 2.]]])
    rng = np.random.default_rng(8)
    weights = {"coef": rng.normal(size=(3, 6)), "bias": rng.normal(size=3)}
    opening = OpeningSpectrum(3, {name: -value for name, value in weights.items()}) if use_opening else None
    sampled = []

    def native(_hift, windows):
        sampled.append([renderer.mel_cum[:, :, offset:].clone() for renderer, offset, _ in windows])
        return [None] * len(windows)

    emit = whisper_vocoder(native, weights, .75, plan, opening=opening)
    renderer = SimpleNamespace(mel_cum=original[:, :, :1])
    emit(None, [(renderer, 0, False)])
    assert torch.equal(renderer.mel_cum, original[:, :, :1])
    renderer.mel_cum = original[:, :, :2]
    emit(None, [(renderer, 0, False)])
    renderer.mel_cum = original
    emit(None, [(renderer, 0, False), (renderer, 2, True)])
    expected = apply_adapter(original[0], weights, .8, 5., strength=.75, causal_floor=-9.5,
                             state=SpectralStreamState(), opening=opening).unsqueeze(0)
    stock = apply_adapter(original[0], weights, .8, 5., strength=.75, causal_floor=-9.5,
                          state=SpectralStreamState()).unsqueeze(0)

    assert renderer.mel_cum is original
    assert torch.equal(sampled[0][0], expected[:, :, :1])
    assert torch.equal(sampled[1][0], expected[:, :, :2])
    assert torch.equal(sampled[2][0], expected)
    assert torch.equal(sampled[2][1], expected[:, :, 2:])
    assert torch.equal(expected[:, :, [0, 2]], original[:, :, [0, 2]])
    assert torch.equal(expected[:, :, -1], stock[:, :, -1])
    assert torch.equal(expected[:, :, 1], stock[:, :, 1]) is not use_opening


def test_fresh_phrase_component_registration_leaves_original_training_probes_out(tmp_path):
    contract = {"phrase_fit_sha256": "phrase", "initial_fit_sha256": "warm-start"}
    prior = tmp_path / "prior.json"
    prior.write_text(json.dumps({**contract, "best": None, "groups": {"train": 303, "validation": 51},
                                 "common_descent_decisions": {"apply": 303}}))
    archived = tmp_path / "archived.json"
    archived.write_text(json.dumps({"contract": contract, "rows": [{"fit_cases": list(range(i, i + 4)),
                                                                     "probe_cases": [i + 4, i + 5]}
                                                                    for i in range(0, 36, 6)]}))
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({"missed_fit": {"path": str(prior), "sha256": digest(prior)},
                                "exclude_training_gradients": {"path": str(archived), "sha256": digest(archived)}}))
    args = SimpleNamespace(**contract, phrase_group_diagnostic=plan, phrase_group_diagnostic_sha256=digest(plan),
                           phrase_group_components=True)
    assert verify_registration(args) == (None, set(range(36)))
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"contract": contract, "rows": [{"fit_cases": list(range(i, i + 4)),
                                                                  "probe_cases": [i + 4, i + 5]}
                                                                 for i in range(36, 72, 6)]}))
    registration = json.loads(plan.read_text())
    registration.update(additional_excluded_training_gradients=[{"path": str(other), "sha256": digest(other)}],
                        exclude_training_script_overlap=True)
    plan.write_text(json.dumps(registration))
    args.phrase_group_diagnostic_sha256 = digest(plan)
    links = {i: {"text_sha256": str(i)} for i in range(74)}
    links[72]["text_sha256"] = links[4]["text_sha256"]
    assert verify_registration(args, links=links) == (None, set(range(73)))


@pytest.mark.parametrize("observation_ms", [0, 40, 80, 120])
def test_emphasis_readout_uses_no_pcm_after_its_deadline(observation_ms):
    pytest.importorskip("sklearn")
    from fit_native_emphasis_residual import SAMPLE_RATE, waveform_prefix_features

    onset = int(.205 * SAMPLE_RATE)
    deadline = onset + observation_ms * SAMPLE_RATE // 1000
    original = np.sin(np.arange(SAMPLE_RATE) / 12) * .15
    changed = original.copy()
    changed[deadline:] = .99
    np.testing.assert_array_equal(
        waveform_prefix_features(original, onset, observation_ms),
        waveform_prefix_features(changed, onset, observation_ms),
    )


def test_emphasis_expansion_preserves_the_original_check_folds():
    pytest.importorskip("sklearn")
    from fit_native_emphasis_residual import EmphasisCase, fit

    base = [
        EmphasisCase(str(index), f"script-{index}", {"word_seconds": .1, "relative_rms_db": 2.},
                     {"word_seconds": .02 * index, "relative_rms_db": .3}, {}, [index],
                     [index + 1], np.asarray([.1, .2]), {})
        for index in range(6)
    ]
    expansion = [EmphasisCase("extra", "fresh", {"word_seconds": .11, "relative_rms_db": 1.},
                              {"word_seconds": .10, "relative_rms_db": .5}, {}, [2.],
                              [1.], np.asarray([.1, .3]), {})]
    original = fit(base)["word_seconds"]["predictions"]
    updated = fit(base + expansion, check_count=len(base))["word_seconds"]["predictions"]
    assert [(row["case"], row["fold"]) for row in original] == [(row["case"], row["fold"]) for row in updated]
    with pytest.raises(ValueError, match="disjoint"):
        fit(base + base[:1], check_count=len(base))


def test_pronunciation_evidence_compares_phone_hypotheses():
    from audit_pronunciation_phones import score_sequence

    vocab = {0: "<pad>", 1: "n", 2: "i", 3: "v", 4: "aɪ"}
    posterior = np.full((5, len(vocab)), .005)
    posterior[np.arange(5), [0, 1, 2, 3, 0]] = .98
    target = score_sequence(posterior, vocab, 0, ["N", "IY", "V"])
    other = score_sequence(posterior, vocab, 0, ["N", "AY", "V"])
    assert target["log_likelihood"] > other["log_likelihood"]
    assert target["phone_frames"] == [[1, 1], [2, 2], [3, 3]]
    assert score_sequence(posterior[:2], vocab, 0, ["N", "N"]) is None


def test_pronunciation_window_uses_neighbor_words_without_requiring_the_target():
    from audit_pronunciation_phones import anchors

    decoded = ["please", "leave", "another", "pronunciation", "ticket", "with", "matt"]
    spans = [{"word": word, "start_s": index / 5, "end_s": index / 5 + .15}
             for index, word in enumerate(decoded)]
    assert anchors(spans, ["please", "leave"], ["ticket", "with"]) == (.35, .8, 2)


def test_pronunciation_vowel_neighborhoods_do_not_overlap():
    from audit_pronunciation_phones import vowel_neighborhoods

    earlier, later = vowel_neighborhoods([.11, .15], .10, .16)
    assert .10 <= earlier[0] < earlier[1] < later[0] < later[1] <= .16


def test_pronunciation_comparison_requires_every_registered_arm(tmp_path):
    from audit_pronunciation_phones import read_inputs

    arms = ["stock", "directed", "lowercase"]
    plan, capture, attempts = [tmp_path / name for name in ("plan.json", "capture.json", "attempts.jsonl")]
    plan.write_text(json.dumps({"cases": {"test": {}}}))
    capture.write_text(json.dumps({"plan_sha256": digest(plan)}))

    def registration(rows):
        attempts.write_text("".join(json.dumps({"case": "test", "arm": arm}) + "\n" for arm in rows))
        return {"arms": arms, "inputs": {path.stem: {"path": str(path), "sha256": digest(path)}
                                         for path in (plan, capture, attempts)}}

    assert len(read_inputs(registration(arms))[2]) == 3
    with pytest.raises(ValueError, match="pairs are missing"):
        read_inputs(registration(arms[:2]))
    with pytest.raises(ValueError, match="pairs are missing"):
        read_inputs(registration(["stock", "directed", "directed"]))


def test_word_stress_review_seals_labels_and_retains_unrated_clips(tmp_path):
    from word_stress_review import COLUMNS, prepare, score

    audio = tmp_path / "recording.wav"
    with wave.open(str(audio), "wb") as handle:
        handle.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        handle.writeframes(bytes(480))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"cases": [
        {"id": identity, "text": "The longer word is here.", "word": "longer", "file": audio.name,
         "sha256": digest(audio), "expected": "FIRST", "group": "private-source"}
        for identity in ("one", "two")
    ]}))
    out, key = tmp_path / "review", tmp_path / "private.json"
    prepare(manifest, digest(manifest), out, key)
    assert key.stat().st_mode & 0o777 == 0o600
    page = (out / "index.html").read_text()
    assert "private-source" not in page and audio.name not in page
    assert page.count('data-criterion="stress"') == 2
    organizer = json.loads(key.read_text())
    assert all(digest(out / case["review_file"]) == digest(audio) for case in organizer["cases"].values())
    ratings = tmp_path / "responses.csv"
    case = next(iter(organizer["cases"]))
    with ratings.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        writer.writerow((case, "FIRST", "", organizer["review_id"]))
    scored = score(key, digest(key), [ratings])
    assert scored["reviewers"][0]["groups"]["private-source"] == {
        "registered": 2, "matches_expected": 1, "unrated": 1,
    }


def test_native_stock_keeps_exact_panel_and_seed_order(tmp_path):
    panel = [["delivery-dev-0001", "en", "Keep the note."], ["delivery-dev-0002", "en", "Try again."]]
    native = tmp_path / "stock" / "happy" / "stock"
    native.mkdir(parents=True)
    (tmp_path / "unit.json").write_text(json.dumps(panel))
    (tmp_path / "levels.json").write_text(json.dumps(panel[:1]))
    item = {"panel": "unit.json", "sha256": digest(tmp_path / "unit.json"), "count": 2,
            "level_panel": "levels.json", "level_sha256": digest(tmp_path / "levels.json"), "level_count": 1}
    registration = {"seed": 7, "by_style": {"happy": item}}
    source = dict.fromkeys(SETTINGS, "pin")
    source.update(seed=7, voice_sha256="voice", panel_sha256=item["sha256"], arm="stock", overlay_sha256=None)
    summary = {"completed": 2, "replay_exact": 2, "rows": [
        {"id": identifier, "language": language, "tagged_text": text} for identifier, language, text in panel
    ]}
    (native / "source.json").write_text(json.dumps(source))
    (native / "summary.json").write_text(json.dumps(summary))
    rows, _, _ = capture_rows(tmp_path, registration, "stock", "voice")
    assert list(rows) == [("happy", row[0], "stock") for row in panel]

    (tmp_path / "levels.json").write_text(json.dumps(panel[1:]))
    item["level_sha256"] = digest(tmp_path / "levels.json")
    with pytest.raises(ValueError, match="seed order"):
        capture_rows(tmp_path, registration, "stock", "voice")


def test_gain_alone_cannot_satisfy_graded_delivery():
    neutral = np.array([2, .7, 8, .6, 300, 10, -22.])
    directed = neutral + np.array([1, 0, 0, 0, 0, 0, 12.])
    matching = {arm: neutral.copy() for arm in ("stock", "0", "50", "100", "150")}
    for arm in ("0", "50", "100", "150"):
        matching[arm][-1] += int(arm) / 5
    renders = {("whisper", "case", arm): {"path": arm} for arm in matching}
    scale = np.array([1., 1., 1., 1., 1., 1., 0.])
    scores, orders = measure_contrast("whisper", "case", [neutral, directed], renders, matching, scale)
    assert not any(orders)
    assert scores["150"]["target_fraction"] == 0.

    for arm in ("50", "100", "150"):
        matching[arm][0] += int(arm) / 100
    scores, orders = measure_contrast("whisper", "case", [neutral, directed], renders, matching, scale)
    assert all(orders)
    assert scores["100"]["target_fraction"] == 1.


def test_recording_direction_probe_keeps_stationary_cases_in_the_result(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import guard_phrase_waveform as guard

    baseline = {name: 1. for name in guard.PROTECTED}
    baseline.update(waveform_energy_error_db=1., pitch_contexts=1.)
    contract = dict.fromkeys(("audit_sha256", "voice_sha256", "registration_sha256", "initial_fit_sha256",
                              "targets_sha256", "phrase_fit_sha256", "learning_rate"), "fixture")
    previous = tmp_path / "previous.json"
    previous.write_text(json.dumps({"contract": contract, "rows": {"happy": {"baseline": {
        "active": baseline, "stationary": baseline,
    }}}}))
    registration = {
        "proposal": {key: {"style": "happy", "speaker_id": key} for key in ("active", "stationary")},
        "proposal_protection": "per_actor",
        "recording_direction_diagnostic": {"global_measurement": {"path": str(previous), "sha256": digest(previous)}},
    }
    monkeypatch.setattr(guard, "proposal_gradients", lambda keys, *args: [
        torch.tensor([-1. if keys[0] == "active" else 0.]),
    ])
    monkeypatch.setattr(guard, "score", lambda key, condition, *_: {
        **baseline, "waveform_energy_error_db": 1. - float(condition.detach()[0]),
        "replay_code_loss": 1.1 if float(condition.detach()[0]) > .125 else 1.,
    })
    guard.measure_recording_directions(SimpleNamespace(out=tmp_path, rate=1.), contract, registration,
                                       ["happy"], torch.zeros((1, 1)), None, None)
    report = json.loads((tmp_path / "summary.json").read_bytes())
    assert report["measured"] == 2 and report["cases_with_qualifying_steps"] == 1
    assert report["rows"]["active"]["selected_fraction"] == .125
    assert report["rows"]["active"]["trials"][1]["passed"] is False
    assert report["rows"]["stationary"]["geometry"]["decision"] == "stationary"
    assert report["rows"]["stationary"]["trials"] == []


def test_actor_direction_search_checks_both_waveform_signs_and_protects_each_actor(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    import guard_phrase_waveform as guard

    baseline = {name: 1. for name in guard.PROTECTED}
    baseline.update(waveform_energy_error_db=1., pitch_contexts=1.)
    contract = dict.fromkeys(("audit_sha256", "voice_sha256", "registration_sha256", "initial_fit_sha256",
                              "targets_sha256", "phrase_fit_sha256", "learning_rate"), "fixture")
    cases = ("first", "second")
    previous = tmp_path / "recordings.json"
    previous.write_text(json.dumps({"contract": contract, "rows": {key: {"baseline": baseline} for key in cases}}))
    registration = {"proposal": {key: {"style": "happy", "speaker_id": key} for key in cases},
                    "proposal_protection": "per_actor", "fitting_styles": ["happy"],
                    "actor_direction_search": {"path": str(previous), "sha256": digest(previous)}}
    monkeypatch.setattr(guard, "mean_gradients", lambda *args: {
        "replay_code_loss": torch.tensor([-1., 0.]), "waveform_energy_loss": torch.tensor([0., -1.]),
    })

    def score(key, condition, *_):
        y = float(condition[1])
        response = y if y < 0 or key == "second" else -3 * y
        return {**baseline, "waveform_energy_error_db": 1. + response}

    monkeypatch.setattr(guard, "score", score)
    guard.search_actor_directions(SimpleNamespace(out=tmp_path, rate=1.), contract, registration,
                                 ["happy"], torch.zeros((1, 2)), None, None)
    report = json.loads((tmp_path / "summary.json").read_bytes())
    row = report["rows"]["happy"]
    assert report["measured"] == 2 and report["styles_proposed"] == 1
    assert row["selected"] == {"fraction": .25, "waveform_sign": -1}
    assert len(row["trials"]) == 6
    assert all(not trial["passed"] and trial["mean_change"]["waveform_energy_error_db"] < 0
               for trial in row["trials"] if trial["waveform_sign"] == 1)


def test_reference_resume_preserves_successful_clips_and_failed_attempts(tmp_path, monkeypatch):
    from io import BytesIO
    from urllib.error import HTTPError

    import capture_eleven_reference as reference

    requests = [{"case": name, "text": name, "payload": {"text": name}} for name in ("first", "second", "third")]
    plan = {"registration_sha256": "panel", "route": "synthesis", "model_id": "eleven_v4",
            "output_format": "pcm_24000", "transport": "http", "endpoint": "https://api.elevenlabs.io/v1/text-to-dialogue",
            "requests": requests}
    calls = []

    def capture_pcm(opener, voice, plan, key, payload):
        calls.append(payload["text"])
        if calls == ["first", "second"]:
            raise HTTPError("https://api.elevenlabs.io", 429, "rate limit", None, BytesIO())
        return b"\x17\x00" * 60, 12, 26, "request-id"

    monkeypatch.setattr(reference, "capture_pcm", capture_pcm)
    monkeypatch.setattr(reference, "report", lambda *args, **kwargs: None)
    out = tmp_path / "capture"
    assert not reference.capture(plan, "voice", out, "fixture-key")
    clip = out / "audio/first.wav"
    original = clip.read_bytes()
    with pytest.raises(ValueError, match="changed its plan, voice or model"):
        reference.capture(plan, "other-voice", out, "fixture-key", resume=True)
    assert reference.capture(plan, "voice", out, "fixture-key", resume=True)
    assert calls == ["first", "second", "second", "third"] and clip.read_bytes() == original
    attempts = json.loads((out / "audio-index.json").read_bytes())["attempts"]
    assert [row["case"] for row in attempts] == ["first", "second", "third"]
    assert attempts[1]["previous_attempts"][0]["error"] == "reference API HTTP 429"
    assert all("error" not in row for row in attempts)


def test_reference_subset_keeps_registered_plan_and_full_denominator(tmp_path, monkeypatch):
    from hashlib import sha256

    import capture_eleven_reference as reference

    requests = [{"case": name, "text": name, "payload": {"text": name}} for name in ("first", "second")]
    plan = {"registration_sha256": "panel", "route": "synthesis", "model_id": "eleven_v4",
            "output_format": "pcm_24000", "transport": "http", "endpoint": "https://api.elevenlabs.io/v1/text-to-dialogue",
            "requests": requests}
    subset = tmp_path / "subset.json"
    subset.write_text(json.dumps({"registration_sha256": "panel", "cases": ["second"]}))
    cases = reference.read_subset(subset, sha256(subset.read_bytes()).hexdigest(), plan)
    reports = []
    calls = []

    def capture_pcm(opener, voice, plan, key, payload):
        calls.append(payload["text"])
        return b"\x17\x00" * 60, 12, 26, "request-id"

    monkeypatch.setattr(reference, "capture_pcm", capture_pcm)
    monkeypatch.setattr(reference, "report", lambda name, **fields: reports.append(fields))
    out = tmp_path / "capture"
    assert reference.capture(plan, "voice", out, "fixture-key", cases=cases)
    assert json.loads((out / "request-plan.json").read_bytes()) == plan
    assert json.loads((out / "audio-index.json").read_bytes())["expected_attempts"] == 2
    assert reports[-1]["status"] == "waiting" and reports[-1]["done"] == 1
    assert reference.capture(plan, "voice", out, "fixture-key", resume=True)
    assert calls == ["second", "first"]
    assert reports[-1]["status"] == "done" and reports[-1]["done"] == 2


@pytest.mark.parametrize("dictionaries", [[], [{"pronunciation_dictionary_id": "dictionary", "version_id": "version"}]])
def test_reference_v4_sends_a_dialogue_post(dictionaries):
    from email.message import Message
    from io import BytesIO
    from urllib.parse import urlsplit

    import capture_eleven_reference as reference

    model, transport, endpoint = reference.ROUTES["synthesis"]
    original_pcm = b"\x17\x00" * 60

    def open_request(request, *, timeout):
        url = urlsplit(request.full_url)
        assert url.path == "/v1/text-to-dialogue"
        assert url.query == "output_format=pcm_24000"
        assert request.get_method() == "POST"
        assert request.get_header("Xi-api-key") == "fixture-key"
        expected = {"model_id": "eleven_v4", "language_code": "en",
                    "inputs": [{"text": "[quietly] Keep this.", "voice_id": "voice"}]}
        if dictionaries:
            expected["pronunciation_dictionary_locators"] = dictionaries
        assert json.loads(request.data) == expected
        response = BytesIO(original_pcm)
        response.headers = Message()
        response.headers["Content-Type"] = "application/octet-stream"
        response.headers["request-id"] = "dialogue-request"
        return response

    payload = {"model_id": model, "language_code": "en", "text": "[quietly] Keep this."}
    if dictionaries:
        payload["pronunciation_dictionary_locators"] = dictionaries
    pcm, first_ms, last_ms, request_id = reference.capture_pcm(
        SimpleNamespace(open=open_request), "voice", {"endpoint": endpoint, "transport": transport}, "fixture-key",
        payload)
    assert pcm == original_pcm
    assert 0 <= first_ms <= last_ms
    assert request_id == "dialogue-request"


@pytest.mark.parametrize("finished", [True, False])
@pytest.mark.parametrize("dictionaries", [[], [{"pronunciation_dictionary_id": "dictionary", "version_id": "version"}]])
def test_reference_v4_turbo_dialogue_socket_requires_final_frame(finished, dictionaries):
    from base64 import b64encode
    from urllib.parse import parse_qs, urlsplit

    from websockets.sync.server import serve

    import capture_eleven_reference as reference

    model, transport, endpoint = reference.ROUTES["real_time_speech"]
    chunks = [b"\x17\x00" * 10, b"\x00\xf9" * 20]
    requests = []

    def dialogue(connection):
        requests.append((connection.request.path, connection.request.headers["xi-api-key"],
                         [json.loads(connection.recv(timeout=3)) for _ in range(3)]))
        for chunk in chunks:
            connection.send(json.dumps({"audio": b64encode(chunk).decode()}))
        connection.send(json.dumps({"is_final_audio_for_turn": True}))
        if finished:
            connection.send(json.dumps({"is_final": True}))

    with serve(dialogue, "127.0.0.1", 0) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        port = server.socket.getsockname()[1]
        plan = {"endpoint": f"ws://127.0.0.1:{port}{urlsplit(endpoint).path}", "transport": transport}
        payload = {"model_id": model, "language_code": "en", "text": "[quietly] Keep this."}
        if dictionaries:
            payload["pronunciation_dictionary_locators"] = dictionaries
        if finished:
            pcm, first_ms, last_ms, _ = reference.capture_pcm(None, "voice", plan, "fixture-key", payload)
            assert pcm == b"".join(chunks)
            assert 0 <= first_ms <= last_ms
        else:
            with pytest.raises(reference.ReferenceCaptureError, match="before its final frame"):
                reference.capture_pcm(None, "voice", plan, "fixture-key", payload)
        server.shutdown()
        thread.join(timeout=3)

    (path, key, frames), = requests
    url = urlsplit(path)
    assert url.path == "/v1/text-to-dialogue/stream-input"
    assert parse_qs(url.query) == {"model_id": ["eleven_v4_turbo"], "language_code": ["en"], "output_format": ["pcm_24000"]}
    assert key == "fixture-key"
    initialize = {"voices": ["voice"]}
    if dictionaries:
        initialize["pronunciation_dictionary_locators"] = dictionaries
    assert frames == [initialize, {"inputs": [{"text": "[quietly] Keep this.", "voice_id": "voice"}]},
                      {"close_socket": True}]


def test_word_control_changes_only_compiled_marked_memory_positions():
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from render_native_word_control import marked_memory

    memory = torch.arange(18, dtype=torch.bfloat16).reshape(6, 3)
    events = torch.zeros(4, 12)
    events[1, 10] = 1
    events[3, 9] = 1  # A different sound tag keeps its original memory.
    residual = torch.tensor([1., -2., 3.])
    controlled = marked_memory(memory, 4, 2, events, residual, 10)
    assert torch.equal(controlled[3], memory[3] + residual.to(memory.dtype))
    assert torch.equal(controlled[[0, 1, 2, 4, 5]], memory[[0, 1, 2, 4, 5]])
    assert marked_memory(memory, 4, 2, events, torch.zeros(3), 10) is memory
    assert marked_memory(memory, 4, 2, None, residual, 10) is memory
    with pytest.raises(ValueError, match="native memory size"):
        marked_memory(memory, 5, 2, events, residual, 10)


def test_terminal_chunks_advance_once_per_stream_per_scheduler_pass():
    from causal_native_drain import fence_terminal_drains

    class Render:
        def __init__(self, core, chunks):
            self.C = core
            self.chunks = iter(chunks)

        def take(self, last, count):
            return next(self.chunks, None)

    core = SimpleNamespace(th=current_thread(), _tick=1)
    engine = SimpleNamespace(Render=Render)
    fence_terminal_drains(engine)
    first = Render(core, [1, 2, 3, 4])
    second = Render(core, [5, 6])
    assert first.take(True, 4) == 1
    assert first.take(True, 4) is None
    assert second.take(True, 2) == 5
    core._tick += 1
    assert first.take(True, 4) == 2
    assert second.take(True, 2) == 6
    core.th = object()  # Saved replay runs outside the live scheduler.
    assert first.take(True, 4) == 3
    assert first.take(True, 4) == 4


def test_factored_word_control_scales_axes_and_supervises_graded_direction():
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from fit_native_word_control import graded_loss
    from render_native_word_control import scale_marked_residual

    weights = torch.tensor([[1., 0., 2.], [0., 3., 1.]])
    axes = ["relative_energy", "pitch"]
    assert torch.equal(scale_marked_residual(weights, axes, 3, .5), weights.sum(0) * .5)
    assert torch.equal(scale_marked_residual(weights, axes, 3, .5, energy=0., pitch=1.), weights[1])
    stock, target, scale = (torch.tensor(values) for values in ((-1., .5), (2., 2.5), (3., 3.)))
    low, high = torch.tensor([.4, 0.]), torch.tensor([1.2, 0.])
    a, b = (stock + (target - stock) * controls for controls in (low, high))
    assert graded_loss(stock, target, a, b, low, high, scale).item() == 0.
    assert graded_loss(stock, target, b, a, low, high, scale).item() > 0.


def test_parity_registration_rejects_previously_opened_script(tmp_path):
    panel = Path(__file__).resolve().parents[1] / "experiments/sophon-voice/voice_parity_panel.json"
    cases = register(panel, [])["cases"]
    assert len(cases) == 120
    exclusion = tmp_path / "known.json"
    exclusion.write_text(json.dumps({"text_sha256": [next(iter(cases.values()))["text_sha256"]]}))
    with pytest.raises(ValueError, match="previously registered"):
        register(panel, [exclusion])


def test_preference_does_not_pass_with_missing_case():
    rows = {f"pair-{i}": {"family": i // 5} for i in range(120)}
    votes = defaultdict(list, {case: [.5, 1.] for case in rows})
    result = preference(rows, votes)
    assert result["meets_registered_threshold"]
    assert result["lower_95"] == .75
    votes["pair-41"].clear()
    missing = preference(rows, votes)
    assert missing["rated_cases"] == 119
    assert not missing["meets_registered_threshold"]


def test_reference_transition_tags_follow_the_registered_span():
    from voice_parity_requests import reference_requests, reference_text

    source = Path(__file__).resolve().parents[1] / "experiments/sophon-voice/voice_parity_panel.json"
    panel = register(source, [])
    for route in ("synthesis", "real_time_speech"):
        requests = reference_requests(panel, "registration", route)["requests"]
        assert len(requests) == 120
        assert all(re.sub(r"\[[^\[\]]+\] ?", "", row["payload"]["text"]).strip() == row["text"]
                   for row in requests)
        by_case = {row["case"]: row["payload"]["text"] for row in requests}
        assert "The [emphasize this word] narrow [normal emphasis] shelf" in by_case["underlined-word-01"]
        assert "then [relieved] the readings came back intact" in by_case["uneven-news-transition-01"]
        assert "[whispers] three seven two, [normal speaking voice] then" in by_case["mid-sentence-whisper-03"]
        assert "first. [short pause] The rest" in by_case["deliberate-pause-04"]
    with pytest.raises(ValueError, match="require a registered target span"):
        reference_text({"text": "Keep speaking.", "direction": "Whisper.", "reference_cues": {"before_focus": "whispers"}})


def test_compact_reference_preserves_utterances_and_requires_pronunciation_controls(tmp_path, monkeypatch):
    import capture_eleven_reference as reference
    from audit_opening_breath import digest
    from voice_parity_requests import COMPACT_REFERENCE_INPUT, reference_requests
    from voice_parity_review import read_audio_index

    cases = {
        "neutral": {"text": "Please wait here.", "direction": "Read without added noises.", "reference_cues": {}},
        "transition": {"text": "Hold the door, then wait outside.", "focus": "Hold the door",
                       "direction": "Pause briefly after the marked words.", "reference_cues": {"after_focus": "pause"}},
        "name": {"text": "Tell Niamh.", "focus": "Niamh", "target_pronunciation": "NEEV",
                 "direction": "Use the registered pronunciation.", "reference_cues": {}},
    }
    panel = {"language": "en", "cases": cases,
             "reference_models": {"synthesis": "eleven_v4", "real_time_speech": "eleven_v4_turbo"},
             "reference_input": COMPACT_REFERENCE_INPUT}
    for route in panel["reference_models"]:
        plan = reference_requests(panel, "registered", route)
        by_case = {row["case"]: row for row in plan["requests"]}
        assert by_case["neutral"]["payload"]["text"] == "Please wait here."
        assert by_case["transition"]["payload"]["text"] == "Hold the door, [pause] then wait outside."
        assert by_case["name"]["text"] == "Tell Niamh."
        with pytest.raises(ValueError, match="pronunciation controls are pending"):
            reference.capture(plan, "reference", tmp_path / route, "unused", cases=["name"])
        assert not (tmp_path / route).exists()
    locator = {"pronunciation_dictionary_id": "pron-dict", "version_id": "published-v1"}
    bindings = {"registration_sha256": "registered", "cases": {
        "name": {"focus": "Niamh", "target_pronunciation": "NEEV", "locator": locator, "dictionary_sha256": "a" * 64},
    }}
    original = reference_requests(panel, "registered", "synthesis")
    revised = reference_requests(panel, "registered", "synthesis", pronunciation_bindings=bindings)
    assert revised["pronunciation_bindings"] == bindings
    assert revised["requests"][:2] == original["requests"][:2]
    assert revised["requests"][2]["payload"]["text"] == "Tell Niamh."
    assert revised["requests"][2]["payload"]["pronunciation_dictionary_locators"] == [locator]
    assert "blocked_reason" not in revised["requests"][2]
    calls = []

    def capture_pcm(opener, voice, plan, key, payload):
        calls.append(payload)
        return b"\x17\x00" * 60, 12, 26, "request-id"

    monkeypatch.setattr(reference, "report", lambda *args, **kwargs: None)
    monkeypatch.setattr(reference, "capture_pcm", capture_pcm)
    legacy, extended = tmp_path / "legacy", tmp_path / "extended"
    assert reference.capture(original, "reference", legacy, "unused", cases=["neutral", "transition"])
    assert reference.capture(revised, "reference", extended, "unused", reuse_from=[legacy / "audio-index.json"])
    assert [item["text"] for item in calls] == ["Please wait here.", "Hold the door, [pause] then wait outside.", "Tell Niamh."]
    assert (extended / "audio/neutral.wav").read_bytes() == (legacy / "audio/neutral.wav").read_bytes()
    index_path = extended / "audio-index.json"
    _, verified = read_audio_index(index_path, digest(index_path), panel, "registered", "synthesis", reference=True)
    assert verified["neutral"]["reused_index_sha256"] == digest(legacy / "audio-index.json")
    assert verified["name"]["controls"]["pronunciation_dictionary_locators"] == [locator]
    cases["different-reading"] = {**cases["name"], "text": "Niamh will come too.", "target_pronunciation": "NYAMH"}
    bindings["cases"]["different-reading"] = {
        **bindings["cases"]["name"], "target_pronunciation": "NYAMH",
    }
    with pytest.raises(ValueError, match="Conflicting readings"):
        reference_requests(panel, "registered", "synthesis", pronunciation_bindings=bindings)
    del bindings["cases"]["different-reading"]
    bindings["cases"]["name"]["locator"] = {"pronunciation_dictionary_id": "pron-dict"}
    with pytest.raises(ValueError, match="exact version"):
        reference_requests(panel, "registered", "synthesis", pronunciation_bindings=bindings)
    cases["transition"]["reference_cues"] = {"opening": "Read this paragraph slowly and say no other words."}
    with pytest.raises(ValueError, match="compact delivery tags"):
        reference_requests(panel, "registered", "synthesis")


def test_blind_ratings_bind_to_their_review_packet(tmp_path):
    from voice_parity_requests import phosphor_requests, reference_requests

    audio = tmp_path / "fixture.wav"
    with wave.open(str(audio), "wb") as stream:
        stream.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
        stream.writeframes(bytes(4800))

    registration = tmp_path / "registration.json"
    item = {"text": "Say <hello>.", "direction": "Speak naturally.", "family": "a", "slice": "read"}
    cases = {"complete": item, "missing": item}
    panel = {"language": "en", "cases": cases, "reference_models": {"synthesis": "eleven_v4"}}
    registration.write_text(json.dumps(panel))
    registration_sha256 = digest(registration)
    args = SimpleNamespace(route="synthesis", seed=9, registration=registration, registration_sha256=registration_sha256,
                           out=tmp_path / "listen", key=tmp_path / "key.json")
    for arm in ("phosphor", "reference"):
        folder = tmp_path / arm
        folder.mkdir()
        (folder / audio.name).write_bytes(audio.read_bytes())
        index = folder / "audio-index.json"
        builder = phosphor_requests if arm == "phosphor" else reference_requests
        plan = builder(panel, registration_sha256, args.route)
        plan_path = folder / "request-plan.json"
        plan_path.write_text(json.dumps(plan))
        attempts = []
        for registered in plan["requests"]:
            case = registered["case"]
            take = {"file": audio.name, "sha256": digest(audio)}
            if arm == "reference" and case == "missing":
                take = {"error": "fixture capture failed"}
            controls = registered["payload"] if arm == "reference" else {"registered_request": registered["payload"]}
            attempts.append({"case": case, "text": item["text"], "captured_at": "frozen fixture",
                             "controls": controls, **take})
        identity = ({"capture_scope": "registered-directed", "comparison_route": args.route,
                     "route": "native-directed-fixture", "model_id": "private-phosphor"} if arm == "phosphor"
                    else {field: plan[field] for field in ("route", "transport", "endpoint", "model_id")})
        index.write_text(json.dumps({"registration_sha256": registration_sha256, **identity,
                                     "output_format": plan["output_format"], "request_plan_sha256": digest(plan_path),
                                     "voice_id": "private-voice", "attempts": attempts}))
        setattr(args, arm, index)
        setattr(args, f"{arm}_sha256", digest(index))
    prepare(args)

    html = (args.out / "index.html").read_text()
    assert "Say &lt;hello&gt;." in html
    assert "eleven_v4" not in html
    assert "private-voice" not in html
    assert "unavailable" in html
    assert sorted(path.name for path in args.out.iterdir()) == [
        "audio", "blind-review.js", "index.html", "observatory.css", "ratings.csv", "report.css",
    ]
    key = json.loads(args.key.read_text())
    with (args.out / "ratings.csv").open(newline="") as stream:
        reader = csv.DictReader(stream)
        columns, rows = reader.fieldnames, list(reader)
    assert {row["review_id"] for row in rows} == {key["review_id"]}
    rated = next(row for row in rows if key["cases"][row["case"]]["original_case"] == "complete")
    rated.update(naturalness="A", instruction_adherence="TIE", notes='Pause, "then speak".')

    ratings = tmp_path / "filled.csv"
    scoring = SimpleNamespace(key=args.key, key_sha256=digest(args.key), listening=args.out, ratings=[ratings],
                              out=tmp_path / "score.json")
    with ratings.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, columns)
        writer.writeheader()
        writer.writerows(rows)
    score(scoring)
    results = json.loads(scoring.out.read_text())
    assert results["registered_directed_inputs"]
    assert results["criteria"]["naturalness"]["rated_cases"] == 1
    assert not results["criteria"]["instruction_adherence"]["meets_registered_threshold"]

    with pytest.raises(ValueError, match="included more than once"):
        score(SimpleNamespace(**{**vars(scoring), "ratings": [ratings, ratings]}))

    other = SimpleNamespace(**{**vars(args), "out": tmp_path / "other", "key": tmp_path / "other-key.json"})
    prepare(other)
    scoring.key, scoring.key_sha256, scoring.listening = other.key, digest(other.key), other.out
    with pytest.raises(ValueError, match="different blind review packet"):
        score(scoring)

    partial_index = json.loads(args.reference.read_text())
    partial_index["attempts"] = [row for row in partial_index["attempts"] if row["case"] == "complete"]
    partial_index["expected_attempts"] = len(cases)
    args.reference.write_text(json.dumps(partial_index))
    args.reference_sha256 = digest(args.reference)
    interim = SimpleNamespace(**{**vars(args), "out": tmp_path / "interim", "key": tmp_path / "interim-key.json"})
    with pytest.raises(ValueError, match="retain every registered attempt"):
        prepare(interim)
    interim.allow_partial_reference = True
    prepare(interim)
    interim_key = json.loads(interim.key.read_text())
    assert interim_key["partial_reference"] and len(interim_key["cases"]) == len(cases)
    assert interim_key["unavailable_pairs"] == {"missing": {"reference": "not captured"}}
    unavailable = next(row for row in interim_key["cases"].values() if row["original_case"] == "missing")
    assert all("file" not in take for take in unavailable["audio"].values())

    rejected = SimpleNamespace(**{**vars(args), "out": tmp_path / "rejected", "key": tmp_path / "rejected-key.json"})
    modified = json.loads(args.phosphor.read_text())
    modified["attempts"][0]["controls"]["registered_request"]["direction"] = "Whisper."
    args.phosphor.write_text(json.dumps(modified))
    rejected.phosphor_sha256 = digest(args.phosphor)
    with pytest.raises(ValueError, match="changed the registered delivery"):
        prepare(rejected)
    modified["capture_scope"] = "lab-stock-fixed-text"
    args.phosphor.write_text(json.dumps(modified))
    rejected.phosphor_sha256 = digest(args.phosphor)
    with pytest.raises(ValueError, match="requires registered directed captures"):
        prepare(rejected)


def test_directed_lab_capture_binds_request_and_contiguous_pcm():
    import asyncio

    from aiohttp import WSMsgType

    from capture_phosphor_directed import HEADER, available_slot, capture_line

    model, prompt = "fixture-model", "Read only 'The lantern is back.' with relief."
    pcm = bytes(480)

    class Socket:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def send_json(self, payload):
            assert payload == {"type": "queue.text", "text": prompt}

        async def __aiter__(self):
            for item in (
                {"type": "session.ready", "model": model, "playback_rate_hz": 24000},
                {"type": "input.committed", "source": "queued_text", "voice": "stock", "generation": 1},
                {"type": "input.text", "generation": 1, "text": prompt},
                {"type": "response.text", "generation": 1, "text": "The lantern is back."},
                HEADER.pack(1, self.sequence) + pcm,
                {"type": "response.done", "generation": 1, "frames": 1},
            ):
                if isinstance(item, bytes):
                    yield SimpleNamespace(type=WSMsgType.BINARY, data=item)
                else:
                    yield SimpleNamespace(type=WSMsgType.TEXT, data=json.dumps(item))

    class Session:
        def ws_connect(self, endpoint, *, headers):
            assert endpoint.endswith("/api/conversation") and headers["Origin"] == "http://127.0.0.1:20870"
            return socket

    socket = Socket()
    socket.sequence = 0
    received, milestones = bytearray(), []
    result = asyncio.run(capture_line(Session(), "http://127.0.0.1:20870", {"prompt": prompt}, model, received, milestones))
    assert received == pcm and result["frames"] == 1 and milestones[-1] == "response.done"
    socket.sequence = 1
    with pytest.raises(ValueError, match="skipped an audio frame"):
        asyncio.run(capture_line(Session(), "http://127.0.0.1:20870", {"prompt": prompt}, model, bytearray(), []))

    status = {"parallel_pool": {"queue": {"by_model": {model: 11}}, "lanes": [
        {"model": model, "state": "ready", "in_flight": 2, "parallel": 2},
        {"model": "another-model", "state": "ready", "in_flight": 0, "parallel": 2},
    ]}}
    assert available_slot(status, model) == (11, 0)


@pytest.fixture
def frozen_affect_cohort():
    styles = ["anger", "happiness", "sadness", "surprise"]
    cohorts = {}
    for split, speaker, group in (("development", "reader-d", 2), ("reserve", "reader-r", 3)):
        cohorts[split] = [{"id": f"{split}-{index}", "speaker": speaker, "split": split,
                           "script_sha256": f"{split}-script-{index}", "text": f"Line {index}",
                           "takes": {style: {"speaker_id": speaker, "transcript": f"Line {index}",
                                             "emotion": style, "language": "en", "shard": 0, "group": group}
                                     for style in ("neutral", *styles)}}
                          for index in range(12)]
    return {"styles": styles, "levels_percent": ["0", "50", "100", "150"], "fitting_reader_ids": ["reader-f"],
            "cohorts": cohorts, "minimum_adjacent_strength_order": .75, "max_word_error_increase_pp": 1.,
            "per_cohort": {"scripts": 12, "stock_renders": 12, "directed_renders": 192,
                           "adjacent_comparisons": 144, "exact_zero_pairs": 48}}


def test_frozen_affect_development_never_opens_a_reserve_row_group(frozen_affect_cohort):
    from qualify_native_affect import cohort

    assert list(cohort(frozen_affect_cohort)) == [f"development-{index}" for index in range(12)]
    frozen_affect_cohort["cohorts"]["reserve"][0]["takes"]["neutral"]["group"] = 2
    with pytest.raises(ValueError, match="reserve Parquet row group"):
        cohort(frozen_affect_cohort)


def test_frozen_affect_keeps_all_four_directions_and_both_word_clocks(frozen_affect_cohort):
    from qualify_native_affect import evaluate

    plan = frozen_affect_cohort
    overall = dict(cases=48, script_clusters=12, adjacent_levels_total=144, adjacent_levels_ordered=108,
                   zero_pcm_cases=48, zero_pcm_matches=48, word_error_delta_ci95_pp=[-.25, .75])
    wave = {"overall": overall, "rows": []}
    ctc = {"independent_scripts": 12, "word_error_delta_ci95_pp": [-.5, 1.01], "rows": []}
    for case in plan["cohorts"]["development"]:
        for style in plan["styles"]:
            lexical = {}
            for arm in ("stock", *plan["levels_percent"]):
                take = {"waveform_sha256": f"{case['id']}/{style}/{arm}", "reference_words": 2, "word_edits": 0}
                lexical[arm] = take
                ctc["rows"].append({**take, "style": style, "case": case["id"], "arm": arm})
            wave["rows"].append({"style": style, "case": case["id"], "script": case["script_sha256"], "lexical": lexical})

    gates, counts = evaluate(plan, wave, ctc)
    assert gates == {"strength_order": True, "zero_pcm": True, "whisper_words": True, "ctc_words": False}
    assert counts["surprise"]["150"] == {"takes": 12, "word_count_whisper": 24, "word_count_ctc": 24,
                                        "whisper_edits": 0, "ctc_edits": 0}
    ctc["word_error_delta_ci95_pp"][-1] = 1.
    assert all(evaluate(plan, wave, ctc)[0].values())

    from native_affect_transfer import assess

    wave["by_style"] = {style: {"cases": 12, "zero_pcm_cases": 12, "zero_pcm_matches": 12,
                               "adjacent_levels_total": 36, "adjacent_levels_ordered": 30, "script_clusters": 12,
                               "word_error_delta_ci95_pp": [0., 0.], "median_clone_cosine_delta": 0.}
                       for style in plan["styles"]}
    assert assess(plan, wave, ctc)["pass"]
    wave["by_style"]["surprise"]["median_clone_cosine_delta"] = -.02
    case = next(row for row in ctc["rows"] if row["style"] == "sadness" and row["arm"] == "100")
    case["word_edits"] = 1
    result = assess(plan, wave, ctc)
    assert not result["pass"]
    assert not result["by_style"]["surprise"]["gates"]["clone"]
    assert not result["by_style"]["sadness"]["gates"]["ctc_words"]
    assert all(result["by_style"]["anger"]["gates"].values())
    take = ctc["rows"].pop()
    with pytest.raises(ValueError, match="every frozen case"):
        evaluate(plan, wave, ctc)
    ctc["rows"].append({**take, "waveform_sha256": "another take"})
    with pytest.raises(ValueError, match="same sound"):
        evaluate(plan, wave, ctc)


def test_native_affect_transfer_requires_the_same_passing_frozen_fit():
    from qualify_native_affect import verify_development

    gates = ("strength_order", "zero_pcm", "whisper_words", "ctc_words")

    decision = {"gates": dict.fromkeys(gates, True), "passed_development_screen": True,
                "fit_sha256": "fit", "condition_sha256": "condition", "hold_sha256": "hold", "reserve_audio_read": False}
    verify_development(decision, "hold", "fit", "condition")
    with pytest.raises(ValueError, match="sealed passing development"):
        verify_development(decision, "hold", "fit", "condition", "calibrated")
    decision["strength_schedule_sha256"] = "calibrated"
    verify_development(decision, "hold", "fit", "condition", "calibrated")
    del decision["strength_schedule_sha256"]
    with pytest.raises(ValueError, match="sealed passing development"):
        verify_development(decision, "hold", "fit", "different-condition")
    decision["gates"]["ctc_words"] = False
    with pytest.raises(ValueError, match="sealed passing development"):
        verify_development(decision, "hold", "fit", "condition")


def test_native_affect_applied_gain_keeps_registered_requested_arms():
    from score_native_delivery import delivery_strength

    registration = {"effective_percent_by_direction": {"anger": [0, 25, 75, 175],
                                                         "surprise": [0, 75, 125, 150]}}
    assert delivery_strength({}, "anger", "100") == 1
    assert delivery_strength(registration, "anger", "100") == .75
    assert delivery_strength(registration, "surprise", "100") == 1.25
    assert delivery_strength(registration, "surprise", "0") == 0


def test_graded_affect_response_preserves_original_zero_and_unit_anchors():
    torch = pytest.importorskip("torch")
    from training_suite.training.sophon_voice.affect_strength import apply_strength

    base = torch.tensor([-2., 1.])
    curvature = torch.tensor([1., 2.], requires_grad=True)
    assert torch.equal(apply_strength(base, 0, curvature), apply_strength(base, 0))
    assert torch.equal(apply_strength(base, 1, curvature), base)
    assert torch.equal(apply_strength(base, .5, curvature), torch.tensor([-1.25, 0.]))
    high = apply_strength(base, 1.5, curvature)
    assert torch.equal(high, torch.tensor([-2.25, 3.]))
    high.sum().backward()
    assert torch.equal(curvature.grad, torch.tensor([.75, .75]))


def test_native_affect_transfer_excludes_the_enrollment_script(frozen_affect_cohort):
    pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    from prepare_native_voice_transfer import eligibility
    from training_suite.training.sophon_voice.data import transcript_digest

    hold = frozen_affect_cohort
    sources = {}
    profiles = {}
    for voice, text in (("one", "Her voice comes from a separate chapter."),
                        ("two", "This enrollment uses another independent recording.")):
        source_id = f"enrollment-{voice}"
        sources[voice] = {"id": source_id, "speaker_id": voice, "text_verbatim": text, "audio": {"sha256": voice}}
        profiles[voice] = {"source": {"source_id": source_id, "sha256": voice}, "profile_sha256": voice,
                           "previous_profile_sha256": voice, "exact_enrollment_replay": True}
    manifest = {"samples": list(sources.values())}
    panel, _ = eligibility(hold, manifest, profiles)
    assert len(panel) == 12
    hold["cohorts"]["development"][0]["script_sha256"] = transcript_digest(sources["two"]["text_verbatim"])
    with pytest.raises(ValueError, match="nonoverlapping enrollments"):
        eligibility(hold, manifest, profiles)


def test_enrollment_view_links_the_original_bootstrap_tokenizer(tmp_path):
    from prepare_native_voice_transfer import link_bootstrap_base

    stock = tmp_path / "stock"
    base = stock / "base"
    base.mkdir(parents=True)
    view = tmp_path / "enrolled"
    view.mkdir()
    for name in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        (base / name).write_text(f"{name}\n")

    pins = link_bootstrap_base(view, stock)

    assert (view / "base").resolve() == base
    assert pins == {file.name: digest(file) for file in base.iterdir()}


def test_four_affect_strength_selection_excludes_the_scored_reader():
    from calibrate_four_affect_strength import ARMS, STANDARD, fold_calibration

    readers = ("a", "b", "c", "d")
    registration = {"panels": {"anger": {}}, "acoustic_scale_inputs_by_reader": {reader: [[1.] * 7] for reader in readers}}
    rows = [{"style": "anger", "id": f"{reader}-{index}", "script": f"script-{reader}-{index}", "fold": reader}
            for reader in readers for index in range(2)]
    neutral = np.ones(7)
    motion = np.array([1., 0., 0., 0., 0., 0., 0.])
    original = {arm: neutral + (0 if arm == "stock" else int(arm)) * motion / 100 for arm in ARMS}
    voice = {(row["style"], row["id"]): ((neutral, neutral + motion), dict(original)) for row in rows}
    baseline = fold_calibration(registration, rows, voice)["anger"]
    assert baseline["proposed_schedule"] == STANDARD
    for row in rows[:2]:
        voice["anger", row["id"]][1]["100"] = neutral - motion
    check = fold_calibration(registration, rows, voice)["anger"]["folds"][0]
    assert check["reader"] == "a"
    assert check["schedule"] == STANDARD
    assert check["ordered"] < check["adjacent"]


def test_reserve_freeze_uses_only_separate_registered_scripts(frozen_affect_cohort, tmp_path):
    from audit_opening_breath import write_json
    from qualify_native_affect import freeze

    frozen_affect_cohort.update(sources={}, revision="fixed-revision")
    hold = tmp_path / "hold.json"
    write_json(hold, frozen_affect_cohort)
    out = tmp_path / "reserve"
    (out / "human").mkdir(parents=True)
    freeze(out, hold, "reserve")
    panel = json.loads((out / "panel.json").read_text())
    reference = json.loads((out / "human/registration.json").read_text())
    assert [row[0] for row in panel] == [row["id"] for row in frozen_affect_cohort["cohorts"]["reserve"]]
    assert reference["cohort"] == "reserve" and {row["speaker"] for row in reference["cases"]} == {"reader-r"}
    assert list((out / "human").iterdir()) == [out / "human/registration.json"]


def test_reserve_audio_requires_the_same_passing_development_decision(frozen_affect_cohort, tmp_path):
    from audit_opening_breath import digest, write_json
    from capture_native_affect_references import acquire
    from qualify_native_affect import freeze, verify_release

    frozen_affect_cohort.update(sources={}, revision="fixed-revision")
    hold = tmp_path / "hold.json"
    write_json(hold, frozen_affect_cohort)
    out = tmp_path / "reserve"
    (out / "human").mkdir(parents=True)
    freeze(out, hold, "reserve")
    development = tmp_path / "development"
    development.mkdir()
    decision_file = development / "decision.json"
    decision = {"passed_development_screen": True, "hold_sha256": digest(hold), "fit_sha256": "frozen-fit",
                "condition_sha256": "frozen-condition", "reserve_audio_read": False,
                "gates": dict.fromkeys(("strength_order", "zero_pcm", "whisper_words", "ctc_words"), True)}
    write_json(decision_file, decision)
    seal = development / "qualification.sha256"
    seal.write_text(f"{digest(decision_file)}  {decision_file}\n")
    assert verify_release(development, digest(hold), "frozen-fit", "frozen-condition") == digest(decision_file)
    write_json(out / "access.json", {"cohort": "reserve", "hold_sha256": digest(hold), "fit_sha256": "frozen-fit",
               "condition_sha256": "different-condition", "development": str(development),
               "development_decision_sha256": digest(decision_file)})
    with pytest.raises(ValueError, match="sealed passing development"):
        acquire(out, hold, "reserve")
    assert not (out / "human/original").exists()
    decision_file.write_text(json.dumps({**decision, "passed_development_screen": False}))
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_release(development, digest(hold), "frozen-fit", "frozen-condition")
