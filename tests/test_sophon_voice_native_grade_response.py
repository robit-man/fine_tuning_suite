import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))

from capture_joint_graded_controls import CENTER, GRID, scale_controls
from audit_opening_breath import digest
from fit_graded_lexical_rehearsal import contributing_code_mask
from classify_grade_training_replay import CLOCK_FIELDS, choose_donor
from fit_anchored_grade_schedule import BASELINE, fixed_order, fixed_projections
from fit_emitted_grade_calibration import FAMILIES, GRADES, fixed_support_endpoints, select_curve
from fit_graded_emitted_repair import adjacent_grade_loss, protected_optimizer_step
from fit_graded_order import GradeKnots, calibrated_strength_objective, human_endpoint_groups, onset_excess, strength_objective
from fit_graded_source_controls import experiment_response, prosody_accent, solve
from fit_graded_packet_protection import packet_contrast
from fit_joint_graded_controls import screen
from native_hift_excitation import SourceControl
from fit_grade_trajectory_replay import overstay_alignment, restores_residual
from admit_whisper_word_pairs import local_words
from prepare_signed_cadence import log_duration_change, paired_word_targets, select_scripts
from fit_signed_native_advance import word_weights
from score_signed_native_advance import ordered_response
from render_native_cadence_mask import transition_taper, warp
from fit_emitted_cadence import rank
from fit_emitted_graded_advance import PROBES, select as select_emitted_advance
from score_native_grade_response import compare
from training_suite.training.sophon_voice.data import transcript_digest
from training_suite.training.sophon_voice.latent_targets import _wav


POLICY = {
    "axis_scales": [3., 6., 80., 80.],
    "huber_delta": 1.,
    "ordinal_gate": .75,
    "min_common_word_fraction": .65,
}


def test_emitted_advance_preserves_both_clocks_and_independent_word_support():
    def response(errors, *, missed_words=0):
        return {"mean_absolute_error_ms": errors, "additional_word_checks": 0, "dropped_common_words": missed_words,
                "cursor_changed": True, "supported_words": 1}

    measurements = dict.fromkeys(PROBES, response([40., 40.]))
    measurements.update(negative16=response([2., 3.], missed_words=1), negative04=response([25., 30.]),
                        positive04=response([8., 48.]), positive16=response(None))
    rows = [{"family": "fitting-script", "targets": [{}], "measurements": measurements}]
    assert select_emitted_advance(rows) == "negative04"
    measurements["negative04"] = response([38., 40.])
    assert select_emitted_advance(rows) == "stock"


def recording(pitch, *, harmonicity=0., ctc=0):
    return {"word_axes": {"0": [pitch, harmonicity, 0., 0.]}, "word_edits": [ctc, 0]}


def case(medium, *, added_edits=0):
    return {
        "id": "reading",
        "style": "fear",
        "targets": {"0": [[1., 2.], [0., 0.], [0., 0.], [0., 0.]]},
        "arms": {
            "stock": recording(0.),
            "previous-light": recording(.1),
            "previous-strong": recording(.2),
            "low": recording(1.),
            "medium": recording(medium),
            "high": recording(2., ctc=added_edits),
            "other-direction": recording(0., harmonicity=None),
        },
    }


def evaluate(row):
    return compare([row], POLICY, "low", "medium", "high", ("previous-light", "previous-strong"))


def test_prosody_accent_from_a_mel_prefix_does_not_read_future_frames():
    frames = np.full((80, 24), -5.)
    frames[:45, 10:13] += 1.5
    frames[:45, 16:] -= 1.
    accent = prosody_accent(frames)
    np.testing.assert_array_equal(accent[:15], prosody_accent(frames[:, :15]))
    assert np.all(np.abs(accent) <= 1.)
    assert accent[10] > 0. > accent[16]


def test_prosody_fit_uses_local_response_for_opposing_word_directions():
    rows = []
    for direction in (-1., 1.):
        response = [[1., 0.], [0., 1.], [direction, 0.], [0., direction]]
        rows.append({"family": "fitting-script", "slopes": [response, response],
                     "target": [[direction * .6, 0.], [direction, 0.]]})
    _, constant_error, _ = solve(rows)
    learned, accent_error, _ = solve(rows, use_accent=True)
    assert accent_error < constant_error
    assert learned[1][2] > learned[0][2] > 0.
    tied, tied_error, _ = solve(rows, use_accent=True, tied_accent=True)
    assert tied_error < constant_error
    assert tied[1][2] == pytest.approx(2. * tied[0][2])


def test_packet_penalty_prefers_a_control_with_less_join_energy():
    word_response = [[1., 0.], [1., 0.], [0., 0.], [0., 0.]]
    rows = [{"family": "fitting-script", "slopes": [word_response, word_response],
             "target": [[.6, 0.], [1.2, 0.]]}]
    packet_response = np.tile([[[10.], [0.], [0.], [0.]]], (1, 2, 1, 1))
    flexible, _, _ = solve(rows, use_accent=True)
    protected, _, _ = solve(rows, use_accent=True, packet_slopes=packet_response)
    for before, after in zip(flexible, protected, strict=True):
        assert experiment_response(packet_response, np.asarray(after)).item() < (
            experiment_response(packet_response, np.asarray(before)).item()
        )
    assert protected[1][1] > protected[0][1] > 0.


def test_joint_controls_center_and_bounds_follow_native_actuators():
    command = [2.8, -3.8, -.4, 1.7]
    np.testing.assert_array_equal(scale_controls(command, GRID[CENTER]), command)
    np.testing.assert_allclose(scale_controls(command, GRID["pitch2-contrast2"]), [3., -4., -.54, 2.])


def test_joint_screen_preserves_the_order_of_both_measured_strengths():
    changed = "pitch0-contrast0"
    light = {arm: {"endpoint": 1., "projection": .25, "paired_packet_db": 0.} for arm in GRID}
    strong = {arm: {"endpoint": 1.1, "projection": .5, "paired_packet_db": 0.} for arm in GRID}
    strong[CENTER] = {"endpoint": 1., "projection": .5, "paired_packet_db": 0.}
    light[changed] = {"endpoint": .8, "projection": .3, "paired_packet_db": -.5}
    strong[changed] = {"endpoint": .8, "projection": .1, "paired_packet_db": -.75}
    rows = [{"family": "independent fitting script", "registered_words": 4, "shared_words": 4,
             "metrics": {"light": light, "strong": strong}}]
    baseline, _, valid = screen(rows, .65)
    assert baseline["ordered"] == 2
    assert [row["controls"] for row in valid] == [(changed, CENTER)]


def test_packet_measurement_uses_recorded_pcm_offsets(tmp_path):
    rate = 24000
    time = np.arange(rate * 2) / rate
    joins = list(range(3840, len(time), 7680))
    pulse = np.exp(-((time[:, None] - np.asarray(joins) / rate) / .025) ** 2).sum(axis=1)
    waveform = np.rint(8000 * (.01 + pulse) * np.sin(2 * np.pi * 50 * time)).astype("<i2")
    path = tmp_path / "shifted-packet-pulses.wav"
    _wav(path, waveform.tobytes())
    nominal = packet_contrast(path, digest(path))
    recorded = packet_contrast(path, digest(path), joins=joins)
    assert recorded["contrast_db"] > 0. > nominal["contrast_db"]


def test_reference_pitch_reads_original_mel_for_each_native_window():
    stock = torch.arange(24, dtype=torch.float32).reshape(1, 2, 12)
    sine = SimpleNamespace(_abs=[(0, 0, 0, 1), (0, 0, 0, 5)])
    decoder = SimpleNamespace(m_source=SimpleNamespace(l_sin_gen=sine))
    controls = SourceControl(decoder, torch.zeros(12, 2))
    modified = torch.zeros((2, 2, 4), dtype=torch.float64)
    original, = controls.reference_pitch_input(stock)(None, (modified,))
    expected = torch.stack((stock[0, :, 1:5], stock[0, :, 5:9])).to(modified)
    torch.testing.assert_close(original, expected, rtol=0., atol=0.)


@pytest.mark.parametrize("guard_sign", [1., -1.])
def test_protected_adam_step_removes_only_a_conflicting_direction(guard_sign):
    previous = torch.tensor([1., 2., 3.])
    parameter = torch.nn.Parameter(previous.clone())
    optimizer = torch.optim.AdamW([parameter], lr=.05)
    parameter.grad = torch.tensor([-1., 1., 1.])
    guard = torch.tensor([2. * guard_sign, 0., 0.])

    proposed = protected_optimizer_step(optimizer, (parameter,), (guard,))
    applied = (parameter - previous) @ guard

    assert parameter[1] < previous[1] and parameter[2] < previous[2]
    assert proposed * guard_sign > 0
    assert applied.item() == pytest.approx(min(0., proposed), abs=1e-7)


def test_adjacent_grade_loss_uses_only_shared_measured_axes():
    scale = torch.ones(3)
    supported = torch.tensor([[True, False, True]])
    low = torch.tensor([[.3, 0., 0.]])
    high = torch.tensor([[.15, 0., 0.]], requires_grad=True)
    target = torch.tensor([[1., 20., 0.]])
    low_anchor = (None, target * .5, supported, None, None)
    high_anchor = (None, target, supported, None, None)

    loss = adjacent_grade_loss(high, high_anchor, (low, low_anchor), 1, scale)
    loss.backward()

    assert loss.item() > 0 and high.grad[0, 0] < 0
    assert high.grad[0, 1] == 0
    missing = (None, target, torch.zeros_like(supported), None, None)
    assert adjacent_grade_loss(low, low_anchor, (high, missing), 0, scale) is None


def test_grade_curves_use_the_mask_common_to_every_arm():
    scored = evaluate(case(1.5))
    assert (scored["scored_cells"], scored["registered_cells"]) == (3, 4)
    assert scored["candidate_endpoint_loss"] == [0., 0.]
    assert (scored["ordered_steps"], scored["registered_steps"]) == (3, 3)
    assert scored["eligible"]


def test_anchored_order_does_not_award_missing_registered_measurements():
    row = case(1.5)
    row["arms"].update({name: row["arms"][grade] for name, grade in zip(BASELINE, ("low", "medium", "high"), strict=True)})
    projections = fixed_projections([row], POLICY)
    assert fixed_order(projections, BASELINE)[0] == [1, 1, 1]
    assert fixed_order(projections, (BASELINE[0], "other-direction", BASELINE[2]))[0] == [1, 0, 0]


def test_human_word_admission_keeps_unambiguous_matches_away_from_edits():
    reference = "we took the night train back home".split()
    supported = dict.fromkeys(range(len(reference)))
    changed_end = "we took the night train back today".split()
    inserted_word = "we took the late night train back home".split()

    assert local_words(reference, (changed_end, inserted_word), supported) == {1, 4}
    del supported[2]
    assert local_words(reference, (changed_end, inserted_word), supported) == {4}
    repeated_start = "we took the we took the night train back home".split()
    assert 1 not in local_words(reference, (repeated_start,), dict.fromkeys(range(len(reference))))


def test_signed_cadence_reserves_both_text_families_and_ignores_missing_arms():
    transcripts = {f"{family}_{index:02d}_{pace}": f"{family} reading number {index}"
                   for family in ("rainbow", "sentences") for index in range(3)
                   for pace in ("regular", "fast", "slow")}
    del transcripts["rainbow_00_fast"]
    splits = select_scripts(transcripts, {transcript_digest("sentences reading number 0")})
    assert {row["script"] for row in splits["fit"] + splits["held"]} == {
        "rainbow_01", "rainbow_02", "sentences_01", "sentences_02"}
    assert set(row["script"] for row in splits["fit"]).isdisjoint(row["script"] for row in splits["held"])


def test_signed_cadence_keeps_each_clock_and_direction_separate():
    regular = {"ctc": {"start_s": .1, "end_s": .3}, "whisper": [.1, .3]}
    slow = {"ctc": {"start_s": .1, "end_s": .4}, "whisper": [.1, .5]}
    fast = {"ctc": {"start_s": .1, "end_s": .25}, "whisper": [.1, .2]}
    longer = log_duration_change(regular, slow)
    shorter = log_duration_change(regular, fast)
    assert 0 < longer["ctc"] < longer["whisper"]
    assert shorter["whisper"] < shorter["ctc"] < 0


def test_cadence_pair_admits_only_words_supported_in_both_originals():
    span = {"ctc": {"start_s": .1, "end_s": .3}, "whisper": [.1, .3], "start_s": .1, "end_s": .3}
    word_spans = dict.fromkeys(range(5), span)
    observations = {"regular": ((0, 0), word_spans, {1, 2, 3}),
                    "slow": ((1, 0), word_spans, {0, 1, 2, 3}),
                    "fast": ((1, 0), word_spans, {3})}
    reference = "we need some extra time".split()
    slow = paired_word_targets(observations, reference, "slow")
    fast = paired_word_targets(observations, reference, "fast")
    assert [word["index"] for word in slow["word_targets"]] == [1, 2, 3]
    assert slow["eligible_for_word_fit"]
    assert [word["index"] for word in fast["word_targets"]] == [3]
    assert not fast["eligible_for_word_fit"]


def test_signed_cadence_word_weights_use_partial_native_frames():
    np.testing.assert_allclose(word_weights(np.array([0., .16, .32, .44]), .08, .35), [.5, 1., .25])


def test_signed_cadence_order_uses_common_words_and_excludes_ties():
    def spans(duration, count=4):
        return {index: {"ctc": {"start_s": float(index), "end_s": index + duration},
                        "whisper": [float(index), index + duration]} for index in range(count)}

    candidates = {"stock": spans(.2), "slow-50": spans(.22), "slow-100": spans(.25), "slow-150": spans(.25)}
    assert ordered_response(candidates, "slow", 4)["ordered_steps"] == 4
    candidates["slow-150"] = spans(.30, count=2)
    assert ordered_response(candidates, "slow", 4)["ordered_steps"] == 0


def test_bidirectional_decoder_warp_keeps_committed_frames_identical():
    mel = torch.arange(20, dtype=torch.float32).reshape(1, 2, 10)
    weights = np.array([0., 1., .5, 1., 0., 0., 1., .75, 0., 1.])
    stock, stock_edges = warp(mel, weights, 1., True)
    assert stock is mel
    np.testing.assert_array_equal(stock_edges, np.arange(11))
    for ratio in (.7, 1.4):
        early, early_edges = warp(mel[..., :6], weights[:6], ratio, False)
        final, final_edges = warp(mel, weights, ratio, True)
        torch.testing.assert_close(early, final[..., :early.shape[-1]], atol=0, rtol=0)
        np.testing.assert_array_equal(early_edges, final_edges[:7])
        np.testing.assert_allclose(np.diff(final_edges)[weights == 0], 1., rtol=0, atol=1e-12)
        assert final.shape[-1] == round(final_edges[-1])


def test_cadence_transition_taper_recovers_causally_without_changing_stock():
    weights = np.full(9, .75)
    boundaries = np.array([False, True, False, False, False, True, False, False, False])
    tapered = transition_taper(weights, boundaries, 3)
    np.testing.assert_allclose(tapered, .75 * np.array([1., 0., 7/27, 20/27, 1., 0., 7/27, 20/27, 1.]))
    for end in range(1, len(weights) + 1):
        np.testing.assert_array_equal(
            transition_taper(weights[:end], boundaries[:end], 3), tapered[:end],
        )
    mel = torch.arange(18, dtype=torch.float32).reshape(1, 2, 9)
    stock, edges = warp(mel, tapered, 1., True)
    assert stock is mel
    np.testing.assert_array_equal(edges, np.arange(10))
    for ratio in (.7, 1.4):
        _, edges = warp(mel, tapered, ratio, True)
        np.testing.assert_allclose(np.diff(edges)[boundaries], 1., rtol=0, atol=1e-12)


def test_emitted_cadence_fit_preserves_word_and_tail_checks():
    options = ["slow-1", "slow-2", "slow-3"]
    events = {name: {"changes": {clock: [level] for clock in ("ctc", "whisper")},
                     "new_word_checks": 0, "tail_supported": True, "added_excessive_tail": False}
              for name, level in zip(options, [.1, .2, .3], strict=True)}
    row = {"pace": {"slow": {"supported": True, "encoded_targets": {"ctc": [.2], "whisper": [.2]}, "arms": events}}}
    eligible = rank([row], "slow", options)[0]
    assert eligible["eligible"]
    assert eligible["script_mean_error"] == pytest.approx(0.)
    events["slow-3"]["new_word_checks"] = 1
    verdict = rank([row], "slow", options)[0]
    assert verdict["ordered_steps"] == 6
    assert not verdict["eligible"]


def test_endpoint_matches_cannot_hide_word_errors_or_a_reversed_step():
    scored = evaluate(case(2.5, added_edits=1))
    assert scored["target_agreement_pass"]
    assert scored["ordered_steps"] == 2
    assert scored["additional_word_checks"] == 1
    assert not scored["eligible"]


def test_lexical_code_targets_include_projection_context_and_dropped_tokens():
    def keep65(start, size):
        return (torch.arange(start, start + size) % 26 != 25).repeat_interleave(2)

    engine = SimpleNamespace(keep65=keep65)
    projection = SimpleNamespace(conv2=SimpleNamespace(kernel_size=(3,)), pre_lookahead_len=3)
    mask = contributing_code_mask(engine, projection, (0, 10, 6, 7), "cpu")
    # The emitted positions are 24, 26 and 27. Position 25 still conditions neighbors.
    assert mask.nonzero().flatten().tolist() == list(range(22, 31))


def test_order_loss_requires_reference_magnitude_and_adjacent_progression():
    endpoints = torch.tensor([[[1.5, 0., 0.], [3., 0., 0.]]])
    steps = torch.tensor([.5, .25, .25])
    ordered = torch.tensor([[[1.5, 0., 0.]], [[2.25, 0., 0.]], [[3., 0., 0.]]])
    exact, measured = strength_objective(ordered, endpoints, steps)
    weak, _ = strength_objective(ordered * .1, endpoints, steps)
    reversed_order, _ = strength_objective(ordered.flip(0), endpoints, steps)
    torch.testing.assert_close(measured, steps)
    assert exact == 0
    assert weak > exact
    assert reversed_order > weak


def test_calibrated_order_starts_from_emitted_projections_even_when_the_model_proxy_differs():
    endpoints = torch.tensor([[[1.5, 0., 0.], [3., 0., 0.]]])
    start = torch.tensor([[[1.2, 0., 0.]], [[2.1, 0., 0.]], [[2.9, 0., 0.]]])
    emitted = torch.tensor([.05, .02, .11])
    _, observed = calibrated_strength_objective(start, endpoints, None, emitted, start)
    torch.testing.assert_close(observed, torch.tensor([.05, -.03, .09]))
    changed = start.clone()
    changed[1, 0, 0] += .15
    _, observed = calibrated_strength_objective(changed, endpoints, None, emitted, start)
    torch.testing.assert_close(observed, torch.tensor([.05, .02, .04]))


def test_human_target_admits_only_one_strong_grade_on_a_verified_native_span():
    text = "You can stay here."
    pin = transcript_digest(text)
    anchor = {"id": "reading", "latent_sha256": "latent", "waveform_sha256": "wave", "window_s": [.3, .6]}
    take = dict(anchor, tagged_text=text, audio_seconds=1., native_replay_exact=True)
    label = {
        "text": text, "text_sha256": pin, "index": 2, "word": "stay", "neighborhood": ["can", "stay", "here"],
        "native": anchor, "direction": "happiness", "neutral": {"window_s": [.2, .6]},
        "endpoint": {"pitch_st": 4.5, "periodicity_db": -1.5, "duration_change_in_agreed_word_span_ms": 100.},
    }
    target, = human_endpoint_groups([label], {"reading": take}, set())["reading", "happiness"]
    assert target["native"] == {"start_s": .3, "end_s": .6}
    assert target["targets"] == pytest.approx([4.5, -1.5, -.22314355])
    with pytest.raises(ValueError, match="protected-split"):
        human_endpoint_groups([label], {"reading": take}, {pin})
    with pytest.raises(ValueError, match="protected-split"):
        human_endpoint_groups([label], {"reading": dict(take, waveform_sha256="changed")}, set())
    second = dict(label, actor="second", endpoint=dict(label["endpoint"], pitch_st=-1.5))
    first = dict(label, actor="first")
    merged, = human_endpoint_groups([first, second], {"reading": take}, set(), merge_readers=True)["reading", "happiness"]
    assert merged["targets"] == pytest.approx([1.5, -1.5, -.22314355])
    with pytest.raises(ValueError, match="protected-split"):
        human_endpoint_groups([first, first], {"reading": take}, set(), merge_readers=True)
    misaligned = dict(second, native=dict(anchor, window_s=[.35, .6]))
    with pytest.raises(ValueError, match="one independently timed native anchor"):
        human_endpoint_groups([first, misaligned], {"reading": take}, set(), merge_readers=True)


def test_generated_overstay_keeps_the_clean_token_boundary_without_relabeling_other_tokens():
    failed = [0, 1, 1, 1, 1, 1, 2, 3, 3, 4]
    clean = [0, 1, 1, 2, 4]
    assert overstay_alignment(failed, clean) == ([2, 3, 4, 5], [2, 2, 2, 2])
    assert overstay_alignment(clean, clean) == ([], [])


def test_residual_rehearsal_requires_a_separate_recovery_on_the_measured_clocks():
    edits = {"failed": [0, 3], "retained": [0, 2], "code": [1, 3], "residual": [0, 2]}
    assert restores_residual(edits)
    assert not restores_residual(dict(edits, code=[0, 2]))
    assert not restores_residual(dict(edits, residual=[1, 2]))
    assert not restores_residual(dict(edits, failed=[0, 2]))


def test_generated_code_donor_prefers_an_exact_clean_timeline_to_a_same_grade_mismatch():
    take = dict.fromkeys(CLOCK_FIELDS, 1)
    controls = {"stock": take, "reference-medium": dict(take, replay_samples=2), "reference-low": take}
    edits = {"stock": [0, 0], "reference-medium": [0, 0], "reference-low": [1, 0]}
    assert choose_donor(take, controls, edits, "medium") == ("stock", True)
    edits["stock"] = [0, 1]
    assert choose_donor(take, controls, edits, "medium") == ("reference-medium", False)


def test_emitted_selection_uses_shared_clean_progression_and_keeps_comparable_cells():
    row = case(1.5)
    row["arms"] = {"stock": recording(0.)}
    for family in FAMILIES:
        for grade in GRADES:
            row["arms"][f"{family}-{grade}"] = recording(.1)
    for grade, pitch in zip(GRADES, (1., 1.5, 2.), strict=True):
        row["arms"][f"expanded-{grade}"] = recording(pitch)
        row["arms"][f"mid-repair-{grade}"] = recording(pitch, harmonicity=None)
        row["arms"][f"word-delta-{grade}"] = recording(pitch, ctc=1)
    baseline, best, curves = select_curve([row], POLICY)
    assert len(curves) == len(FAMILIES) ** len(GRADES)
    assert best["eligible"]
    assert [best[grade] for grade in GRADES] == [f"expanded-{grade}" for grade in GRADES]
    assert best["scored_cells"] == baseline["scored_cells"] == 4


def test_missing_proposal_cell_pays_loss_on_the_reference_support():
    row = case(1.5)
    for grade in GRADES:
        row["arms"][f"reference-{grade}"] = recording(.1)
    row["arms"]["medium"] = recording(1.5)
    row["arms"]["high"] = recording(2., harmonicity=None)
    assert fixed_support_endpoints([row], POLICY, "low", "high") == pytest.approx([0., .25])
def test_high_onset_fit_preserves_lower_knots_and_penalizes_only_excess_steps():
    initial = torch.full((1, 3, 4), .1)
    knots = GradeKnots(initial, high_only=True)
    with torch.no_grad():
        knots.coefficients.fill_(.5)
        knots.basis.fill_(.5)
    torch.testing.assert_close(knots(0, 0), initial[0, 0], rtol=0, atol=0)
    torch.testing.assert_close(knots(0, 1), initial[0, 1], rtol=0, atol=0)
    assert not torch.equal(knots(0, 2), initial[0, 2])

    baseline = ([(1, 6)], torch.tensor([.02]))
    normal = torch.tensor([0., .01, .03, .02, .01, 0.])
    hot = torch.tensor([0., .01, .04, .02, .01, 0.], requires_grad=True)
    assert onset_excess(normal, baseline).item() == 0.
    loss = onset_excess(hot, baseline)
    loss.backward()
    assert loss.item() > 0.
    assert hot.grad[2] > 0.
