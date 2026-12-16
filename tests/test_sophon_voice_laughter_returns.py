from collections import Counter
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice")
)
import fit_pause_spectrum as pause
import register_laughter_returns as registration
import extract_laughter_returns as extraction
import fit_laughter_return as detector
import fit_laugh_excitation as excitation_fit
import fit_word_laugh_spectrum as spectrum
from fit_laugh_coupled_pitch import shift_detail
from fit_laugh_rollout_rehearsal import align_history
from fit_laugh_text_trajectory import LaughterMemory, laughter_marks
from render_laugh_text_trajectory import held_requests, rehearsal_requests
from fit_word_laugh_hift import SpectralControl
from native_hift_excitation import SourceControl, smooth_frames
from native_hift_replay import DecodeWindow, render_with_excitation
import plan_expression_returns as plan
import package_expression_returns as pack
from prepare_expression_trajectory_triplets import voiced_targets


def test_text_trajectory_only_adjusts_native_laughter_span_members():
    engine = SimpleNamespace(S=SimpleNamespace(EV_NC=3), MK=SimpleNamespace(SP={"laughter": 0}))
    memory = torch.randn(6, 12, generator=torch.Generator().manual_seed(66))
    events = torch.zeros(4, 5)
    events[0, 4] = 1.
    events[2, 3] = 1.
    marks = laughter_marks(engine, memory, 4, 2, {"evv": events})
    assert marks.tolist() == [False, False, False, False, True, False]
    model = LaughterMemory(12, 4, .25)
    with torch.no_grad():
        model.up.weight.fill_(.4)
    assert model(memory, marks, 0.) is memory
    assert model(memory, torch.zeros_like(marks)) is memory
    adjusted = model(memory, marks)
    assert torch.equal(adjusted[~marks], memory[~marks])
    assert not torch.equal(adjusted[marks], memory[marks])
    torch.testing.assert_close(model(memory, marks, .5) - memory, (adjusted - memory) * .5)


def test_held_text_trajectory_keeps_stock_order_and_reuses_original_pitch_seeds():
    plan = {"rows": [{"id": "case", "split": "dev", "text": "Some speech.",
                      "native": {"neutral": "plain", "directed": "marked"}}]}
    capture = {"rows": [
        {"id": "plain", "waveform_sha256": "a", "language": "en", "tagged_text": "Some speech."},
        {"id": "marked", "waveform_sha256": "b", "language": "en", "tagged_text": "<laughter>Some speech.</laughter>"},
    ]}
    rows = held_requests(plan, capture)
    assert [row["arm"] for row in rows] == ["neutral", "zero", "half", "full"]
    assert [row["seed_offset"] for row in rows] == [0, 1, 1, 1]
    assert set(row["tagged_text"] for row in rows[1:]) == {"<laughter>Some speech.</laughter>"}


def test_rehearsal_aligns_acoustic_history_without_fabricating_skipped_cursors():
    stock = torch.arange(7.)[:, None]
    generated = stock + 100.
    history, covered = align_history(stock, [0, 0, 1, 1, 2, 2, 3], generated, [0, 0, 0, 2, 2, 3, 3])
    torch.testing.assert_close(history[:, 0], torch.tensor([100., 102., 2., 3., 103., 104., 106.]))
    assert covered.tolist() == [True, True, False, False, True, True, True]
    assert torch.equal(stock[:, 0], torch.arange(7.))


def test_rehearsal_requests_exclude_held_scripts_and_preserve_paired_seeds():
    plan = {"rows": [
        {"id": "train", "split": "train", "text": "Training sentence.", "native": {"directed": "train-directed"}},
        {"id": "dev", "split": "dev", "text": "Held sentence.", "native": {"directed": "held-directed"}},
    ]}
    capture = {"rows": [
        {"id": "held-directed", "language": "en", "tagged_text": "<laughter>Held sentence.</laughter>",
         "waveform_sha256": "held"},
        {"id": "train-directed", "language": "en", "tagged_text": "<laughter>Training sentence.</laughter>",
         "waveform_sha256": "train"},
    ]}
    rows = rehearsal_requests(plan, capture, {"train"})
    assert [(row["script"], row["strength"], row["seed_offset"]) for row in rows] == [
        ("train", .5, 1), ("train", 1., 1),
    ]
    with pytest.raises(ValueError, match="exclude held scripts"):
        rehearsal_requests(plan, capture, {"train", "dev"})


def test_graded_word_targets_keep_observed_direction_and_both_original_durations():
    takes = []
    for name, ctc_end, whisper_end in (("plain", .1, .15), ("light", .14, .2), ("strong", .24, .23)):
        take = {"id": name, "words": [{"index": 0, "alignment": {
            "ctc": {"start_s": 0., "end_s": ctc_end}, "whisper": [0., whisper_end],
        }}]}
        takes.append(take)
    neutral, light, strong = takes
    label = {"plain": "plain", "word": "yes", "relative_word": 0, "excluded": False, "paired_weight": .4}
    result, = voiced_targets(light, strong, neutral, {
        "light": {0: {**label, "pitch_delta_st": 2., "hnr_delta_db": .5}},
        "strong": {0: {**label, "pitch_delta_st": -1., "hnr_delta_db": 2.}},
    })
    assert result["pitch_change_st"] == [0., 2., -1.]
    assert result["duration_change_ms"] == {"ctc": [0., 40., 140.], "whisper": [0., 50., 80.]}


def test_graded_directions_can_share_an_anchor_without_crossing_script_splits():
    from fit_graded_native_delivery import validate_case_splits

    fear = {"id": "hall-fear", "native_id": "hall", "text": "I heard you calling.", "split": "train", "style": "fear"}
    quiet = {**fear, "id": "hall-whisper", "style": "whisper"}
    validate_case_splits([fear, quiet])
    with pytest.raises(ValueError, match="one capture and split"):
        validate_case_splits([fear, {**quiet, "split": "dev", "text": "I heard you calling!"}])
    with pytest.raises(ValueError, match="distinct delivery directions"):
        validate_case_splits([fear, {**quiet, "style": "fear"}])


def test_graded_decoder_component_pair_requires_clean_words_and_the_same_native_schedule():
    from classify_grade_training_replay import CLOCK_FIELDS
    from prepare_graded_component_pairs import exact_donor

    schedule = {field: "original" for field in CLOCK_FIELDS}
    takes = {"light": schedule, "strong": {**schedule, "native_decoder_batches": "shifted"}, "stock": schedule}
    edits = {"light": [0, 2], "strong": [0, 0], "stock": [0, 0]}
    assert exact_donor("light", ("strong", "stock"), takes, edits) == ("stock", "same-timeline")
    assert exact_donor("light", ("strong", "stock"), takes, {**edits, "stock": [1, 0]}) == (None, "changed-timeline")
    assert exact_donor("light", ("strong", "stock"), takes, {**edits, "strong": [1, 0], "stock": [1, 0]}) == (
        None, "no-clean-donor"
    )


def test_measured_grade_timing_uses_each_independent_stock_word_duration():
    from fit_graded_emitted_repair import endpoint_values

    axes = {
        "pitch_st": {"observed": 1., "target": 3.},
        "harmonicity_db": {"observed": None, "target": 2.},
        "ctc_duration_ms": {"observed": 50., "target": 100.},
        "whisper_duration_ms": {"observed": 50., "target": 100.},
    }
    spans = {"ctc": {"start_s": 0., "end_s": .1}, "whisper": (0., .2)}
    observed, target = endpoint_values(axes, spans)
    assert observed == [1., None, pytest.approx(-np.log([1.5, 1.25]).mean())]
    assert target == [3., 2., pytest.approx(-np.log([2., 1.5]).mean())]
    assert endpoint_values(axes, None) == ([1., None, None], [3., 2., None])


def test_stock_factorial_compares_each_arm_on_common_acoustic_cells(monkeypatch):
    from score_graded_stock_factorial import ARMS, compare_case

    stub = SimpleNamespace(measures=lambda index, audio: audio[index])
    monkeypatch.setitem(sys.modules, "score_graded_native_delivery", stub)
    values = {"stock": [10., 8.], "directed": [12., 7.],
              "stock_codes": [11., None], "stock_residual": [10.5, 7.]}
    anchors = {arm: {0: 0} for arm in ARMS.values()}
    audio = {arm: {0: values[arm]} for arm in ARMS.values()}
    result = compare_case({0: [2., -1.]}, anchors, audio, np.ones(2))
    assert result["registered_cells"] == 2
    assert result["common_cells"] == 1
    assert result["arms"]["directed"]["signed_projection"] == 1.
    assert result["arms"]["stock_codes"]["signed_projection"] == .5
    assert result["arms"]["stock_residual"]["signed_projection"] == .25


def test_stock_factorial_hybrid_requires_two_acoustic_gains_and_word_retention():
    from score_graded_stock_factorial import preferred_hybrid

    arms = {arm: {"signed_projection": projection, "mean_absolute_scaled_error": error}
            for arm, projection, error in (("stock", 0., .9), ("directed", .1, .8),
                                          ("stock_codes", .2, .6), ("stock_residual", .3, .7))}
    row = {"common_cells": 12, "arms": arms, "edits": {"stock_codes": [0, 1], "stock_residual": [0, 0]}}
    assert preferred_hybrid(row) == "stock_residual"
    row["edits"]["stock_codes"] = [0, 0]
    assert preferred_hybrid(row) == "stock_codes"
    arms["stock_codes"]["signed_projection"] = .05
    arms["stock_residual"]["mean_absolute_scaled_error"] = .81
    assert preferred_hybrid(row) is None


def test_generated_residual_rehearsal_keeps_timing_and_gradients(monkeypatch):
    import fit_graded_lexical_rehearsal as rehearsal

    frames = torch.zeros((3, 1))
    logits = torch.zeros((1, 2))
    timing = torch.zeros(1)

    def forecast(engine, core, frames, memory, clock, condition, *, training):
        return frames + condition, timing, timing

    monkeypatch.setattr(rehearsal, "predicted_frames", forecast)
    monkeypatch.setattr(rehearsal, "emit", lambda adapter, frames, count: (logits, None, frames))
    core = SimpleNamespace(m2=lambda values: (None, None, values))
    example = rehearsal.GeneratedExample(
        "fixture", "breath", (0, 1.), frames, frames, None, {}, (frames, timing, timing),
        logits.log_softmax(-1), frames, None, None, [],
        [(0, 3, slice(0, 3), torch.tensor([True, False, True]), torch.ones((2, 1)))],
    )
    condition = torch.zeros(1, requires_grad=True)
    loss, _ = rehearsal.lexical_loss(None, core, example, condition)
    loss.backward()
    torch.testing.assert_close(condition.grad, torch.tensor([-.5]))


def test_source_noise_ramp_uses_the_same_coordinates_in_overlapping_windows():
    source = SimpleNamespace(_abs=[(None, None, True, 0)])
    fake_hift = SimpleNamespace(m_source=SimpleNamespace(l_sin_gen=source))
    controls = torch.tensor([[1., -2.], [-1., 3.], [.6, -3.], [0., 2.]])
    controller = SourceControl(fake_hift, controls)
    hop = spectrum.HOP
    phase = torch.full((1, 4 * hop, 1), 120.)
    noise = torch.full((1, 4 * hop, 2), .04)
    voiced = torch.ones_like(phase)
    value = (noise + .2, voiced, noise)
    full, _, _ = controller.noise(None, (phase,), value)
    source._abs = [(None, None, False, 1)]
    part, _, _ = controller.noise(None, (phase[:, hop:],), tuple(t[:, hop:] for t in value))
    assert not torch.equal(full, value[0])
    assert torch.equal(part, full[:, hop:])
    unvoiced, _, _ = controller.noise(None, (torch.zeros_like(phase[:, hop:]),), tuple(t[:, hop:] for t in value))
    assert torch.equal(unvoiced, value[0][:, hop:])


def test_waveform_calibration_fit_accounts_for_pitch_and_noise_cross_response():
    truth = np.array([[.3, -.4], [.75, .5]])
    response = np.array([[.9, .15], [.25, -.8]])
    observations = []
    for index, frame in enumerate((.1, .2, .7, 1.4)):
        design = np.array([1., frame])
        observations.append({
            "speaker": f"speaker-{index // 2}", "script": str(index),
            "design": design, "jacobian": response, "target": response @ (design @ truth),
        })
    np.testing.assert_allclose(excitation_fit.train(observations, 1e-9), truth, atol=1e-7)
    state = np.array([[1., 0.], [1., 1.], [1., -1.], [1., 0.]])
    np.testing.assert_array_equal(smooth_frames(state[:-1]), smooth_frames(state)[:-1])


def test_coupled_pitch_moves_only_bounded_low_band_detail_on_available_frames():
    profile = torch.full((1, spectrum.MEL_BINS, 32), -5.)
    profile[:, 8] = -2.
    profile[:, 65] = -2.
    shift = np.linspace(-2, 2, 32)
    policy = {"maximum_mel_shift_db": 3., "low_frequency_flat_hz": 1200, "low_frequency_cutoff_hz": 2500}
    moved = shift_detail(profile, shift, policy)
    assert shift_detail(profile, np.zeros_like(shift), policy) is profile
    assert torch.equal(moved[:, 64:], profile[:, 64:])
    assert not torch.equal(moved[:, :12], profile[:, :12])
    assert float((moved - profile).abs().max()) <= 3. / spectrum.DB_PER_LOG_AMPLITUDE + 1e-6
    torch.testing.assert_close(shift_detail(profile[..., :17], shift[:17], policy), moved[..., :17])


def test_held_spectrum_is_causal_bounded_and_zero_at_disabled_strength():
    rng = np.random.default_rng(10)
    mel = rng.normal(-4., 1., (spectrum.MEL_BINS, 89)).astype(np.float32)
    mel[:, 15:21] = -12.
    checkpoint = {
        "native_log_amplitude_floor": -9.,
        "coefficients": rng.normal(0., .5, (1 + 2 * spectrum.GROUPS, spectrum.GROUPS)).tolist(),
    }
    full = spectrum.residual_bins(mel, checkpoint, 1.)
    np.testing.assert_array_equal(spectrum.residual_bins(mel, checkpoint, 0.), np.zeros_like(mel))
    np.testing.assert_array_equal(spectrum.residual_bins(mel, checkpoint, .5), full / 2)
    np.testing.assert_allclose(spectrum.residual_bins(mel[:, :72], checkpoint, 1.), full[:, :72], atol=1e-7)
    assert np.max(np.abs(full)) <= spectrum.MAX_DB / spectrum.DB_PER_LOG_AMPLITUDE + 1e-7
    assert not full[:, 15:21].any()


def test_scheduled_hift_fit_keeps_order_and_differentiates_emitted_samples():
    class Decoder:
        @staticmethod
        def decode(mel, excitation, *, finalize):
            return mel[:, 0] + excitation

    mel = torch.arange(6, dtype=torch.float32).reshape(1, 1, 6).requires_grad_()
    # The first decoder call emits the second slice of this batch. The cursor
    # must still append slices in the order requested by the recorded schedule.
    batches = [[
        DecodeWindow(2, 6, torch.full((1, 4), 4.), True, ((1, 1, 3),)),
        DecodeWindow(0, 4, torch.full((1, 4), 2.), False, ((0, 0, 4),)),
    ]]
    out = render_with_excitation(Decoder(), mel, batches, recompute=True)
    torch.testing.assert_close(out, torch.tensor([1., 1.5, 2., 2.5, 3.5, 4., 4.5]))
    out.sum().backward()
    torch.testing.assert_close(mel.grad, torch.tensor([[[.5, .5, .5, 1., .5, .5]]]))


def test_waveform_control_is_exact_at_zero_and_scales_positive_strength():
    model = SpectralControl()
    generator = torch.Generator().manual_seed(31)
    with torch.no_grad():
        model.coefficients.normal_(generator=generator)
    mel = torch.randn(1, spectrum.MEL_BINS, 29, generator=generator)
    features = torch.randn(29, 1 + 2 * spectrum.GROUPS, generator=generator)
    activity = torch.ones(29)
    activity[8:12] = 0
    full = model(mel, features, activity)
    assert torch.equal(model(mel, features, activity, 0.), mel)
    assert torch.equal(full[..., 8:12], mel[..., 8:12])
    torch.testing.assert_close(model(mel, features, activity, .5) - mel, (full - mel) / 2)
    torch.testing.assert_close(model(mel[..., :23], features[:23], activity[:23]), full[..., :23])


def test_distinct_controls_and_total_spending_limit():
    requests = []
    for g in plan.SCRIPTS:
        prompts = plan.prompts({"george": "one", "jessica": "two"}, g)
        requests.extend(plan.register(prompts, None)["rows"])
    assert len({r["id"] for r in requests}) == len(requests) == 252
    assert sum(r["estimated_characters"] for r in requests) == 10000
    assert set(Counter((r["speaker"], r["text"]) for r in requests).values()) == {3}
    for r in requests:
        cue = r["requested_cue"]
        payload = r["payload"]["text"]
        if cue:
            i = r["cue_character_index"]
            assert payload.split("[")[0].rstrip() == r["text"][:i].rstrip()
            assert payload.split("]")[1].lstrip() == r["text"][i:]
        else:
            assert payload == r["text"]


def test_terminal_and_internal_are_mutually_exclusive():
    p = plan.prompts({"george": "one", "jessica": "two"}, "returns", 1)
    p["prompts"][1]["terminal"] = True
    with pytest.raises(ValueError, match="terminal"):
        plan.register(p, None)


def take(cue):
    return dict(
        id=cue or "control",
        requested_cue=cue,
        requested_style="laugh" if cue else "neutral",
        sha256=cue or "plain",
        text="Yes. Sure.",
        speaker="a",
        script_family="b",
        provider_voice_id="v",
        words=[
            dict(alignment=dict(ctc=dict(start_s=0.1, end_s=0.4))),
            dict(alignment=dict(ctc=dict(start_s=0.8, end_s=1.0))),
        ],
        cue_character_index=5,
        samples=36000,
        lexical_exact_both=True,
        listening=dict(heard="present" if cue else "absent"),
    )


def test_pairing_requires_audible_laughter_and_independent_timings():
    a, b = take(None), take("laughs")
    assert pack.pair(a, b)["excluded"] == []
    assert pack.bracket(b, 1) == [9600, 19200]
    assert pack.bracket(b, 0) == [0, 2400]
    assert pack.bracket(b, 2) == [24000, 36000]
    for index in [0, len(b["text"])]:
        assert (
            "placement" in pack.pair(a, dict(b, cue_character_index=index))["excluded"]
        )
    with pytest.raises(ValueError, match="same speaker"):
        pack.pair(a, dict(b, speaker="other"))
    b["listening"]["heard"] = "uncertain"
    a["words"][1]["alignment"] = None
    b["lexical_exact_both"] = False
    assert set(pack.pair(a, b)["excluded"]) == {
        "listening",
        "plain_timing",
        "directed_transcript",
    }


def test_nested_intervals_and_touching_endpoints():
    other = registration.overlap_index([(0, 8), [1, 3], (2, 5), [10, 12]])
    assert registration.blocked((7, 9), other)
    assert not registration.blocked([8, 10], other)


def context(i, label, start, annotation):
    return dict(
        label=label,
        id=i,
        event_id=i,
        annotation=annotation,
        following=1,
        speaker="voice",
        track="mic",
        track_sha256="pin",
        meeting="t",
        source_interval_s=[start, start + 2],
        gap_s=[start + 0.5, start + 1],
        speech=[
            dict(interval_s=[start, start + 0.5]),
            dict(interval_s=[start + 1, start + 2]),
        ],
    )


def test_disjoint_matched_pairs_and_publisher_alignment():
    a, b = (
        context("a", "laughter", 0, "nice day"),
        context("b", "plain", 2, "good luck"),
    )
    pool = dict(heldout=[], validation=[], train=[a, b])
    assert not registration.select(pool, {("good", "luck")})
    rows = registration.select(pool, set())
    assert len(rows) == 2
    extraction.validate(rows)
    with pytest.raises(ValueError, match="crossover"):
        extraction.validate([rows[0], dict(rows[1], split="validation")])
    with pytest.raises(ValueError, match="context"):
        extraction.validate([rows[0], dict(rows[1], gap_s=[2.4, 3])])
    assert not registration.select(dict(pool, train=[a, dict(b, track="mic2")]), set())


@pytest.mark.parametrize("preceding", [True, False])
def test_causal_features_do_not_see_the_suffix(preceding):
    x = np.random.default_rng(79).normal(size=12000)
    ticks = np.arange(4480, 10000, 320)
    result = detector.features(x, ticks, preceding=preceding)
    x[ticks[6] :] = 0
    np.testing.assert_array_equal(
        result[:7], detector.features(x, ticks, preceding=preceding)[:7]
    )
    with pytest.raises(ValueError):
        detector.features(x, np.array([320]))


def test_first_detection_cannot_hide_an_early_trigger():
    p = dict(maximum_delay_ms=160, early=0.05, recall=0.5, persistence=[1, 2])
    scores = [np.array([1.0, 1.0, 1.0]), np.array([0.0, 1.0, 1.0])]
    rows = [
        dict(id=s, label=s, elapsed=np.array([320, 3200, 3520]), onset=640)
        for s in ["laughter", "plain"]
    ]
    result = detector.measure(rows, scores, 1, p)
    assert [v["outcome"] for v in result["rows"]] == ["early", "hit"]
    assert not result["safe"]
    np.testing.assert_array_equal(detector.sustained(scores, 2)[1], [0, 0.5, 1])
    best, _ = detector.choose(rows, scores, p)
    assert best["passes"] and best["width"] == 2


def test_reduce_only_excess_and_do_not_optimize_unselected_speech():
    x = torch.tensor([[-80.0, -30.0, -34.0], [-26.0, -30.0, -55.0]], requires_grad=True)
    target = pause.reduction_target(x.detach(), -40.0, 8.0)
    assert target[0].tolist() == [-80.0, -38.0, -40.0]
    mask = torch.tensor([[False, True, False], [False, False, False]])
    loss = pause.pooled_gap_error(x, target, mask)
    assert loss.item() == pytest.approx((8 / 12) ** 2)
    loss.backward()
    assert (x.grad != 0).tolist() == mask.tolist()
    assert pause.pooled_gap_error(x, x, mask).item() == 0


def test_only_paired_training_text_enters_targets(monkeypatch):
    source = dict(labels="path", sha256="pin", sites=3)
    p = dict(paired_gaps=source, joined=True, relative_speech=True)
    r = dict(
        text="hello world",
        shared=[0, 1, 2],
        contrasts=[dict(index=i, difference=dict(low=3 * i)) for i in range(3)],
    )
    monkeypatch.setattr(pause, "read_pinned", lambda *_: dict(rows=[r]))
    monkeypatch.setattr(
        pause, "rows_for", lambda _, split: {0: dict(tagged_text=split)}
    )
    assert pause.paired_reduction(p) == 3
    source["quantile"] = 0.75
    assert pause.paired_reduction(p) == 4.5
    r["text"] = "held!"
    with pytest.raises(ValueError, match="overlaps"):
        pause.paired_reduction(p)


def test_resuming_audit_requires_unchanged_inputs(tmp_path):
    from audit_playback_words import save_prefix, saved_prefix

    out = tmp_path / "first.json"
    contract = dict(catalog="c", model="m", code="original")
    cases = [dict(id="a", waveform_sha256="hash"), dict(id="b", waveform_sha256="next")]
    rows = [dict(id="a", input_sha256="hash")]
    assert saved_prefix(out, contract, cases) == []
    save_prefix(out, contract, rows)
    assert saved_prefix(out, contract, cases) == rows
    with pytest.raises(ValueError, match="changed"):
        saved_prefix(out, dict(contract, model="other"), cases)
    with pytest.raises(ValueError, match="changed"):
        saved_prefix(out, contract, cases[::-1])
    with pytest.raises(ValueError, match="changed"):
        saved_prefix(out, contract, [])


def test_paired_voice_targets_require_observed_pitch_and_clear_lexical_content():
    p = dict(id="b", plain="a", family="f", following=1)
    w = dict(
        index=1,
        word="hello",
        voice=dict(median_f0_hz=200, hnr_median_db=15),
        alignment=dict(ctc=dict(start_s=0.1, end_s=0.35), whisper=[0.05, 0.30]),
        excluded=[],
    )
    v = dict(w, voice=dict(median_f0_hz=100, hnr_median_db=20))
    rows = pack.contrasts([p], {"a": [v], "b": [w]})
    assert rows[0]["paired_weight"] == 1
    assert rows[0]["pitch_delta_st"] == 12
    assert rows[0]["hnr_delta_db"] == -5
    assert rows[0]["relative_word"] == 0
    assert rows[0]["word_duration_delta_ms"] == {"ctc": 0, "whisper": 0}
    for missing in (dict(w, voice=None), dict(w, excluded=["transcript"])):
        assert not pack.contrasts([p], {"a": [v], "b": [missing]})[0]["paired_weight"]
    with pytest.raises(ValueError, match="pairing"):
        pack.contrasts([p], {"a": [v], "b": [dict(w, word="hi")]})


def test_missing_training_classes_in_short_pause_fail_before_weighting():
    with pytest.raises(ValueError, match="Missing return"):
        detector.record({}, np.zeros(1600), 1000, 1300, True)


def test_peak_coverage_separates_late_peaks_early_peaks_and_missed_sites():
    from audit_pause_peak_coverage import account

    ref = dict(target=np.ones(8, dtype=bool), sites=np.repeat(np.arange(4), 2))
    rows = account(
        ref,
        np.array([-40.0, -30.0, -30.0, -40.0, -30.0, -30.0, -40.0, -30.0]),
        [0, 3, 4],
    )
    assert [r["relation"] for r in rows] == [
        "after",
        "before",
        "covered",
        "missed_site",
    ]
    assert rows[0]["selected_power_fraction"] == pytest.approx(1 / 11)
    assert rows[1]["peak_minus_last_selected_ms"] == -20
    assert rows[2]["selected_power_fraction"] == 0.5
    assert rows[3]["selected_power_fraction"] == 0


def test_mismatched_archive_rejected_before_training(tmp_path):
    path = tmp_path / "archive"
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="Changed expression"):
        detector.supplement(dict(archive=path, sha256="wrong"), [], True)


def test_rolling_ctc_input_uses_past_audio_and_pads_only_on_the_left():
    from laughter_word_evidence import CONTEXT, trailing_windows

    x = np.arange(12000, dtype=float) + 1
    ticks = np.array([320, 11000])
    trailing = trailing_windows(x, ticks)
    assert trailing.shape == (2, CONTEXT)
    np.testing.assert_array_equal(trailing[0, -320:], x[:320])
    assert not trailing[0, :-320].any()
    np.testing.assert_array_equal(trailing[1], x[11000 - CONTEXT : 11000])
    x[11000:] = -1
    np.testing.assert_array_equal(trailing_windows(x, ticks), trailing)


def test_decoded_event_features_are_prefix_invariant():
    from fit_pause_peak_detector import emitted_features

    signal = np.random.default_rng(12).normal(size=10 * 480)
    full = emitted_features(signal, 10)
    np.testing.assert_array_equal(emitted_features(signal[: 6 * 480], 6), full[:6])


def test_event_proposal_must_fit_inside_one_original_take():
    from label_eleven_audio_events import label_intervals

    tags = [
        dict(type="audio_event", text="[laughs]", start=0.2, end=0.3),
        dict(type="audio_event", text="[sighs]", start=0.9, end=1.2),
        dict(type="spacing", text=" ", start=0.6, end=0.7),
    ]
    spans = [dict(id="a", start=0, end=24000), dict(id="b", start=54000, end=78000)]
    labels, boundary = label_intervals(tags, spans)
    assert len(labels["a"]) == 1
    assert labels["a"][0]["start_sample"] == 4800
    assert labels["b"] == []
    assert boundary == tags[1:2]
    take = dict(
        id="a",
        sha256="pin",
        samples=24000,
        words=[dict(index=0, word="well", alignment=dict(start_s=0.15, end_s=0.25))],
    )
    assert pack.event_evidence(take, dict(proposals=labels["a"]))["events"][0][
        "overlapping_supported_words"
    ] == [dict(index=0, word="well", samples=1200)]


def test_icsi_comment_scopes_do_not_give_ambiguous_comments_word_labels():
    from prepare_icsi_laughed_speech import comment_scope

    assert comment_scope("while laughing", 5) is None
    assert comment_scope("last two words spoken while slightly laughing", 5) == [3, 4]
    assert comment_scope("last word while laughing", 5) == [4]
    assert comment_scope("last five words while laughing", 2) is None
    assert comment_scope("all while laughing", 3) == [0, 1, 2]


def test_prefix_score_keeps_whole_line_edits_separate():
    from score_laughter_prefix import score

    take = dict(
        id="one",
        case="line",
        arm="prefix-first",
        sha256="pin",
        reference="We made it today.",
        word_index=2,
        samples=24000,
        samples_before_later_text=12000,
        trace={"first_pcm": 0.24},
    )
    result = score(
        take,
        dict(hash="pin", decoded="WE MADE IT"),
        dict(input_sha256="pin", transcript="We made it today."),
    )
    assert result["prefix_exact"] == {"ctc": True, "whisper": True}
    assert result["edits"] == {"ctc": 1, "whisper": 0}
    assert result["samples_before_suffix"] == 12000
    with pytest.raises(ValueError, match="capture identity"):
        score(
            take,
            dict(hash="wrong", decoded="WE MADE IT"),
            dict(input_sha256="pin", transcript="We made it today."),
        )
