import sys
from pathlib import Path
from random import Random
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))

from capture_e2_packet_origins import packet_spans, trim_history
from e2_projection import ProjectionCorrection
from fit_e2_native_waveform_projection import (
    first_word_context, onset_error, optimizer_epoch, prepare_onset_guard, word_error, word_intervals,
)
from fit_e2_packet_projection import fold_regression
from fit_word_laugh_spectrum import HOP
from native_hift_replay import DecodeWindow
from native_hift_source import excitation_terms, protected_pitch_error, protected_pitch_weights
from native_phone_supervision import retention_kl, word_phone_mask
from replay_e2_packet_projection import install_projection


def test_first_word_context_uses_ctc_boundary_when_whisper_includes_the_cue():
    anchor = {"ctc": {"start_s": 1.16, "end_s": 1.26}, "whisper": (0., 1.28)}
    assert first_word_context({0: anchor}, 48000, .16, .06) == (24000, 31680)
    assert first_word_context({1: anchor}, 48000, .16, .06) is None
    assert first_word_context({0: anchor}, 28800, .16, .06) == (24000, 28800)


def test_staggered_e2_packets_cover_the_exact_same_absolute_frames():
    regular = list(packet_spans(45, 0))
    shifted = list(packet_spans(45, 8))
    assert regular == [(0, 16), (16, 32), (32, 45)]
    assert shifted == [(0, 8), (8, 24), (24, 40), (40, 45)]
    for packets in (regular, shifted):
        assert [index for start, stop in packets for index in range(start, stop)] == list(range(45))


def test_trimmed_e2_history_preserves_absolute_feature_and_key_alignment():
    class States(list):
        pass

    def portion(start, stop):
        position = torch.arange(start, stop)
        states = States([position.reshape(1, 1, -1)])
        states.kv = [position.reshape(1, 1, 1, -1, 1)]
        return states, position.reshape(1, 1, -1)

    stream = SimpleNamespace(chunks=[portion(0, 8), *(portion(i, i + 16) for i in range(8, 200, 16)), portion(200, 204)])
    trim_history(SimpleNamespace(SL=States), stream)
    actual = torch.cat([features[0, 0] for _, features in stream.chunks])
    keys = torch.cat([states.kv[0][0, 0, 0, :, 0] for states, _ in stream.chunks])
    assert torch.equal(actual, torch.arange(12, 204))
    assert torch.equal(keys, actual)


def test_projection_regression_folds_to_the_original_layer_and_preserves_other_bands():
    torch.manual_seed(5)
    features = torch.randn(64, 5) * 2 + 4
    correct_weight = torch.randn(2, 5) * .1
    correct_bias = torch.tensor([.3, -.2])
    target = features @ correct_weight.T + correct_bias
    weight, bias = fold_regression(features, target, torch.linspace(.3, 1., len(features)), 1e-8)
    torch.testing.assert_close(weight, correct_weight)
    torch.testing.assert_close(bias, correct_bias)

    projection = torch.nn.Linear(5, 4)
    with torch.no_grad():
        original = projection(features)
        a, b = projection.weight.clone(), projection.bias.clone()
        delta = {"weight_delta": weight, "bias_delta": bias}
        install_projection(projection, a, b, delta, .5)
        result = projection(features)
        torch.testing.assert_close(result[:, :2], original[:, :2] + .5 * target)
        assert torch.equal(result[:, 2:], original[:, 2:])
        install_projection(projection, a, b, delta, 0.)
        assert torch.equal(projection(features), original)


def test_trainable_projection_folds_without_an_inference_layer():
    torch.manual_seed(14)
    baseline = torch.nn.Linear(5, 4)
    folded = torch.nn.Linear(5, 4)
    folded.load_state_dict(baseline.state_dict())
    delta = {"weight_delta": torch.randn(2, 5) * .1, "bias_delta": torch.tensor([.1, .2])}
    x = torch.randn(4, 5)
    training = ProjectionCorrection(baseline, delta, .5)
    with torch.no_grad():
        install_projection(folded, folded.weight.clone(), folded.bias.clone(), delta, .5)
    torch.testing.assert_close(training(x), folded(x))
    training(x).sum().backward()
    assert baseline.weight.grad is None
    assert baseline.bias.grad is None
    assert training.weight_delta.grad.isfinite().all()
    assert training.bias_delta.grad.isfinite().all()


def test_whole_word_guard_keeps_the_most_affected_word_from_being_averaged_away():
    span = {"ctc": {"start_s": .1, "end_s": .24}, "whisper": [.09, .27]}
    assert word_intervals({0: span}, 8000, .04) == [(1200, 7440)]
    stock = torch.ones(40)
    changed = stock.clone()
    changed[10:15] -= .2
    changed[22:25] -= .6
    intervals = torch.tensor([[10, 15], [22, 25], [30, 35]])
    assert abs(float(word_error(changed, stock, intervals, 1)) - .6) < 1e-4
    assert abs(float(word_error(changed, stock, intervals, 2)) - .4) < 1e-4


def test_onset_guard_tracks_a_delayed_start_without_requiring_carrier_phase():
    stock = torch.zeros(12000)
    carrier = torch.sin(torch.arange(1800) * (2 * torch.pi * 950 / 24000)) * .12
    stock[2400:4200] = carrier
    anchors = {0: {"ctc": {"start_s": .100, "end_s": .175}, "whisper": [.105, .180]}}
    guard = prepare_onset_guard(stock, anchors)
    assert onset_error(-stock, guard).item() == 0
    late = torch.zeros_like(stock)
    late[2880:4680] = carrier
    late.requires_grad_()
    loss = onset_error(late, guard)
    assert loss.item() > .1
    loss.backward()
    assert late.grad.isfinite().all() and late.grad.abs().sum() > 0
    assert prepare_onset_guard(stock, {}) is None


def test_source_guard_uses_protected_pcm_positions_after_skipping_overlap():
    original = torch.ones(2, 1, 3 * HOP)
    window = DecodeWindow(1, 4, original, False, ((0, 0, HOP), (1, HOP, 2 * HOP)))
    protected = torch.zeros(4 * HOP, dtype=torch.bool)
    protected[HOP + 10:HOP + 25] = True
    protected[3 * HOP + 10:3 * HOP + 35] = True
    assert all(error == 0 for error, _ in excitation_terms(window, original, protected))

    estimate = (-original).requires_grad_()
    terms = excitation_terms(window, estimate, protected)
    loss = sum(error for error, _ in terms) / sum(energy for _, energy in terms)
    torch.testing.assert_close(loss, torch.tensor(4.))
    loss.backward()
    expected = torch.zeros_like(estimate, dtype=torch.bool)
    expected[0, :, 10:25] = True
    expected[1, :, 2 * HOP + 10:2 * HOP + 35] = True
    assert estimate.grad.isfinite().all()
    assert torch.equal(estimate.grad != 0, expected)


def test_pitch_guard_respects_emitted_frame_fractions_and_unvoiced_threshold():
    window = DecodeWindow(1, 4, torch.empty(1, 1, 3 * HOP), False, ((0, HOP // 2, 2 * HOP),))
    protected = torch.ones(4 * HOP, dtype=torch.bool)
    weights = protected_pitch_weights(window, protected)
    torch.testing.assert_close(weights, torch.tensor([[HOP / 2, HOP, HOP / 2]]))

    original = torch.tensor([[100., 4., 2.]])
    assert protected_pitch_error(original, original, weights, 10.).item() == 0.
    estimate = torch.tensor([[105., 13., 8.]], requires_grad=True)
    error = protected_pitch_error(estimate, original, weights, 10.) / weights.sum()
    error.backward()
    torch.testing.assert_close(error, torch.tensor(.215))
    torch.testing.assert_close(estimate.grad, torch.tensor([[.05, .06, 0.]]))


def test_phone_guard_preserves_posteriors_only_on_independent_word_frames():
    mask = word_phone_mask(4, torch.tensor([[300, 780], [1259, 1260]]), 320, 400)
    assert torch.equal(mask, torch.tensor([False, True, True, False]))
    stock = torch.tensor([[4., 0., -1.], [-1., 4., 0.], [4., -1., 0.], [1., 0., 0.]])
    target = stock[mask].log_softmax(dim=-1)
    torch.testing.assert_close(retention_kl(target, target), torch.tensor(0.))
    altered = stock.flip(-1).requires_grad_()
    loss = retention_kl(altered[mask].log_softmax(dim=-1), target)
    loss.backward()
    assert float(loss.detach()) > 0
    assert altered.grad.isfinite().all()
    assert torch.equal(altered.grad.abs().sum(dim=-1) > 0, mask)


def test_edge_projection_applies_only_at_the_trailing_frames_of_full_packets():
    projection = torch.nn.Linear(5, 4)
    delta = {"weight_delta": torch.zeros(2, 5), "bias_delta": torch.zeros(2)}
    delta.update(edge_weight_delta=torch.zeros(2, 5), edge_bias_delta=torch.ones(2))
    correction = ProjectionCorrection(projection, delta, .5, edge_frames=4)
    batch = torch.randn(3, 16, 5)
    changed = correction(batch) - projection(batch)
    assert torch.equal(changed[:, :12], torch.zeros_like(changed[:, :12]))
    assert torch.equal(changed[..., 2:], torch.zeros_like(changed[..., 2:]))
    torch.testing.assert_close(changed[:, -1, :2], torch.full((3, 2), .5))
    assert (torch.diff(changed[:, -4:, :2], dim=1) > 0).all()
    short = batch[:, :-1]
    assert torch.equal(correction(short), projection(short))
    correction(batch).sum().backward()
    assert correction.edge_weight_delta.grad is not None
    assert projection.weight.grad is None


def test_optimizer_epoch_includes_every_take_from_uneven_cue_groups():
    examples = {"inhale": ["a", "b"], "laugh": ["c"], "preserve": ["d", "e", "f", "g"]}
    actual = optimizer_epoch(examples, Random(10))
    assert actual == optimizer_epoch(examples, Random(10))
    assert sorted(actual) == list("abcdefg")
    assert actual[0] in examples["inhale"] and actual[1] == "c" and actual[2] in examples["preserve"]
