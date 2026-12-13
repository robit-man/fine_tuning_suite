from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))
import fit_talker_code_targets as targets
from fit_contextual_stock_clock import mapped_focus_codes
from fit_shared_talker import focused_conditioning_loss
from native_phone_loss import PhoneReadout, emission_slots, phonetic_loss, read_phone_targets
from replay_contextual_word_conditioning import WordConditioningReplay, interior_word_codes, window_focus


def test_first_word_weights_resolve_a_conflicting_shared_logit(monkeypatch):
    def paired_logits(_adapter, frames, _count):
        logit = frames[0, 0]
        return torch.stack((logit, -logit)).expand(2, -1), None, None

    monkeypatch.setattr(targets, "emit", paired_logits)
    origin = torch.zeros(1, 1)
    scale = torch.ones_like(origin)
    reference = torch.tensor([0, 1])
    uniform = targets.fit(None, origin, scale, reference, None, 4, .05, 0.)
    weighted = targets.fit(None, origin, scale, reference, None, 4, .05, 0.,
                           code_weights=torch.tensor([4., 1.]))

    assert torch.equal(uniform, origin)
    assert weighted[0, 0] > 0
    with pytest.raises(ValueError, match="finite positive"):
        targets.fit(None, origin, scale, reference, None, 4, .05, 0., code_weights=torch.tensor([1., 0.]))


def test_word_local_fit_preserves_every_other_frame(monkeypatch):
    def logits_by_frame(_adapter, frames, _count):
        level = frames[:, 0]
        return torch.stack((level, -level), dim=1), None, None

    monkeypatch.setattr(targets, "emit", logits_by_frame)
    origin = torch.zeros(3, 1)
    warm_start = torch.full_like(origin, 0.3)
    scale = torch.ones_like(origin)
    labels = torch.zeros(3, dtype=torch.long)
    focus = torch.tensor([False, True, False])

    fitted = targets.fit(None, origin, scale, labels, None, 4, .05, 0.,
                         initial=warm_start, frame_mask=focus)

    assert torch.equal(fitted[~focus], origin[~focus])
    assert fitted[focus].item() > warm_start[focus].item()
    with pytest.raises(ValueError, match="Boolean mask"):
        targets.fit(None, origin, scale, labels, None, 4, .05, 0., frame_mask=torch.zeros_like(focus))


def test_word_clock_maps_across_the_native_dropped_slot():
    frames = torch.zeros(7, 2)
    stock = torch.arange(27)
    human = torch.tensor([31, 32])

    codes, focus, edit = mapped_focus_codes(
        frames, {"stock_focus_codes": [23, 24, 25, 26], "human_focus_codes": [0, 1]}, human, stock,
    )

    assert torch.equal(codes[~focus], stock[~focus])
    assert codes[focus].tolist() == [31, 31, 32, 32]
    assert edit.nonzero().flatten().tolist() == [5, 6]


def test_protected_codes_win_when_target_and_neighbor_conflict(monkeypatch):
    def coupled_logits(_adapter, frames, _count):
        value = frames[0, 0]
        return torch.stack((value, -value)).expand(2, -1), None, frames.expand(4, 1)

    monkeypatch.setattr(targets, "emit", coupled_logits)
    anchor = torch.tensor([[0.05]])
    labels = torch.tensor([1, 0])
    weights = torch.tensor([4., 1.])
    residual = anchor.expand(4, 1)

    unconstrained = targets.fit(None, anchor, torch.ones_like(anchor), labels, None, 4, .05, 0.,
                                code_weights=weights)
    preserved = targets.fit(None, anchor, torch.ones_like(anchor), labels, residual, 4, .05, .15,
                            code_weights=weights, protected_codes=torch.tensor([False, True]))

    assert unconstrained.item() < 0
    assert preserved.item() >= 0


def test_word_conditioning_excludes_native_dropped_slot_across_overlapping_windows():
    focus = torch.tensor([24, 25, 27, 28])
    full = window_focus(focus, 0, 8)

    assert full.nonzero().flatten().tolist() == [24, 26, 28, 29]
    assert torch.equal(window_focus(focus, 5, 8), full[20:])


def test_word_edges_have_no_candidate_code_replacements():
    positions = list(range(23, 31))

    assert interior_word_codes(positions, 0) == positions
    assert interior_word_codes(positions, 2) == [25, 26, 27, 28]
    with pytest.raises(ValueError, match="no editable interior"):
        interior_word_codes(positions, 4)


@pytest.mark.parametrize("supplied", [None, [1, 0]])
def test_training_capture_keeps_original_code_order_and_conditioning(supplied):
    trace = object.__new__(WordConditioningReplay)
    trace.pending, trace.mode, trace.windows = None, None, []
    trace.adapter = SimpleNamespace(emb=lambda codes: codes[..., None].expand(-1, -1, 80), pla=lambda values: values)
    focus = torch.tensor([24, 25])
    plan = (0, 7, 0, 7)
    detail = torch.full((1, 56, 80), .25)
    stock = detail.transpose(1, 2).contiguous()
    stock_logits = torch.zeros((1, 2, 28))
    stock_logits[:, 0] = 1
    trace.begin("stock", focus, collect=True)
    trace.capture(None, None, (stock_logits, stock, detail))
    trace.condition(stock, plan)
    baseline = trace.finish()

    fitted = stock + 1
    provided = torch.tensor(supplied) if supplied is not None else None
    trace.begin("word-codes", focus, collect=True, code_values=provided)
    trace.capture(None, None, (stock_logits.flip(1), fitted, detail))
    trace.condition(fitted, plan)
    target = trace.finish()

    assert baseline["speech_token"].count_nonzero() == 0
    assert target["speech_token"].shape == (1, 27)
    assert target["speech_token"][0].nonzero().flatten().tolist() == ([24] if supplied is not None else focus.tolist())
    expected = .25 + target["speech_token"].repeat_interleave(2, dim=1).expand(80, -1)
    assert torch.equal(target["mel_conditioning"], expected)


def test_consensus_phone_clock_selects_only_target_vowel_slots():
    from register_contextual_phone_replay import code_slots, intersect, transfer

    native = intersect([(0.08, .20), (.12, .19)])
    human = intersect([(.20, .32), (.23, .30)])
    slots = code_slots(native, 12)
    allowed = code_slots(human, 12)
    assert slots == [3, 4]
    assert allowed == [6]
    assert [transfer(slot, native, human, allowed) for slot in slots] == [6, 6]
    assert intersect([(.08, .20), (.21, .30)]) is None


def test_supported_readings_register_positive_targets_only_when_enabled():
    from register_contextual_phone_replay import CLOCKS, plan_row

    hypotheses = {label: {"phones": ["R", vowel], "phone_frames": [(0, 0), (2, 2)]}
                  for label, vowel in (("target", "IY"), ("other", "IH"))}
    observation = {"case": "recording", "focus": "read", "role": "noun", "audio_sha256": "original-pcm",
                   "consensus": "target", "clocks": {clock: {"hypotheses": hypotheses, "interval_s": [0., .12]}
                                                        for clock in CLOCKS}}
    human = {**observation, "case": "human"}
    clip = {"dictionary_candidates_by_primary_position": [[["R", "IY1"]], [["R", "IH1"]]]}
    capture = {"replay_samples": 3840}
    codec = {"feature_sha256": "codec-hash", "feature_file": "codes", "common_word_codes": [0, 1, 2], "codes": 4}
    lattice = {"rate": 1000, "stride": 20, "field": 1}
    clocks = {"stock": lattice, "human": lattice}

    original = plan_row(observation, human, clip, capture, codec, clocks)
    assert original["status"] == "original_already_supported"
    assert original["edits"] == []

    preserved = plan_row(observation, human, clip, capture, codec, clocks, preserve_supported=True)
    assert preserved["status"] == "preservation_registered"
    target, = preserved["edits"]
    assert target["stock_phone"] == target["human_phone"] == "IY1"
    assert target["alternative_phone"] == "IH1"
    assert target["native_codes"] == [0, 1, 2]


def test_auxiliary_phone_loss_uses_the_retained_code_phase_and_selected_frame():
    frames = torch.tensor([[3., 4.]] * 7, requires_grad=True)
    slots = emission_slots(len(frames), 27, frames.device)
    target = read_phone_targets({"positions": torch.tensor([25]), "probabilities": torch.tensor([[0., 1.]]),
                                 "weights": torch.tensor([.5])}, len(slots))
    readout = PhoneReadout({"pca_mean": torch.zeros(6), "pca_axes": torch.eye(6), "feature_center": torch.zeros(6),
                            "feature_scale": torch.ones(6), "weight": torch.tensor([[1., 0., 0., 0., 1., 0.], [0.] * 6]),
                            "bias": torch.zeros(2), "temperature": torch.tensor([.5])})
    assert slots[25].item() == 26
    loss = readout(frames, target, slots)
    assert loss.item() == pytest.approx(torch.logaddexp(torch.tensor(0.), torch.tensor(3.2)).item())
    loss.backward()
    assert frames.grad.abs().sum(dim=1).nonzero().flatten().tolist() == [6]


def test_phonetic_contrast_prefers_human_phones_only_at_supported_slots():
    phones = {"positions": torch.tensor([2, 4]), "probabilities": torch.tensor([[1., 0.], [1., 0.]]),
              "weights": torch.tensor([.5, .5])}
    positive = read_phone_targets(phones, code_count=7)
    paired = read_phone_targets({**phones, "opposite_probabilities": torch.tensor([[0., 1.], [0., 1.]]),
                                 "contrast_weights": torch.tensor([.5, 0.])}, code_count=7)
    score = torch.zeros((2, 2), requires_grad=True)
    log_probs = score.log_softmax(dim=-1)
    positive_gradient, = torch.autograd.grad(phonetic_loss(log_probs, positive), score, retain_graph=True)
    paired_gradient, = torch.autograd.grad(phonetic_loss(log_probs, paired), score)

    assert paired_gradient[0, 0] < positive_gradient[0, 0] < 0.
    assert paired_gradient[0, 1] > positive_gradient[0, 1] > 0.
    torch.testing.assert_close(paired_gradient[1], positive_gradient[1], rtol=0, atol=0)


def test_native_conditioning_penalizes_changes_both_inside_and_outside_the_word():
    focus = torch.tensor([False, True, False])
    desired = torch.ones(80, 6)
    actual = desired.clone()
    assert focused_conditioning_loss(actual, desired, focus) == 0
    actual[:, 2] = 2
    changed_word = focused_conditioning_loss(actual, desired, focus)
    actual[:, 5] = 2
    assert 0 < changed_word < focused_conditioning_loss(actual, desired, focus)


def test_word_conditioning_restores_stock_rows_outside_the_word():
    trace = object.__new__(WordConditioningReplay)
    trace.pending, trace.mode, trace.windows = None, None, []
    plan = (0, 2, 0, 2)
    focus = torch.tensor([1, 3])
    logits = torch.zeros(1, 3, 8)
    stock, fitted = torch.ones(1, 80, 16), torch.full((1, 80, 16), 2.)
    detail = torch.zeros(1, 16, 80)

    trace.begin("stock", focus)
    trace.capture(None, None, (logits, stock, detail))
    assert trace.condition(stock, plan) is stock
    trace.finish()

    trace.begin("word-conditioning", focus)
    trace.capture(None, None, (logits, fitted, detail))
    output = trace.condition(fitted, plan)
    trace.finish()

    mask = window_focus(focus, 0, 2).repeat_interleave(2)
    assert torch.equal(output[..., mask], fitted[..., mask])
    assert torch.equal(output[..., ~mask], stock[..., ~mask])
