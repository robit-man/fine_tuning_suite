import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments/sophon-voice"))

from render_e2_packet_lookahead import lookahead_mel, low_band_residual
from fit_e2_packet_residual import apply_residual, protecting_frames
from fit_e2_cue_waveform_preservation import word_transient_guard
from fit_original_source_e2_residual import with_original_excitation
from fit_original_source_e2_waveform import onset_cost, phone_guard, prepare_onsets, prepare_phones
from fit_causal_subband import (
    BAND as SUBBAND, LAGS as SUBBAND_LAGS, SubbandCorrection, join_gram, join_metrics, low_levels, onset_gram,
    spectral_gram,
)
from audit_chunk_seams import envelope
from native_phone_supervision import confident_phone_cost
from native_e2_packet_envelope import signed_envelope_cost, signed_target
from fit_e2_packet_waveform import band_levels, band_response, packet_projector, protected_error
import fit_e2_phase_phone_preservation as phase_phone
from audit_e2_voiced_laugh_targets import word_interior_frames
from audit_e2_native_cue_state import mel_state
from audit_opening_breath import digest
from fit_e2_phase_phone_preservation import PhaseTargets, phase_retention_cost, phone_cost, training_gains
from fit_e2_phase_support_readout import causal_windows
from native_e2_localization import LocalizedResidual, SupportReadout, support_feature_count
from native_emitted_join_loss import emitted_join_cost, emitted_joins, prepare_join_guard
from native_phone_supervision import (
    cue_blank_mask, extra_phone_cost, phone_timing_cost, phone_timing_targets, word_phone_mask,
)
from fit_paired_whisper_mel import MelResidual
from replay_e2_packet_edges import blend_packet_edges
from replay_e2_packet_residual import replay_packetwise
from replay_e2_native_cue_readouts import cue_mix
from replay_e2_hift_phase import defer_hift
from replay_original_source_e2_residual import held_inputs
from score_e2_hift_phase import phase_shift, tone
import score_e2_packet_lookahead as score_lookahead
from score_e2_packet_lookahead import packet_modulation
from training_suite.training.sophon_voice.data import transcript_digest


def test_causal_correction_preserves_original_keyword_vocoder_source():
    class HiFT:
        def decode(self, *, x, s, finalize):
            return x, s, finalize

    model = SimpleNamespace(residual=lambda features: torch.ones_like(features))
    hift = HiFT()
    stock = torch.arange(80 * 12).reshape(1, 80, 12).float()
    excitation = torch.arange(24)
    window = (SimpleNamespace(mel_cum=stock), 4, False)

    def native_batch(vocoder, windows):
        reference, start, final = windows[0]
        torch.testing.assert_close(reference.mel_cum, stock)
        return vocoder.decode(x=reference.mel_cum[..., start:-2], s=excitation, finalize=final)

    decoded, source, final = with_original_excitation(native_batch, model, 0.5)(hift, [window])
    torch.testing.assert_close(decoded, stock[..., 4:-2] + 0.5)
    assert source is excitation
    assert final is False
    assert "decode" not in vars(hift)


def test_cue_refinement_fades_on_the_causal_clock():
    cue = torch.zeros(40, 1)
    cue[10:25] = 1.
    mixed = cue_mix(cue)
    assert torch.count_nonzero(mixed[:10]) == 0
    torch.testing.assert_close(mixed[10:18], torch.arange(1, 9) / 8)
    assert mixed[24] == 1.
    torch.testing.assert_close(mixed[25:33], torch.arange(7, -1, -1) / 8)
    assert torch.count_nonzero(mixed[33:]) == 0


def test_broadband_word_guard_uses_the_active_cue_clock():
    audio = torch.zeros(24000)
    anchors = {
        0: {"ctc": {"start_s": .20, "end_s": .40}, "whisper": (.21, .41), "start_s": .21, "end_s": .40},
        1: {"ctc": {"start_s": .70, "end_s": .80}, "whisper": (.71, .81), "start_s": .71, "end_s": .80},
    }
    cue = torch.zeros(50, 1)
    assert word_transient_guard(audio, anchors, cue) is None
    cue[11:20] = 1.
    guard = word_transient_guard(audio, anchors, cue)
    assert guard.frames[60]
    assert not guard.frames[40]  # This frame predates the cue.
    assert not guard.frames[150]  # The later word stays outside the cue correction.


def test_rehearsal_phone_loss_uses_confident_timed_nonblank_emissions():
    stock = torch.tensor([[.15, .8, .05], [.8, .1, .1], [.15, .05, .8], [.3, .4, .3]]).log()
    predicted = torch.tensor([[.7, .25, .05], [.1, .8, .1], [.8, .1, .1], [.7, .2, .1]]).log().requires_grad_()
    timed = torch.tensor([True, True, False, True])
    loss = confident_phone_cost(predicted, stock, timed, blank=0)
    torch.testing.assert_close(loss, stock[0, 1] - predicted[0, 1])
    loss.backward()
    assert torch.count_nonzero(predicted.grad) == 1
    assert predicted.grad[0, 1] < 0


def test_original_source_phone_guard_reaches_pcm_through_checkpoint():
    class PhoneEncoder(torch.nn.Module):
        config = SimpleNamespace(pad_token_id=0)

        def forward(self, samples):
            energy = samples.unfold(-1, 320, 320).mean(dim=-1)
            logits = torch.stack((torch.zeros_like(energy), 4. * energy, -4. * energy), dim=-1)
            return SimpleNamespace(logits=logits)

    model = PhoneEncoder().eval()
    samples = torch.arange(24000) / 24000.
    stock = torch.sin(2. * torch.pi * 5. * samples)
    anchors = {0: {"ctc": {"start_s": .2, "end_s": .6}, "whisper": (.19, .61),
                   "start_s": .2, "end_s": .6}}
    target = prepare_phones(model, stock, anchors, .0, 320, 320)
    assert target.timing is not None and target.timing.words == 1
    torch.testing.assert_close(phone_guard(stock, target, model, recompute=False), torch.zeros(()))
    shifted = stock.roll(640).requires_grad_()
    direct = phone_guard(shifted, target, model, recompute=False)
    recomputed = phone_guard(shifted, target, model, recompute=True)
    torch.testing.assert_close(direct, recomputed)
    gradient, = torch.autograd.grad(recomputed, shifted)
    assert torch.isfinite(gradient).all() and gradient.norm() > 0.

    second_origin = prepare_phones(model, stock, anchors, .0, 320, 320, prefix_samples=240)
    assert second_origin.timing.words == 1
    zero = phone_guard(stock, second_origin, model, recompute=False, local_words=True)
    torch.testing.assert_close(zero, torch.zeros(()))
    altered = phone_guard(shifted, second_origin, model, recompute=True, local_words=True)
    assert altered > zero
    gradient, = torch.autograd.grad(altered, shifted)
    assert torch.isfinite(gradient).all() and gradient.norm() > 0.


def test_prefixed_phone_clock_still_uses_original_pcm_word_spans():
    # The first phone-frame center is at 9.97 ms before adding any PCM prefix.
    word = torch.tensor([[235, 245]])
    torch.testing.assert_close(word_phone_mask(2, word, 320, 320), torch.tensor([True, False]))
    torch.testing.assert_close(word_phone_mask(2, word, 320, 320, prefix_samples=240), torch.tensor([False, False]))
    word = torch.tensor([[475, 485]])
    torch.testing.assert_close(word_phone_mask(2, word, 320, 320, prefix_samples=240), torch.tensor([False, True]))


def test_causal_subband_preserves_pcm_clock_and_arbitrary_chunk_splits():
    t = np.arange(4800) / 24000.
    pcm = .05 * np.sin(2. * np.pi * 63 * t) + .02 * np.sin(2. * np.pi * 900 * t)
    weights = np.linspace(-.03, .04, 4 * len(SUBBAND_LAGS))
    streamed = SubbandCorrection(weights)
    parts = np.split(pcm, [1, 17, 40, 58, 111, 959, 2031])
    complete = SubbandCorrection(weights).push(pcm)
    np.testing.assert_allclose(np.concatenate([streamed.push(part) for part in parts]), complete, rtol=0., atol=1e-10)
    np.testing.assert_array_equal(SubbandCorrection(np.zeros_like(weights)).push(pcm), pcm)

    basis = SubbandCorrection().basis(pcm)
    measured = low_levels(spectral_gram(pcm, basis), torch.from_numpy(np.r_[1., weights])).numpy()
    np.testing.assert_allclose(measured, envelope(complete, SUBBAND)[240::480], rtol=0., atol=2e-6)


def test_causal_subband_join_loss_measures_each_emitted_boundary():
    t = np.arange(14400) / 24000.
    pcm = np.sin(2. * np.pi * 63 * t) * (.10 + .03 * np.cos(2. * np.pi * 3 * t))
    basis = SubbandCorrection().basis(pcm)
    observed = join_gram(pcm, basis, [3840, 7680, 11520])
    assert observed.shape[0] == 3
    zero = torch.from_numpy(np.r_[1., np.zeros(basis.shape[1])])
    stock = join_metrics(low_levels(observed, zero))
    torch.testing.assert_close(stock, join_metrics(10. * observed[..., 0, 0].clamp_min(1e-10).log10()))


def test_causal_subband_onset_loss_only_penalizes_edits_inside_word_windows():
    pcm = np.full(4800, .1)
    basis = np.zeros((len(pcm), 2))
    basis[2400:2600, 0] = .01
    basis[1200:1400, 1] = .01
    observed = onset_gram(pcm, basis, [(1100, 1500, 1.)])
    assert observed[0, 0] == 0.
    assert observed[1, 1] > 0.


def test_signed_packet_target_removes_only_the_origin_dependent_harmonic():
    time = (torch.arange(64) + .5) * .02
    pulse = (.5 * torch.cos(time * (2 * torch.pi / .32))).expand(8, -1)
    shared = (-3. + time * .2).expand_as(pulse)
    original, shifted = shared + pulse, shared - pulse
    target = signed_target(original, shifted, (0., 1.28), 3.)
    assert target is not None
    assert signed_target(original, original, (0., 1.28), 3.) is None
    torch.testing.assert_close(signed_envelope_cost(shared, original, target), torch.tensor(0.), atol=1e-10, rtol=0.)
    candidate = original.clone().requires_grad_()
    loss = signed_envelope_cost(candidate, original, target)
    loss.backward()
    assert torch.count_nonzero(candidate.grad[:4]) > 0
    assert torch.count_nonzero(candidate.grad[4:]) == 0


def test_native_cue_clock_respects_dropped_codes_and_the_recorded_pcm():
    captured = {"id": "cue-clock", "text_alignment": {"pre_step_cursors": [0] * 6 + [1]},
                "latent_shape": [7, 5120], "native_adapter_plans": [[0, 4, 0, 2], [0, 7, 2, 7]],
                "replay_samples": 54 * 480, "waveform_sha256": "wave"}
    row = {"frames": 54, "waveform_sha256": "wave"}
    events = torch.tensor([[0.], [1.]])
    assert mel_state(events, captured, row).flatten().tolist() == [0.] * 48 + [1.] * 6
    with pytest.raises(ValueError, match="E2 waveform disagree"):
        mel_state(events, captured, {**row, "frames": 56})
    with pytest.raises(ValueError, match="Incomplete native adapter clock"):
        mel_state(events, {**captured, "native_adapter_plans": [[0, 4, 0, 2], [0, 7, 3, 7]]}, row)


def test_extra_e2_context_does_not_commit_future_frames_or_keys():
    class States(list):
        pass

    class Estimator:
        def __init__(self):
            self.sizes = []
            self.committed = []

        def start(self, stream, mu):
            size = mu.shape[-1]
            self.sizes.append(size)
            states = States([torch.zeros_like(mu)])
            states.kv = []
            return {"states": states, "mu": mu, "L": size, "x": states[0]}

        def inputs(self, stream, current, step):
            return current["x"], current["mu"], None, None, None, current["L"]

        def est_new(self, est, signal, mu, cond, spk, time, size, history, frames):
            return mu, mu.reshape(1, 1, 1, size, 1)

        def comb(self, stream, velocity):
            return velocity

        def finish(self, stream, current):
            count = current["x"].shape[-1]
            self.committed.append(count)
            assert current["mu"].shape[-1] == count
            assert all(signal.shape[-1] == count for signal in current["states"])
            assert all(keys.shape[3] == count for keys in current["states"].kv)
            return current["x"]

    features = torch.arange(9, dtype=torch.float32).reshape(1, 1, 9)
    stream = SimpleNamespace(ch=4, P=1, noise=torch.zeros(1, 1, 64), nt=1, ts=torch.tensor([0., 1.]), est=None)
    estimator = Estimator()
    torch.testing.assert_close(lookahead_mel(estimator, stream, features, 2), features)
    assert estimator.sizes == [6, 5, 1]
    assert estimator.committed == [4, 4, 1]


def test_packet_modulation_detrends_levels_on_the_original_sample_clock():
    frames = np.arange(70)
    level_db = -40. + .2 * frames + 2.5 * np.cos((frames + .5) * (2 * np.pi / 16))
    assert packet_modulation(level_db, .18, 1.28) == pytest.approx(5.)
    assert packet_modulation(level_db, .18, .38) is None


def test_hift_delay_preserves_finalization_and_the_mel_clock():
    schedule = [[{"prefix_frames": 16, "start_frame": 0, "final": False}],
                [{"prefix_frames": 64, "start_frame": 8, "final": False}],
                [{"prefix_frames": 72, "start_frame": 16, "final": True}]]
    delayed = defer_hift(schedule, 72)
    assert delayed == [[{"prefix_frames": 20, "start_frame": 0, "final": False}],
                       [{"prefix_frames": 68, "start_frame": 12, "final": False}],
                       [{"prefix_frames": 72, "start_frame": 16, "final": True}]]
    assert schedule[0][0]["prefix_frames"] == 16


def test_phase_measurement_recovers_a_half_packet_shift():
    time = (np.arange(160) + .5) * .020
    old = -40. + np.cos(time * 2 * np.pi / .32)
    moved = -40. + np.cos((time - .16) * 2 * np.pi / .32)
    limits = (.24, 2.56)
    assert abs(phase_shift(tone(old, limits), tone(moved, limits))) == pytest.approx(160.)


def test_phone_preservation_reaches_frames_outside_timed_words():
    stock = torch.zeros(3, 2).log_softmax(dim=-1)
    logits = torch.tensor([[0., 0.], [0., 0.], [2., -1.]], requires_grad=True)
    timed = torch.tensor([True, True, False])
    full, tail, words = phone_cost(logits.log_softmax(dim=-1), stock, timed, .1)
    assert words.item() == pytest.approx(0.)
    assert tail > full > 0.
    (full + tail + words).backward()
    assert logits.grad[-1].abs().sum() > 0
    torch.testing.assert_close(logits.grad[:2], torch.zeros_like(logits.grad[:2]))


def test_phone_timing_penalizes_shifted_emissions_with_unchanged_mass():
    anchor = {0: {"ctc": {"start_s": .04, "end_s": .16}, "whisper": [.04, .15],
                  "start_s": .04, "end_s": .15}}
    logits = torch.tensor([[4., -4.]] * 10)
    logits[4] = torch.tensor([-4., 4.])
    teacher = logits.log_softmax(dim=-1)
    timing = phone_timing_targets(teacher, anchor, stride=320, receptive_field=400, blank=0)
    assert timing.words == 1
    assert phone_timing_cost(teacher, timing).item() == pytest.approx(0.)
    shifted = logits.roll(1, dims=0).requires_grad_()
    cost = phone_timing_cost(shifted.log_softmax(dim=-1), timing)
    assert cost.item() > .9
    cost.backward()
    assert shifted.grad.isfinite().all() and shifted.grad.abs().sum() > 0.


def test_nonverbal_phone_guard_penalizes_new_emissions_only_where_stock_was_blank():
    stock = torch.tensor([[.99, .01], [.70, .30], [.95, .05]]).log()
    guarded = torch.tensor([True, False, True])
    changed = torch.tensor([[.99, .01], [.30, .70], [.80, .20]]).log().requires_grad_()
    assert extra_phone_cost(stock, stock, guarded, blank=0, tail_fraction=.1).item() == pytest.approx(0.)
    loss = extra_phone_cost(changed, stock, guarded, blank=0, tail_fraction=.1)
    assert loss.item() == pytest.approx(.15)
    loss.backward()
    assert changed.grad[2, 0] < 0.
    assert changed.grad[:2].abs().sum() == 0.


def test_cue_blank_guard_keeps_phone_receptive_fields_out_of_protected_words():
    stock = torch.tensor([[.99, .01]] * 10)
    stock[7] = torch.tensor([.7, .3])
    words = torch.tensor([[1584, 2256]])
    mask = cue_blank_mask(stock.log(), (.035, .181), words, 320, 400, blank=0)
    assert torch.where(mask)[0].tolist() == [2, 5, 6]


def test_multigain_training_requires_complete_gain_cycles():
    policy = {"training_gains": [.5, .75, 1.], "wave_epochs": 3}
    assert training_gains(policy) == (.5, .75, 1.)
    with pytest.raises(ValueError, match="complete cycle"):
        training_gains({**policy, "wave_epochs": 2})


def test_phase_retention_preserves_the_signed_target_and_guards_other_frames():
    learn = torch.tensor([True, False, False])
    teacher = PhaseTargets(torch.tensor([[-.2, .7, .7]]), learn, ~learn, torch.tensor([0., 2., .45]))
    on_target = torch.tensor([[-.2, 0., 0.]])
    assert phase_retention_cost(on_target, teacher).item() == pytest.approx(0.)
    prediction = torch.tensor([[.2, .1, .1]], requires_grad=True)
    phase_retention_cost(prediction, teacher).backward()
    assert prediction.grad[0, 0] > 0.
    assert prediction.grad[0, 1] > prediction.grad[0, 2] > 0.


@pytest.mark.parametrize("frames", [5, 16])
def test_phase_support_features_do_not_read_future_mel_frames(frames):
    mel = torch.arange(240, dtype=torch.float32).reshape(8, 30)
    assert torch.equal(causal_windows(mel[:, :17], frames), causal_windows(mel, frames)[:17])


@pytest.mark.parametrize("supplemental_text,allowed", [("A new line.", True), ("HELD, LINE!", False)])
def test_expanded_fitting_rejects_reserved_text_from_any_source(tmp_path, monkeypatch, supplemental_text, allowed):
    identity = {"audit_sha256": "audit", "voice_sha256": "voice", "upstream_commit": "commit",
                "weight_storage": "storage"}
    sources, inventory, archives = [], [], {}
    for name, text in (("primary", "A fitting line."), ("supplement", supplemental_text)):
        root = tmp_path / name
        (root / "render").mkdir(parents=True)
        source, panel, clocks = (root / "render/source.json", root / "panel.json", root / "clock-evidence.sha256")
        source.write_text(json.dumps(identity))
        clips = [{"id": name, "text": text, "split": "fit", "partition": "optimize"}]
        if name == "primary":
            clips.append({"id": "held", "text": "Held line.", "split": "held", "partition": "held"})
        panel.write_text(json.dumps(clips))
        clocks.write_text(name)
        mel_row = {"id": name, "waveform_sha256": "pcm", "sha256": "mel"}
        archives[root] = ([(mel_row, clips[0], {})], {"source_sha256": digest(source), "panel_sha256": digest(panel)})
        sources.append({"root": str(root), "target_sha256": name, "panel_sha256": digest(panel),
                        "word_clocks_sha256": digest(clocks), "fit_rows": 1})
        inventory.append({"source": str(root), "id": name, "transcript_sha256": transcript_digest(text),
                          "waveform_sha256": "pcm", "mel_sha256": "mel", "timed_words": 0})
    path = tmp_path / "inventory.json"
    path.write_text(json.dumps({"identity": identity, "sources": sources, "rows": inventory}))
    monkeypatch.setattr(phase_phone, "records", lambda root, pin, roles: archives[root])
    args = SimpleNamespace(root=tmp_path / "primary", target_sha256="primary",
                           fitting_inventory=path, fitting_inventory_sha256=digest(path))
    if allowed:
        assert len(phase_phone.fitting_corpus(args, archives[args.root][0], identity)) == 2
    else:
        with pytest.raises(ValueError, match="distinct"):
            phase_phone.fitting_corpus(args, archives[args.root][0], identity)


@pytest.mark.parametrize("archive_id", ("line", "line-stock"))
def test_stock_clock_reuse_rejects_a_different_pcm_digest(monkeypatch, archive_id):
    stock = {"id": "line-stock", "text": "A line.", "waveform_sha256": "stock", "samples": 24000}
    candidate = {**stock, "id": "line-edited", "waveform_sha256": "edited"}
    archive = {**stock, "id": archive_id, "waveform_sha256": "different"}
    records = {row["id"]: row for row in (stock, candidate)}
    arms = {("line", "stock"): stock, ("line", "edited"): candidate}
    monkeypatch.setattr(score_lookahead, "catalog", lambda root, render: (records, arms))
    monkeypatch.setattr(score_lookahead, "word_catalog", lambda root: (
        {archive_id: archive} if root == "archived" else {"line-edited": candidate}
    ))
    monkeypatch.setattr(score_lookahead, "verified_word_clocks", lambda root, takes: {})
    with pytest.raises(ValueError, match="identical stock PCM"):
        score_lookahead.evaluate("new", {}, [], {}, "archived")


def test_stock_clock_reuse_accepts_archived_held_take_ids(monkeypatch):
    stock = {"id": "line-stock", "text": "A line.", "waveform_sha256": "stock", "samples": 24000}
    candidate = {**stock, "id": "line-edited", "waveform_sha256": "edited"}
    arms = {("line", "stock"): stock, ("line", "edited"): candidate}
    records = {take["id"]: take for take in (stock, candidate)}
    monkeypatch.setattr(score_lookahead, "catalog", lambda root, render: (records, arms))
    monkeypatch.setattr(score_lookahead, "word_catalog", lambda root: (
        {stock["id"]: stock} if root == "archived" else {candidate["id"]: candidate}
    ))
    monkeypatch.setattr(score_lookahead, "verified_word_clocks", lambda root, takes: {
        key: ((0, 0), {}, {}) for key in takes
    })
    monkeypatch.setattr(score_lookahead, "verify_clock_settings", lambda *args: None)
    monkeypatch.setattr(score_lookahead, "measures", lambda root, row, window: {
        "full_packet_db": 2., "cue_loudness_db": -20., "cue_packet_db": 4. if row is stock else 2.,
    })
    policy = {"min_rhythmic_cues": 1, "cue_improvement_db": 1., "full_regression_db": 3., "cue_loudness_change_db": 3.5}
    _, _, selected = score_lookahead.evaluate("held", {"residual_arms": [{"id": "edited"}]},
                                             [{"id": "line", "cue": "plain"}], policy, "archived")
    assert selected["id"] == "edited"


def test_emitted_join_loss_penalizes_a_peak_on_the_real_output_clock():
    time = torch.arange(38400) / 24000
    stock = .02 * torch.sin(2 * torch.pi * 50 * time)
    sizes = [3840, 7680, 7680, 7680, 11520]
    windows = [[SimpleNamespace(slices=((0, 0, size),))] for size in sizes]
    joins = emitted_joins(windows, len(stock))
    assert joins == [3840, 11520, 19200, 26880]
    guard = prepare_join_guard(stock, windows)
    assert emitted_join_cost(stock, guard).item() == pytest.approx(0.)
    modulation = torch.exp(-((time[:, None] - torch.tensor(joins) / 24000) / .022).square()).sum(dim=1)
    changed = (stock * (1 + 4 * modulation)).requires_grad_()
    penalty = emitted_join_cost(changed, guard)
    assert penalty.item() > 0.
    penalty.backward()
    assert changed.grad.isfinite().all() and changed.grad.abs().sum() > 0


def test_fixed_join_loss_protects_a_stock_normalized_step():
    stock = torch.zeros(23040)
    windows = [[SimpleNamespace(slices=((0, 0, 7680),))] for _ in range(3)]
    guard = prepare_join_guard(stock, windows, fixed_reference=True)
    assert guard.centers.tolist() == [7680, 15360]
    assert emitted_join_cost(stock, guard).item() == pytest.approx(0.)
    changed = stock.clone()
    changed[7680] = .01
    changed.requires_grad_()
    penalty = emitted_join_cost(changed, guard)
    assert penalty > 0.
    penalty.backward()
    assert changed.grad[7680] > 0.


def test_fixed_join_margin_compares_median_local_prominence():
    time = torch.arange(38400) / 24000
    stock = .02 * torch.sin(2 * torch.pi * 50 * time)
    sizes = [3840, 7680, 7680, 7680, 11520]
    windows = [[SimpleNamespace(slices=((0, 0, size),))] for size in sizes]
    guard = prepare_join_guard(stock, windows, fixed_reference=True)
    marginal = emitted_join_cost(stock, guard, median_margin_db=.12)
    assert marginal.item() == pytest.approx(.012)

    distances = time[:, None] - guard.centers / 24000
    modulation = torch.exp(-(distances / .025).square()).sum(dim=1)
    quieter_joins = stock * (1 - .5 * modulation)
    assert emitted_join_cost(quieter_joins, guard, median_margin_db=.12).item() == pytest.approx(
        emitted_join_cost(quieter_joins, guard).item()
    )


def test_onset_envelope_uses_local_dual_clock_speech():
    stock = torch.zeros(24000)
    stock[12000:15000] = .05 * (-1.) ** torch.arange(3000)
    anchors = {1: {"ctc": {"start_s": .50, "end_s": .60}, "whisper": (.44, .60)}}
    target = prepare_onsets(stock, anchors)
    assert onset_cost(stock, target).item() == pytest.approx(0.)
    distant = stock.clone()
    distant[1000:2000] = .03
    assert onset_cost(distant, target).item() == pytest.approx(0.)

    shifted = torch.roll(stock, 480).requires_grad_()
    cost = onset_cost(shifted, target)
    assert cost.item() > 0.
    cost.backward()
    assert shifted.grad[12000:14500].abs().sum() > 0.
    assert shifted.grad[:9000].count_nonzero() == 0


def test_held_original_source_uses_only_the_calibration_winner(tmp_path):
    def write(name, value):
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        return digest(path)

    arms = [{"id": f"original-source-{strength}", "strength": strength / 100} for strength in (50, 100)]
    panel = write("held/panel.json", [{"id": "independent", "split": "held"}])
    registration = write("held/registration.json", {"panel_sha256": panel, "shared_transcripts": 0})
    render = write("calibration/context/summary.json", {
        "fit_sha256": "fitted", "target_sha256": "calibration-targets",
        "residual_arms": arms, "hift_excitation": "exact-stock",
    })
    decision = write("calibration/selection.json", {
        "split": "calibration", "panel_sha256": "calibration-panel", "eligible": True,
        "candidate": "original-source-100", "render_sha256": render,
    })
    hold = write("held/replay.json", {"selection_sha256": decision, "registration_sha256": registration,
                                     "panel_sha256": panel})
    args = SimpleNamespace(held=tmp_path / "held", held_sha256=hold, panel_sha256="calibration-panel",
                           fit_sha256="fitted", target_sha256="calibration-targets")
    cohort, selected, _ = held_inputs(args, arms)
    assert set(cohort) == {"independent"}
    assert selected == arms[1:]
    args.fit_sha256 = "other-checkpoint"
    with pytest.raises(ValueError, match="same stock-source checkpoint"):
        held_inputs(args, arms)


def test_fixed_join_step_outlier_uses_the_stock_neighborhood():
    stock = (-35., 2., {3840: (.001, .002), 11520: (.005, .002), 19200: (.001, .002)})
    candidate = (-36., 1., {3840: (.003, .001), 11520: (.005, .001), 19200: (.005, .010)})
    result = score_lookahead.compare_fixed_joins(stock, candidate)
    assert result == {"peak_delta_db": -1., "prominence_delta_db": -1.,
                      "supported_steps": 3, "added_step_outliers": 1}


def test_calibration_can_require_recorded_join_preservation(monkeypatch):
    stock = {"id": "stock", "samples": 24000, "vocoder_joins": [3840, 11520]}
    changed = {**stock, "id": "changed"}
    arms = {("line", "stock"): stock, ("line", "edited"): changed}
    records = {row["id"]: row for row in arms.values()}
    monkeypatch.setattr(score_lookahead, "catalog", lambda root, render: (records, arms))
    monkeypatch.setattr(score_lookahead, "word_catalog", lambda root: records)
    monkeypatch.setattr(score_lookahead, "verified_word_clocks", lambda root, records: {
        key: ((0, 0), {}, {}) for key in records
    })
    monkeypatch.setattr(score_lookahead, "measures", lambda root, row, window: {
        "full_packet_db": 2., "cue_loudness_db": -20., "cue_packet_db": 4. if row["id"] == "stock" else 2.,
        "recorded_join_contrast_db": -3. if row["id"] == "stock" else -2.,
    })
    policy = {"min_rhythmic_cues": 1, "cue_improvement_db": 1., "full_regression_db": 3.,
              "cue_loudness_change_db": 3.5, "max_median_recorded_join_delta_db": 0.}
    _, ranked, selected = score_lookahead.evaluate(
        "root", {"residual_arms": [{"id": "edited"}]}, [{"id": "line", "cue": "plain"}], policy)
    assert not ranked[0]["recorded_join_gate_passed"]
    assert selected is None


def test_low_band_residual_preserves_existing_upper_bands_exactly():
    original = torch.zeros(1, 80, 16)
    updated = low_band_residual(original, torch.ones_like(original), 8)
    assert torch.equal(updated[:, :4], torch.ones_like(updated[:, :4]))
    assert torch.all(torch.diff(updated[0, 4:9, 0]) < 0)
    assert torch.equal(updated[:, 8:], original[:, 8:])


def test_distilled_residual_retains_the_absolute_packet_phase():
    torch.manual_seed(12)
    shape = (1, 82, 1)
    model = MelResidual(torch.zeros(shape), torch.ones(shape), torch.ones(shape), torch.zeros(shape))
    torch.nn.init.normal_(model.output.weight, std=.03)
    features = torch.randn(1, 80, 39)
    actual = replay_packetwise(model, features, 1.)
    assert torch.equal(actual[:, 8:], features[:, 8:])
    assert not torch.allclose(actual[:, :8], features[:, :8])
    assert apply_residual(model, features, 0.) is features


@pytest.mark.parametrize(("mode", "frames"), (("mel", 16), ("packet-history", 32)))
def test_localized_residual_replays_causal_history_and_preserves_zero_gain(mode, frames):
    torch.manual_seed(42)
    shape = (1, 82, 1)
    correction = MelResidual(torch.zeros(shape), torch.ones(shape), torch.ones(shape), torch.full(shape, .2))
    width = support_feature_count(82, frames, mode)
    support = SupportReadout(torch.zeros(width), torch.ones(width))
    model = LocalizedResidual(correction, support, frames, mode)
    mel = torch.randn(1, 80, 67)
    replay = replay_packetwise(model, mel, .75, packet=11)
    torch.testing.assert_close(replay[..., :27], apply_residual(model, mel[..., :27], .75))
    assert torch.equal(replay[:, 8:], mel[:, 8:])
    assert torch.equal(replay_packetwise(model, mel, 0.), mel)
    assert not torch.equal(replay[:, :8], mel[:, :8])
    replay[:, :8].sum().backward()
    assert support.layers[0].weight.grad.abs().sum() > 0


def test_frozen_phase_initializer_updates_only_the_verified_correction(tmp_path):
    torch.manual_seed(33)
    shape = (1, 82, 1)
    correction = MelResidual(torch.zeros(shape), torch.ones(shape), torch.ones(shape), torch.full(shape, .2))
    support = SupportReadout(torch.zeros(82 * 16), torch.ones(82 * 16))
    correction_path = tmp_path / "phase-phone.safetensors"
    support_path = tmp_path / "phase-support.safetensors"
    save_file(correction.state_dict(), correction_path)
    save_file(support.state_dict(), support_path)
    evidence = {f"{name}_sha256": name for name in ("target", "origin", "phones", "fitting_inventory", "phase_plan")}
    initial_fit = tmp_path / "fit.json"
    initial_fit.write_text(json.dumps({**evidence, "model_sha256": digest(correction_path),
                                       "localization": {"weights_sha256": digest(support_path), "context_frames": 16}}))
    args = SimpleNamespace(initial_fit=initial_fit, initial_fit_sha256=digest(initial_fit), **evidence)
    model, _ = phase_phone.frozen_phase_checkpoint(args)
    trainable = tuple(parameter for parameter in model.parameters() if parameter.requires_grad)
    optimizer = torch.optim.AdamW(trainable, lr=.01)
    mel = torch.randn(1, 80, 41)
    before = apply_residual(model, mel, 1.).detach()
    apply_residual(model, mel, 1.)[:, :8].square().mean().backward()
    optimizer.step()
    assert all(parameter.grad is None for parameter in model.readout.parameters())
    assert all(torch.equal(value, support.state_dict()[key]) for key, value in model.readout.state_dict().items())
    assert not torch.equal(before[:, :8], apply_residual(model, mel, 1.)[:, :8])
    args.phase_plan_sha256 = "different"
    with pytest.raises(ValueError, match="same native speech and targets"):
        phase_phone.frozen_phase_checkpoint(args)


def test_word_edge_guard_spans_both_clock_estimates():
    span = {"ctc": {"start_s": .1, "end_s": .3}, "whisper": [.12, .26]}
    points = torch.tensor([.02, .08, .12, .18, .235, .27, .32, .34])
    guards = protecting_frames({0: span}, points, .025)
    assert guards.tolist() == [False, True, True, False, True, True, True, False]


def test_speech_laugh_targets_stay_inside_joint_word_spans_and_away_from_neighbors():
    item = {"tagged": "My <laughter>bright fiddle</laughter> slipped."}
    anchors = {0: {"ctc": {"start_s": .05, "end_s": .28}, "whisper": [.08, .29]},
               1: {"ctc": {"start_s": .28, "end_s": .60}, "whisper": [.31, .56]},
               3: {"ctc": {"start_s": .75, "end_s": .89}, "whisper": [.76, .90]}}
    clock = torch.tensor([.28, .34, .37, .50, .53, .56, .67, .80])
    selected = word_interior_frames(item, anchors, clock, .04, .06)
    assert selected.tolist() == [False, False, True, True, False, False, False, False]


def test_waveform_loss_measures_packet_motion_and_backpropagates():
    time = torch.arange(24000, dtype=torch.float32) / 24000
    audio = ((.15 + .05 * torch.sin(2 * torch.pi * 3.125 * time)) *
             torch.sin(2 * torch.pi * 76 * time)).requires_grad_()
    levels = band_levels(audio, band_response(len(audio)))
    assert levels.shape == (2, 50)
    coefficients = packet_projector(6, 44) @ levels[0, 6:44]
    modulation = 2 * torch.linalg.vector_norm(coefficients)
    assert 4 < float(modulation.detach()) < 8
    modulation.backward()
    assert audio.grad.isfinite().all()
    assert audio.grad.abs().sum() > 0


def test_waveform_preservation_uses_only_the_protected_samples():
    stock = torch.tensor([.25, .5, .6, .2])
    guard = torch.tensor([0., 1., 2., 0.])
    identical = torch.tensor([.1, .5, .6, .25])
    changed = torch.tensor([.25, .45, .6, .2])
    assert protected_error(identical, stock, guard).item() == pytest.approx(0., abs=1e-9)
    assert protected_error(changed, stock, guard).item() > 0.


def test_decoder_edge_blend_leaves_packet_interiors_and_utterance_edges_intact():
    stock = torch.zeros(1, 80, 48)
    preview = torch.ones_like(stock)
    blended = blend_packet_edges(stock, preview, 4)
    assert torch.equal(blended[..., :4], stock[..., :4])
    assert torch.equal(blended[..., -4:], stock[..., -4:])
    assert torch.equal(blended[..., 20:28], stock[..., 20:28])
    assert torch.equal(blended[..., 12:16], blended[..., 16:20].flip(-1))
    assert torch.all(blended[..., 15:17] > .95)
