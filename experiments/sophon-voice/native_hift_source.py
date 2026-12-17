"""Differentiate the emitted HiFT waveform through its own pitch and excitation."""

from types import SimpleNamespace

import torch
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from fit_word_laugh_spectrum import HOP


def prepare_native_source(hift):
    """Promote the pitch predictor before native inference creates its tensors."""
    hift.f0_predictor.to(torch.float64)
    if any(value.is_inference() for value in hift.f0_predictor.parameters()):
        raise ValueError("Prepare the HiFT pitch predictor before the first native replay")


def excitation_terms(window, actual, protected):
    """Compare source samples only where this window emitted protected speech."""
    if actual.shape[-1] != (window.stop - window.start) * HOP:
        raise ValueError("Protected excitation must use the native PCM sample clock")
    terms = []
    for row, (_, skip, length) in enumerate(window.slices):
        offset = window.start * HOP + skip
        mask = protected[offset:offset + length]
        current = actual[row, :, skip:skip + length]
        original = window.excitation[row, :, skip:skip + length]
        terms.append((
            ((current - original).square() * mask).sum(),
            (original.square() * mask).sum(),
        ))
    return terms


def protected_pitch_weights(window, protected):
    """Weight native pitch frames by the protected samples they actually emit."""
    frames = window.stop - window.start
    weights = []
    for _, skip, length in window.slices:
        if length == 0:
            weights.append(torch.zeros(frames, device=protected.device))
            continue
        end = skip + length
        offset = window.start * HOP
        if end > frames * HOP or offset + end > protected.numel():
            raise ValueError("Protected pitch must use the native PCM sample clock")
        emitted = protected[offset + skip:offset + end]
        selected = F.pad(emitted, (skip, frames * HOP - end))
        weights.append(selected.reshape(frames, HOP).sum(dim=-1, dtype=torch.float32))
    return torch.stack(weights)


def protected_pitch_error(actual, original, weights, voiced_threshold):
    """Match voiced pitch and retain the native unvoiced side of the threshold."""
    if actual.shape != original.shape or actual.shape != weights.shape:
        raise ValueError("Pitch targets must align with the original native frames")
    deviation = torch.where(
        original > voiced_threshold, actual - original, (actual - voiced_threshold).clamp_min(0),
    )
    penalty = F.smooth_l1_loss(deviation / 5., torch.zeros_like(deviation), reduction="none")
    return (penalty * weights).sum()


def render_native_source(hift, mel, batches, *, recompute=False, observe_excitation=None, observe_pitch=None,
                         pitch_reference=None, noise_gain_db=None, pitch_shift_st=None, decode_control=None):
    """Replay recorded window geometry with regenerated source and carried phase.

    The native inference wrapper disables autograd. Use its original predictor,
    source generator and waveform decoder in the same order. Carry the actual
    phase forward by value to bound the backward graph across committed PCM.
    """
    import hift_abs

    if pitch_reference is not None and pitch_reference.shape != mel.shape:
        raise ValueError("Reference pitch must share the native mel clock")
    if pitch_shift_st is not None:
        if pitch_shift_st.shape != (mel.shape[-1],) or not torch.isfinite(pitch_shift_st).all():
            raise ValueError("Signed pitch must share the finite native frame clock")
        pitch_shift_st = pitch_shift_st.to(mel)
    if decode_control is not None and pitch_shift_st is None:
        raise ValueError("Decoder source conditioning requires an explicit pitch command")
    noise_control = None
    if noise_gain_db is not None:
        if noise_gain_db.shape != (mel.shape[-1],):
            raise ValueError("Noise gain must share the native frame clock")
        from native_hift_excitation import SourceControl
        noise_gain_db = noise_gain_db.to(mel)
        noise_control = SourceControl(hift, torch.stack((torch.zeros_like(noise_gain_db), noise_gain_db), dim=-1))

    source = hift.m_source
    sine = hift_abs.patch(hift)
    predictor = hift.f0_predictor
    lookahead = predictor.condnet[0].causal_padding
    render = SimpleNamespace()
    pieces = []
    for batch in batches:
        outputs = [None] * sum(len(window.slices) for window in batch)
        for window in batch:
            stop = window.stop + (0 if window.final else lookahead)
            x = mel[..., window.start:stop].expand(len(window.slices), -1, -1)
            pitch_input = x if pitch_reference is None else pitch_reference[..., window.start:stop].expand_as(x)
            pitch = predictor(pitch_input.to(torch.float64), finalize=window.final).to(x)
            if pitch.shape[-1] != window.stop - window.start:
                raise ValueError("Own-source pitch must use the original HiFT frame geometry")
            effective = None
            if pitch_shift_st is not None:
                from native_hift_excitation import SourceControl
                command = pitch_shift_st[window.start:window.stop]
                effective = SourceControl.activity(pitch) * command
                pitch = pitch * torch.exp2(effective / 12.)
            if observe_pitch is not None:
                observe_pitch(window, pitch)
            pitch_samples = hift.f0_upsamp(pitch[:, None]).transpose(1, 2)
            plans = [hift_abs.plan(render, window.start) for _ in window.slices]
            sine._abs = plans
            try:
                excitation_parts = sine(pitch_samples)
                if noise_control is not None:
                    excitation_parts = noise_control.noise(sine, (pitch_samples,), excitation_parts)
                harmonic = excitation_parts[0]
                phase = sine._cum_out.detach()
            finally:
                sine._abs = None
                sine._cum_out = None
            excitation = source.l_tanh(source.l_linear(harmonic)).transpose(1, 2)
            if excitation.shape != window.excitation.shape:
                raise ValueError("Own-source excitation changed the recorded sample geometry")
            if observe_excitation is not None:
                observe_excitation(window, excitation)
            for index, plan in enumerate(plans):
                hift_abs.commit(render, plan, phase[index])

            def decode(source_mel, waveform_source, final=window.final, control=effective):
                if decode_control is not None:
                    return decode_control(hift, source_mel, waveform_source, control, final)
                return hift.decode(source_mel, waveform_source, finalize=final)

            committed = x[..., :pitch.shape[-1]]
            pcm = checkpoint(decode, committed, excitation, use_reentrant=False) if recompute else decode(
                committed, excitation,
            )
            for row, (index, skip, count) in enumerate(window.slices):
                if pcm.shape[-1] - min(skip, pcm.shape[-1]) != count:
                    raise ValueError("Own-source HiFT changed the original output sample count")
                outputs[index] = pcm[row, skip:]
        pieces.extend(outputs)
    # The audited native output gain is 0.5 and the HiFT limiter is below 1.
    return torch.cat(pieces) * .5
