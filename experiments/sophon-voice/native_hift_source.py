"""Differentiate the emitted HiFT waveform through its own pitch and excitation."""

from types import SimpleNamespace

import torch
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


def render_native_source(hift, mel, batches, *, recompute=False, observe_excitation=None):
    """Replay recorded window geometry with regenerated source and carried phase.

    The native inference wrapper disables autograd. Use its original predictor,
    source generator and waveform decoder in the same order. Carry the actual
    phase forward by value to bound the backward graph across committed PCM.
    """
    import hift_abs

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
            pitch = predictor(x.to(torch.float64), finalize=window.final).to(x)
            if pitch.shape[-1] != window.stop - window.start:
                raise ValueError("Own-source pitch must use the original HiFT frame geometry")
            pitch_samples = hift.f0_upsamp(pitch[:, None]).transpose(1, 2)
            plans = [hift_abs.plan(render, window.start) for _ in window.slices]
            sine._abs = plans
            try:
                harmonic, _, _ = sine(pitch_samples)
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

            def decode(source_mel, waveform_source, final=window.final):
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
