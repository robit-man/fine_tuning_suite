"""Replay native HiFT with continuous, cue-conditioned source controls."""

from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import torch

from fit_word_laugh_spectrum import HOP
from native_hift_replay import pcm16_bytes


def smooth_frames(values):
    """Three causal frames with the first value as the initial state."""
    past = np.pad(values, ((2, 0), (0, 0)), mode="edge")
    return .55 * past[2:] + .30 * past[1:-1] + .15 * past[:-2]


def window_controls(controls, offsets, frames):
    offsets = torch.as_tensor(offsets, device=controls.device)
    positions = offsets[:, None] + torch.arange(frames, device=controls.device)[None]
    return controls[positions]


def join_samples(parts):
    sizes = [len(part) for part in parts if len(part)]
    return np.cumsum(sizes)[:-1].tolist()


class SourceControl:
    def __init__(self, hift, controls):
        self.controls = controls
        self.sine = hift.m_source.l_sin_gen

    def offsets(self):
        # These are the same absolute frame offsets the source noise and phase
        # tracker use across overlapping native render windows.
        if self.sine._abs is None:
            raise ValueError("Source control requires absolute-phase HiFT")
        return [row[3] for row in self.sine._abs]

    @staticmethod
    def activity(pitch):
        value = ((pitch - 65.) / 35.).clamp(0., 1.)
        return value.square() * (3. - 2. * value)

    def pitch(self, module, inputs, output):
        offset = window_controls(self.controls[:, 0], self.offsets(), output.shape[-1])
        return output * torch.exp2(self.activity(output) * offset / 12.)

    def reference_pitch_input(self, stock_mel):
        """Run the pitch predictor on the original mel for the same native window."""
        def replace(_module, inputs):
            frames = inputs[0].shape[-1]
            starts = torch.as_tensor(self.offsets(), device=stock_mel.device)
            indices = starts[:, None] + torch.arange(frames, device=stock_mel.device)
            original = stock_mel[0][:, indices].transpose(0, 1)
            if original.shape != inputs[0].shape:
                raise ValueError("Reference pitch must keep the same original HiFT window")
            return (original.to(inputs[0]), *inputs[1:])

        return replace

    def noise(self, module, inputs, output):
        voiced_harmonics_and_noise, voiced, noise = output
        pitch = inputs[0]
        samples = pitch.shape[1]
        if samples % HOP:
            raise ValueError("Unexpected HiFT excitation clock")
        offsets = torch.as_tensor(self.offsets(), device=pitch.device)
        positions = torch.arange(samples, device=pitch.device)
        frame = offsets[:, None] + positions[None] // HOP
        fraction = (positions % HOP).to(pitch.dtype) / HOP
        channel = self.controls[:, 1]
        interpolation = channel[(frame - 1).clamp_min(0)] * (1. - fraction) + channel[frame] * fraction
        gain = torch.exp(interpolation[..., None] * self.activity(pitch) * (np.log(10) / 20))
        adjustment = noise * (gain - 1.)
        return voiced_harmonics_and_noise + adjustment, voiced, noise + adjustment


@torch.no_grad()
def render(engine, hift, mel, batches, correction, *, strength, stock_pitch_mel=None):
    """Apply the learned controls to the original pitch and source synthesis."""
    if mel.shape[-1] != len(correction) or not 0 <= strength <= 1:
        raise ValueError("Excitation strength or frame count does not match native input")
    if correction.shape[1:] != (2,) or not np.isfinite(correction).all():
        raise ValueError("Use finite paired pitch and noise gains at each native frame")
    if stock_pitch_mel is not None and stock_pitch_mel.shape != mel.shape:
        raise ValueError("Reference pitch must be on the same mel clock as the new waveform")
    control = SourceControl(hift, torch.as_tensor(correction, dtype=mel.dtype, device=mel.device) * strength)
    session = SimpleNamespace(mel_cum=None, off=0)
    output = []
    with ExitStack() as hooks:
        if strength and stock_pitch_mel is not None:
            hooks.enter_context(hift.f0_predictor.register_forward_pre_hook(control.reference_pitch_input(stock_pitch_mel)))
        if strength and correction[:, 0].any():
            hooks.enter_context(hift.f0_predictor.register_forward_hook(control.pitch))
        if strength and correction[:, 1].any():
            hooks.enter_context(control.sine.register_forward_hook(control.noise))
        for batch in batches:
            prefix = batch[0]["prefix_frames"]
            if any(win["prefix_frames"] != prefix for win in batch):
                raise ValueError("Native render windows use different cumulative prefixes")
            session.mel_cum = mel[..., :prefix]
            entries = [(session, win["start_frame"], win["final"]) for win in batch]
            pcm = engine.EN._hift_batch(hift, entries)
            output.extend(engine.Render.after_wav(session, audio, start)
                          for audio, (_, start, _) in zip(pcm, entries, strict=True))
    waveform = np.concatenate(output)
    if len(waveform) != mel.shape[-1] * HOP:
        raise ValueError("Learned excitation changed the native PCM duration")
    return pcm16_bytes(torch.from_numpy(waveform)), join_samples(output)
