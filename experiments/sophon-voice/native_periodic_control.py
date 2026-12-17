"""Render continuous periodicity controls on the original native HiFT clock."""

from contextlib import ExitStack
from types import SimpleNamespace

import numpy as np
import torch

from fit_word_laugh_spectrum import feature_grid, HOP
from native_hift_excitation import SourceControl, join_samples, smooth_frames
from native_hift_replay import pcm16_bytes


def frame_controls(mel, amount, policy):
    """Accept a constant or causal per-frame pitch and harmonicity command."""
    frames = mel[0].float().cpu().numpy()
    _, activity = feature_grid(frames, policy['activity_floor'])
    command = np.asarray(amount, dtype=np.float64)
    if (command.shape not in ((2,), (frames.shape[-1], 2))
            or not np.isfinite(command).all()
            or (np.abs(command) > [10., 8.]).any()):
        raise ValueError('Expected finite bounded pitch and harmonicity commands on the native mel clock')
    return smooth_frames(activity[:, None] * command)


@torch.no_grad()
def render(engine, hift, mel, batches, amount, policy, transform):
    """Preserve the causal pitch mask, original frame scheduling and source-noise contour."""
    commands = frame_controls(mel, amount, policy)
    source_commands = commands.copy()
    source_commands[:, 1] *= -3.
    control = SourceControl(hift, torch.as_tensor(source_commands, device=mel.device, dtype=mel.dtype))
    predictor = hift.f0_predictor
    predictor.to(torch.float64)
    original_pitch = predictor.forward
    original_inference = hift.inference
    floor = control.sine.voiced_threshold
    output, ready_traces = [], {}
    fields = ("stock", "conditioned", "source", "pitch_command", "activation")
    trace = {name: np.full(mel.shape[-1], np.nan, np.float64) for name in fields}

    def inference(speech_feat, finalize):
        offsets = control.offsets()
        stock = original_pitch(speech_feat.to(torch.float64), finalize=finalize)
        starts = torch.as_tensor(offsets, device=speech_feat.device, dtype=torch.long)
        positions = starts[:, None] + torch.arange(speech_feat.shape[-1], device=speech_feat.device)[None]
        ready = stock.shape[-1]
        per_frame = control.controls[positions]
        desired = per_frame[:, :ready, 0]
        contrast = per_frame[:, :ready, 1] / -3.
        active = (stock > max(75., floor)) & ((desired.abs() > 0.) | (contrast.abs() > 0.))
        desired = desired * active
        contrast = contrast * active
        current = speech_feat[..., :ready]
        updated = transform(current, desired, pitch_hz=stock,contrast_db=contrast)
        updated = torch.where(active[:, None], updated, current)
        full = torch.cat((updated, speech_feat[..., ready:]), dim=-1)
        changed = original_pitch(full.to(torch.float64), finalize=finalize)
        shifted=stock*torch.exp2(control.activity(stock)*desired/12.)
        # Do not turn an originally voiced frame into an unvoiced frame solely
        # by moving F0 close to the native SineGen threshold.
        source=torch.where(active,shifted.clamp_min(floor+.001),stock)
        activation = control.activity(stock) * active
        for index, offset in enumerate(offsets):
            key = (offset, bool(finalize))
            if key in ready_traces:
                raise RuntimeError("Ambiguous source trace within a single native output batch")
            ready_traces[key] = {name: field[index].detach().float().cpu().numpy()
                                 for name, field in zip(fields, (stock, changed, source, desired, activation), strict=True)}

        # Feed exactly the ready F0 computed on the stock or controlled frame path.
        def pitch_forward(features, finalize):
            if finalize is None or features.shape[0] != source.shape[0]:
                raise RuntimeError("Native pitch inference changed the expected batch geometry")
            return source

        predictor.forward = pitch_forward
        try:
            return original_inference(speech_feat=full, finalize=finalize)
        finally:
            predictor.forward = original_pitch

    session = SimpleNamespace(mel_cum=None, off=0)
    try:
        with ExitStack() as hooks:
            if bool((source_commands[:, 1] != 0).any()):
                hooks.enter_context(control.sine.register_forward_hook(control.noise))
            hift.inference = inference
            for batch in batches:
                prefix = batch[0]["prefix_frames"]
                if any(win["prefix_frames"] != prefix for win in batch):
                    raise ValueError("The original native render batch has unequal mel prefixes")
                session.mel_cum = mel[..., :prefix]
                entries = [(session, win["start_frame"], win["final"]) for win in batch]
                pcm = engine.EN._hift_batch(hift, entries)
                for audio, (_, start, final) in zip(pcm, entries, strict=True):
                    previous = session.off
                    part = engine.Render.after_wav(session, audio, start)
                    if previous % HOP or len(part) % HOP:
                        raise ValueError("Native frame trace requires the exact original sample clock")
                    first, last = previous // HOP, session.off // HOP
                    record = ready_traces.pop((start, bool(final)))
                    for name in fields:
                        selected = record[name][first - start:last - start]
                        if len(selected) != last - first or np.isfinite(trace[name][first:last]).any():
                            raise ValueError("Missing or repeated actual source frames")
                        trace[name][first:last] = selected
                    output.append(part)
                if ready_traces:
                    raise ValueError("Unconsumed native pitch observations")
    finally:
        hift.inference = original_inference
        predictor.forward = original_pitch
    waveform = np.concatenate(output)
    if len(waveform) != mel.shape[-1] * HOP or any(not np.isfinite(value).all() for value in trace.values()):
        raise ValueError("Cepstral conditioning must retain every original native PCM frame")
    return pcm16_bytes(torch.from_numpy(waveform)), join_samples(output), trace
