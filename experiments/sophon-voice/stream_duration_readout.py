"""Attach an experimental learned duration readout to an isolated native worker."""

from pathlib import Path

import torch
from safetensors.torch import load_file

from training_suite.training.sophon_voice.duration_readout import DurationReadout, clock_features


def attach_duration_readout(upstream, fit, checkpoint: Path, *, joint=False):
    """Use the worker's explicit affect cue and real native cursor state."""
    styles = tuple(fit['styles'])
    supported = {row['style'] for row in fit['coverage']}
    if len(set(styles)) != len(styles) or not supported <= set(styles):
        raise ValueError('Learned duration control inventory changed')
    initialize, refresh = upstream.Core.__init__, upstream.Session.refresh

    def initialize_core(core):
        initialize(core)
        engine = core.eng
        device = engine.cf.device
        if joint:
            from training_suite.training.sophon_voice.joint_duration_readout import JointDurationReadout

            weights = JointDurationReadout(core.m.bos.numel(), core.m.mu.numel(), len(styles),
                                           fit['rank'], upstream.S.NADV, frame_context=fit.get('frame_context',False))
        else:
            weights = DurationReadout(core.m.bos.numel(), len(styles), fit['rank'], upstream.S.NADV)
        weights.load_state_dict(load_file(checkpoint), strict=True)
        weights.to(device).eval().requires_grad_(False)
        readout = weights.duration if joint else weights
        active = torch.zeros(engine.B, len(styles), device=device)
        controls = {}
        for style in supported:
            for grade, strength in (('light', .5), ('strong', 1.)):
                vector = torch.zeros(len(styles), device=device)
                vector[styles.index(style)] = strength
                controls[(style, grade)] = vector

        def state():
            # A nonfinal text stream temporarily adds this sentinel to n.
            count = torch.where(engine.n >= 10**6, engine.n - 10**6, engine.n)
            limit = engine.slim.gather(1, engine.cur.clamp_max(engine.Smax-1)[:, None])[:, 0]
            return clock_features(engine.cf, engine.cur, engine.stall, count, limit)

        def advance_hook(_module, inputs, output):
            with torch.autocast(device_type=device.type, enabled=False):
                corrected, _ = readout(inputs[0], state(), active, output, torch.zeros_like(engine.cf))
            return corrected

        def stop_hook(_module, inputs, output):
            with torch.autocast(device_type=device.type, enabled=False):
                _, corrected = readout(inputs[0], state(), active,
                                       output.new_zeros((engine.B, upstream.S.NADV)), output[:, 0])
            return corrected[:, None]

        core.duration_controls = active
        core.duration_vectors = controls
        core.m.adv.register_forward_hook(advance_hook)
        core.m.stop.register_forward_hook(stop_hook)
        if joint:
            native_sample = core.m.fm.sample

            def sample_frames(hidden, temperature, retained):
                original = native_sample(hidden, temperature, retained)
                with torch.autocast(device_type=device.type, enabled=False):
                    return weights.frames(hidden, state(), active, original, core.m.sd, core.m.mu)

            core.m.fm.sample = sample_frames

    def refresh_text(session, core, slot, cursor=0):
        cue = getattr(session, '_affect_cue', None)
        control = core.duration_controls[slot]
        vector = core.duration_vectors.get((cue.style, cue.grade)) if cue is not None else None
        if vector is None:
            control.zero_()
        else:
            control.copy_(vector)
        return refresh(session, core, slot, cursor)

    upstream.Core.__init__ = initialize_core
    upstream.Session.refresh = refresh_text
