"""Attach a fitted lexical handoff to the pinned native Talker graphs."""

from contextvars import ContextVar
from time import monotonic

from safetensors.torch import load_file
import torch
from torch.nn import functional as F

from training_suite.training.sophon_voice.latent_targets import leading_breath_condition


LEXICAL_TOKENS = 3


def attach_lexical_handoff(upstream, path, *, initial_segment):
    if not upstream.EVTOK:
        raise RuntimeError("the fitted handoff requires the native event-token compiler")
    weights = load_file(path)
    if weights.keys() != {"down", "up"} or not all(
        value.ndim == 2 and torch.isfinite(value).all() for value in weights.values()
    ):
        raise ValueError("invalid native Talker handoff weights")
    native_init = upstream.Core.__init__
    native_refresh = upstream.Session.refresh
    native_prep = upstream.FG.prep
    active = ContextVar("native_opening_handoff_compile", default=None)

    def init(core):
        native_init(core)
        state = core.eng
        rank = weights["down"].shape[0]
        if (weights["down"].shape != (rank, core.m.bos.numel())
                or weights["up"].shape != (state.fout.shape[-1], rank) or not 1 <= rank <= 64):
            raise ValueError("handoff weights do not fit the pinned native Talker")
        down, up = (weights[name].to(core.m.bos.device) for name in ("down", "up"))
        state.handoff = torch.zeros_like(state.done)
        native_sample = core.m.fm.sample

        def sample(hidden, temp, zrest):
            frame = native_sample(hidden, temp, zrest)
            enabled = state.handoff & (state.cur >= 1) & (state.cur <= LEXICAL_TOKENS) & (state.cur < state.n - 1)
            correction = F.linear(F.linear(hidden, down), up).float()
            return torch.where(enabled[:, None], frame + correction, frame)

        core.m.fm.sample = sample

    def refresh(session, core, slot, cursor=0):
        if session.loaded >= 0:
            return native_refresh(session, core, slot, cursor)
        core.eng.handoff[slot] = False
        if not initial_segment(session) or not session.text.lstrip().startswith("[breath]"):
            return native_refresh(session, core, slot, cursor)
        tag = active.set((core, slot))
        try:
            return native_refresh(session, core, slot, cursor)
        finally:
            active.reset(tag)

    def prep(model, tokenizer, lines, langs, conds=None):
        scope = active.get()
        response = native_prep(model, tokenizer, lines, langs, conds)
        if scope is not None:
            _, compiled = leading_breath_condition(upstream, conds, None)
            core, slot = scope
            core.eng.handoff[slot] = compiled
            if compiled:
                print(f"LEXICAL_HANDOFF_COMPILED {monotonic():.9f}", flush=True)
        return response

    upstream.Core.__init__ = init
    upstream.Session.refresh = refresh
    upstream.FG.prep = prep
