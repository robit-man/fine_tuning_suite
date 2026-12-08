"""Probe native cross-attention after the decoder leaves a literal opening breath."""

from contextvars import ContextVar

from training_suite.training.sophon_voice.latent_targets import leading_breath_condition


def attach_breath_attention(upstream, *, initial_segment, reencode, mask_cross=True, mask_history=False, trace=None):
    if not upstream.EVTOK:
        raise RuntimeError("opening breath attention requires native event tokens")
    if reencode and not mask_cross:
        raise ValueError("replacement lexical memory requires masking the opening event row")
    native_refresh, native_prep = upstream.Session.refresh, upstream.FG.prep
    active = ContextVar("native_breath_attention_session", default=None)

    if mask_history:
        native_reset_slot = upstream.FG.Engine.reset_slot

        def reset_slot(engine, slot):
            saved = getattr(engine, "_breath_history_clock", None)
            if saved is not None:
                engine.arT[:len(saved)].copy_(saved)
                engine._breath_history_clock = None
            native_reset_slot(engine, slot)

        upstream.FG.Engine.reset_slot = reset_slot

    def prep(model, tokenizer, lines, languages, conditions=None):
        encoded = native_prep(model, tokenizer, lines, languages, conditions)
        session = active.get()
        if session is None:
            return encoded
        _, compiled_breath = leading_breath_condition(upstream, conditions, None)
        if not compiled_breath or not any(char.isalnum() for char in lines[0]):
            session.breath_attention_memory = None
            return encoded
        condition = conditions[0]
        ids = condition["ids"]
        memory, tokens, offset, global_condition = encoded[0]
        if len(ids) < 3 or tokens != len(ids):
            session.breath_attention_memory = None
            return encoded
        alternate = None
        if reencode:
            # Retain later cues and emphasis and encode the same text with the leading
            # event row omitted. The original cursor and token count stay in force.
            features = condition["evv"][1:]
            lexical_condition = {**condition, "ids": ids[1:], "evv": features}
            if not features[:, :upstream.S.EV_NC + 2].any():
                lexical_condition.pop("evv")
            clean, count, off, _ = native_prep(model, tokenizer, lines, languages, [lexical_condition])[0]
            if off != offset or count != tokens - 1 or len(clean) != len(memory) - 1:
                raise RuntimeError("lexical memory differs from the native cursor layout")
            alternate = memory.clone()
            alternate[offset + 1:] = clean[offset:]
        session.breath_attention_memory = (offset, tokens, global_condition, alternate)
        return encoded

    def refresh(session, core, slot, cursor=0):
        previous = session.loaded
        eligible = initial_segment(session) and session.text.lstrip().startswith("[breath]")
        scope = active.set(session if eligible else None)
        try:
            result = native_refresh(session, core, slot, cursor)
        finally:
            active.reset(scope)
        if not eligible or cursor == 0 or session.talk_done:
            return result
        compiled = getattr(session, "breath_attention_memory", None)
        fitted_version = getattr(session, "breath_attention_version", None)
        if compiled is None or fitted_version == session.loaded:
            return result
        offset, tokens, global_condition, alternate = compiled
        if mask_history and getattr(core.eng, "_breath_history_clock", None) is None:
            engine = core.eng
            if engine.B != 1 or slot != 0:
                raise RuntimeError("opening breath history masking requires one Talker slot")
            breath_end = int(engine.pos[slot])
            if not 0 < breath_end < engine.Tmax:
                raise RuntimeError("the opening breath ended outside the native frame window")
            prefix = engine.arT[:breath_end]
            engine._breath_history_clock = prefix.clone()
            # The live graph uses arT > pos as its self-attention mask. Keep
            # the original recurrent feedback frame, cursor and codec history.
            prefix.fill_(engine.Tmax)
        if alternate is not None:
            limit = tokens if session.loaded_final else tokens + 10**6
            core.eng.load(slot, alternate, limit, offset, global_condition)
        if mask_cross:
            core.eng.mpad[slot, offset] = True
        session.breath_attention_version = session.loaded
        if trace is not None:
            trace(session, cursor, session.loaded != previous)
        return result

    upstream.FG.prep = prep
    upstream.Session.refresh = refresh
