"""Compare native global and first-token conditioning for a literal opening breath."""

from contextvars import ContextVar
from hashlib import sha256
import json

from training_suite.training.sophon_voice.latent_targets import leading_breath_condition


def attach_breath_lead(upstream, *, initial_segment, local_conditioning=False):
    if not upstream.EVTOK:
        raise RuntimeError("the lead-vector comparison requires the native event-token compiler")
    native_refresh, native_prep = upstream.Session.refresh, upstream.FG.prep
    active = ContextVar("opening_breath_lead_session", default=None)

    def refresh(session, core, slot, cursor=0):
        previous = session.loaded
        scope = active.set(session if initial_segment(session) else None)
        try:
            result = native_refresh(session, core, slot, cursor)
        finally:
            active.reset(scope)
        if session.loaded != previous and getattr(session, "breath_lead_enabled", False):
            session.ntok -= 1
            # Upstream builds its dwell limits from the pre-hook token list.
            limits = core.eng.slim[slot]
            limits[:-1].copy_(limits[1:].clone())
            limits[-1] = core.eng.stall_n
            limits[0] = upstream.EVCAP_LEAD
        return result

    def prep(model, tokenizer, lines, languages, conditions=None):
        session = active.get()
        if session is None or getattr(session, "breath_lead_enabled", None) is False:
            return native_prep(model, tokenizer, lines, languages, conditions)

        _, compiled_breath = leading_breath_condition(upstream, conditions, None)
        first_token = None
        if local_conditioning and compiled_breath:
            first_token = next((i for i, token in enumerate(conditions[0]["ids"][1:-1])
                                if token != upstream.S.P_ID and any(
                                    char.isalnum() for char in tokenizer.decode([token])
                                )), None)
        eligible = (compiled_breath and session.text.lstrip().startswith("[breath]")
                    and any(char.isalnum() for char in lines[0])
                    and (not local_conditioning or first_token is not None))
        if getattr(session, "breath_lead_enabled", None) is True and not eligible:
            raise RuntimeError("an active native lead-vector session lost its opening cue")
        # Decide on the first compilation. Later text must use the same cursor coordinates.
        session.breath_lead_enabled = eligible
        if not eligible:
            return native_prep(model, tokenizer, lines, languages, conditions)

        compiled = conditions[0]
        ids, events = compiled["ids"], compiled["evv"]
        if len(ids) < 3 or len(ids) != len(events) or compiled.get("lead") is not None:
            raise ValueError("unexpected native opening-breath condition")
        adjusted = {**compiled, "ids": ids[1:], "evv": events[1:], "lead": events[0].clone()}
        if local_conditioning:
            channel = upstream.MK.PT["[breath]"] - 1
            local = adjusted["evv"].clone()
            local[first_token, channel] = events[0, channel]
            adjusted.update(lead=None, evv=local)
        print("BREATH_LEAD " + json.dumps({"text_sha256": sha256(lines[0].encode()).hexdigest(),
                                         "conditioning": "first-token" if local_conditioning else "global",
                                         "original_tokens": len(ids), "conditioned_tokens": len(ids) - 1,
                                         "native_refresh": session.loaded}), flush=True)
        return native_prep(model, tokenizer, lines, languages, [adjusted])

    upstream.Session.refresh = refresh
    upstream.FG.prep = prep
