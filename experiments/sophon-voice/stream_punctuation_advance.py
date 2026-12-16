"""Load the optional punctuation weights in the original single-slot Talker service."""

from contextvars import ContextVar

from training_suite.training.sophon_voice.punctuation_advance import PunctuationAdvance
from training_suite.training.sophon_voice.terminal_readiness import TerminalReadiness


TERMINAL_SCHEMAS = ("phosphor.talker.punctuation-advance.v1", "phosphor.talker.terminal-readiness.v1")


def attach_punctuation_advance(upstream, receipt, tokenizer, strength):
    schema = receipt["schema"]
    if schema == TERMINAL_SCHEMAS[0]:
        gate_type = PunctuationAdvance
    elif schema == TERMINAL_SCHEMAS[1] and receipt.get("kind") == "terminal_readiness_v1":
        gate_type = TerminalReadiness
    else:
        raise ValueError("Unknown pinned terminal model schema")
    initialize, refresh, prep = upstream.Core.__init__, upstream.Session.refresh, upstream.FG.prep
    preparing = ContextVar("punctuation_advance_preparing", default=None)

    def initialize_core(core):
        initialize(core)
        core.punctuation_advance = gate_type(core.eng, receipt, tokenizer, upstream.S.P_ID, strength)
        core.m.adv.register_forward_hook(core.punctuation_advance)

    def refresh_text(session, core, slot, cursor=0):
        token = preparing.set((session, core))
        try:
            return refresh(session, core, slot, cursor)
        finally:
            preparing.reset(token)

    def prepare_text(model, tokenizer, texts, languages, conds=None):
        memory = prep(model, tokenizer, texts, languages, conds)
        current = preparing.get()
        if current is not None:
            session, core = current
            gate = core.punctuation_advance
            if session.lang == "en" and session.final and len(texts) == 1:
                ids = ((conds or [None])[0] or {}).get("ids")
                if ids is None:
                    ids = [*tokenizer(texts[0], add_special_tokens=False).input_ids, core.IM]
                gate.load_tokens(ids)
            else:
                gate.clear_tokens()
        return memory

    upstream.Core.__init__ = initialize_core
    upstream.Session.refresh = refresh_text
    upstream.FG.prep = prepare_text
