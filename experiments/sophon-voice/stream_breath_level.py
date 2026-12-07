"""Experimental PCM level control for an explicitly compiled opening breath."""

from contextvars import ContextVar
from hashlib import sha256
import json
from time import monotonic

import numpy as np


SAMPLE_RATE = 24000
# Five independent native rehearsal takes peaked in the window starting at 260 ms.
# The release ends inside the second native PCM block, before the earliest lexical margin.
EDIT_START = 180 * SAMPLE_RATE // 1000
EDIT_END = 320 * SAMPLE_RATE // 1000
ATTACK = 32 * SAMPLE_RATE // 1000
RELEASE = 60 * SAMPLE_RATE // 1000


def gain_curve(level_db):
    if not -12 <= level_db <= 0:
        raise ValueError("opening breath level is limited to 12 dB of attenuation")
    envelope = np.ones(EDIT_END - EDIT_START, dtype=np.float32)
    envelope[:ATTACK] = .5 - .5 * np.cos(np.linspace(0, np.pi, ATTACK))
    envelope[-RELEASE:] = .5 + .5 * np.cos(np.linspace(0, np.pi, RELEASE))
    return np.power(10., envelope * (level_db / 20), dtype=np.float32)


def attach_breath_level(upstream, level_db, *, initial_segment, audit_dir=None):
    from training_suite.training.sophon_voice.latent_targets import leading_breath_condition

    if not upstream.EVTOK:
        raise RuntimeError("opening breath level requires the native event-token compiler")
    curve = gain_curve(level_db)
    native_prep = upstream.FG.prep
    native_refresh = upstream.Session.refresh
    native_render = upstream.Render
    first_compile = ContextVar("opening_breath_pcm_render", default=None)

    class BreathLevelRender(native_render):
        def __init__(self, core, language):
            super().__init__(core, language)
            self.leading_breath = False
            self.left_opening_cue = False
            self.level_attempted = False

        def after_wav(self, waveform, offset):
            start = self.off
            audio = super().after_wav(waveform, offset)
            end = self.off
            if not self.leading_breath or self.level_attempted or end < EDIT_END:
                return audio
            self.level_attempted = True
            # The entire envelope must fit in this packet, with no future PCM or
            # discontinuity at the packet boundaries if the cursor advances.
            eligible = not self.left_opening_cue and start <= EDIT_START and end - start == len(audio)
            stamp = monotonic()
            trace = {"level_db": level_db, "packet_start": start, "packet_end": end,
                     "cursor_left_opening": self.left_opening_cue, "eligible": eligible,
                     "applied": eligible and bool(level_db), "monotonic": stamp}
            if eligible and level_db:
                if audit_dir is not None:
                    # Match Session._out's original int16 conversion for a paired lexical audit.
                    original = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
                    filename = f"{stamp:.9f}.pcm"
                    with (audit_dir / filename).open("xb") as capture:
                        capture.write(original)
                    trace.update(original_packet=filename, original_packet_sha256=sha256(original).hexdigest())
                audio = audio.copy()
                audio[EDIT_START - start:EDIT_END - start] *= curve
            print("BREATH_LEVEL " + json.dumps(trace), flush=True)
            return audio

    def refresh(session, core, slot, cursor=0):
        render = session.R
        if cursor != 0:
            render.left_opening_cue = True
        if session.loaded >= 0 or not initial_segment(session) or not session.text.lstrip().startswith("[breath]"):
            return native_refresh(session, core, slot, cursor)
        scope = first_compile.set(render)
        try:
            return native_refresh(session, core, slot, cursor)
        finally:
            first_compile.reset(scope)

    def prep(model, tokenizer, lines, languages, conds=None):
        render = first_compile.get()
        if render is not None:
            _, render.leading_breath = leading_breath_condition(upstream, conds, None)
        return native_prep(model, tokenizer, lines, languages, conds)

    upstream.Render = BreathLevelRender
    upstream.Session.refresh = refresh
    upstream.FG.prep = prep
