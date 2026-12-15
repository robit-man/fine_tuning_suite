"""Run controlled stop and opening-breath experiments on the pinned Talker server."""

import argparse
from collections import deque
from contextvars import ContextVar
from hashlib import file_digest, sha256
import importlib
import json
from math import log
import os
from pathlib import Path
import runpy
import sys
from time import monotonic
from unicodedata import category


SOURCE_SHA256 = {
    "engine220.py": "234ec1418c5d4309d33500e90dfec3ecf7526d20e96a41d66cf975b6e8941adf",
    "talker220_engine.py": "e9a6306f5ecc7f7ecf816608cc5624cbf9c0f325a43c6efbce9b8ecb22069363",
    "talker220_server.py": "5773ee9fb78709e34bd3b9b5574fa1f49010445c1a7f3cc3012c908f83336f93",
}
PUNCTUATION_SOURCE_REVISION = "2eddefbdee84fe32e4b27b8c1b67b5e3af0e68b6"
VOICE_SHA256 = "dca0af81d8862fe22b42f110341666bd029079446cbf3a1b76e0bdc9b3d40de1"
STRONG_STOP = log(0.98 / 0.02)
OPENING_MEL_BLOCKS = 2
NATIVE_MEL_BLOCK_FRAMES = 16


def terminal_suffix(tokens):
    """Identify a separate punctuation suffix following a lexical token."""
    if len(tokens) < 3 or tokens[-1] != "<|im_end|>":
        return None
    first_punctuation = len(tokens) - 1
    while first_punctuation:
        token = tokens[first_punctuation - 1].strip()
        if not token or not all(category(char).startswith("P") for char in token):
            break
        first_punctuation -= 1
    if not 0 < first_punctuation < len(tokens) - 1:
        return None
    last_lexical = tokens[first_punctuation - 1]
    if last_lexical.startswith("<|") or not any(char.isalnum() for char in last_lexical):
        return None
    return first_punctuation - 1, len(tokens) - 1


def attach_stop_guard(upstream, torch, *, trace_step=None):
    native_init = upstream.Core.__init__
    native_refresh = upstream.Session.refresh
    native_prep = upstream.FG.prep
    refresh_tokens = []

    def prep(model, tokenizer, lines, languages, conds=None):
        result = native_prep(model, tokenizer, lines, languages, conds)
        condition = (conds[0] or {}) if conds is not None else {}
        ids = condition.get("ids")
        if ids is None:
            ids = tokenizer(lines[0], add_special_tokens=False).input_ids
            ids = [*ids, tokenizer.convert_tokens_to_ids("<|im_end|>")]
        refresh_tokens[:] = [tokenizer.decode([token]) for token in ids]
        return result

    def refresh(session, core, slot, cursor=0):
        previous_version = session.loaded
        refresh_tokens.clear()
        native_refresh(session, core, slot, cursor)
        if session.loaded != previous_version:
            session.stop_guard_suffix = terminal_suffix(refresh_tokens) if session.loaded_final else None
            session.stop_guard_votes = deque(maxlen=3)
            if trace_step is not None:
                session.stop_guard_tokens = tuple(refresh_tokens)

    def init(core):
        native_init(core)
        if len(core.slots) != 1:
            raise RuntimeError("the stop guard is qualified for exactly one Talker slot")
        engine = core.eng
        native_step = engine.step
        stop_logit = torch.empty_like(engine.cur[:1], dtype=torch.float32)

        def record_stop(_module, _inputs, output):
            stop_logit.copy_(output[0].float())

        core.m.stop.register_forward_hook(record_stop)

        def step():
            session = core.slots[0]
            if session is None:
                native_step()
                return
            suffix = getattr(session, "stop_guard_suffix", None)
            armed = (suffix is not None and not session.cancelled
                     and getattr(session, "stop_guard_enabled", True)
                     and not getattr(session, "stop_guard_applied", False))
            if not armed and trace_step is None:
                native_step()
                return
            position, cursor, limit, dwell, done = (
                engine.pos, engine.cur, engine.n, engine.stall, engine.done,
            )
            before = torch.stack((position, cursor, limit, dwell, done.int()))[:, 0]
            native_step()
            snapshot = torch.cat((before.float(), stop_logit, cursor[:1].float(), done[:1].float())).tolist()
            pre_pos, pre_cursor, pre_limit, pre_dwell, pre_done, logit, post_cursor, post_done = snapshot
            if trace_step is not None:
                trace_step(session, {"frame": int(pre_pos), "cursor": int(pre_cursor), "limit": int(pre_limit),
                                     "dwell": int(pre_dwell), "stop_logit": logit, "next_cursor": int(post_cursor),
                                     "emitted": not post_done})
            if not armed:
                return
            last_lexical, eos = suffix
            if pre_done or pre_limit != eos + 1 or session.cancelled:
                return
            votes = session.stop_guard_votes
            if not last_lexical <= pre_cursor < eos:
                votes.clear()
                return
            votes.append(logit >= STRONG_STOP)
            min_dwell = 4 if pre_cursor == last_lexical else 1
            if pre_dwell < min_dwell or sum(votes) < 2 or post_cursor == eos:
                return
            engine.cur[0] = eos
            engine.cf[0] = eos
            engine.lastc[0] = eos
            engine.stall[0] = 0
            engine.tend[0] = int(pre_pos)
            session.stop_guard_applied = True
            trace = {"frame": int(pre_pos), "cursor": int(pre_cursor), "eos": eos,
                     "dwell": int(pre_dwell), "monotonic": monotonic(),
                     "segment_sha256": sha256(session.text.encode()).hexdigest()}
            print("STOP_GUARD " + json.dumps(trace), flush=True)

        engine.step = step

    upstream.FG.prep = prep
    upstream.Session.refresh = refresh
    upstream.Core.__init__ = init


def verify(path, expected):
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"digest mismatch for {path}")


def initial_segment(session):
    # The pinned server exclusively uses the gap emitter for subsequent segments.
    return getattr(session.emit, "__name__", None) != "_emit_after_gap"


def attach_breath_strength(upstream, percent):
    from training_suite.training.sophon_voice.latent_targets import leading_breath_condition

    if not upstream.EVTOK:
        raise RuntimeError("leading breath strength requires the native event-token compiler")
    native_prep = upstream.FG.prep
    native_refresh = upstream.Session.refresh
    reply_opening = ContextVar("initial_native_speech_segment", default=False)

    def refresh(session, core, slot, cursor=0):
        # The upstream compiler aliases breath and gasp to the same feature.
        scope = reply_opening.set(initial_segment(session) and session.text.lstrip().startswith("[breath]"))
        try:
            return native_refresh(session, core, slot, cursor)
        finally:
            reply_opening.reset(scope)

    def prep(model, tokenizer, lines, languages, conds=None):
        if not reply_opening.get():
            return native_prep(model, tokenizer, lines, languages, conds)
        conditions, applied = leading_breath_condition(upstream, conds, percent)
        if applied:
            trace = {"percent": percent, "text_sha256": sha256(lines[0].encode()).hexdigest(),
                     "monotonic": monotonic()}
            print("LEADING_BREATH " + json.dumps(trace), flush=True)
        return native_prep(model, tokenizer, lines, languages, conditions)

    upstream.FG.prep = prep
    upstream.Session.refresh = refresh


def attach_breath_timing(upstream, scale, *, leave_first_block=False):
    from fit_e2_breath_duration import compress_prefix, second_block_scale
    from training_suite.training.sophon_voice.latent_targets import leading_breath_condition

    if not upstream.EVTOK or not .60 <= scale <= 1:
        raise ValueError("breath timing requires native event tokens and a bounded scale")
    native_prep = upstream.FG.prep
    native_refresh = upstream.Session.refresh
    native_render = upstream.Render
    first_compile = ContextVar("opening_breath_render", default=None)
    scales = (1., second_block_scale(NATIVE_MEL_BLOCK_FRAMES, scale)) if leave_first_block else (scale, scale)

    class BreathRender(native_render):
        def __init__(self, core, language):
            super().__init__(core, language)
            self.blocks_seen = 0
            self.leading_breath = False
            self.left_first_token = False
            self.pre_step_cursor = None

        def after_mel(self, mel, final):
            index = self.blocks_seen
            self.blocks_seen += 1
            frames = mel.shape[-1]
            if self.leading_breath and index < OPENING_MEL_BLOCKS:
                # The original scheduler calls refresh before every frame. A transition
                # inhibits all remaining edits, including when a later refresh changes memory.
                if not self.left_first_token and not final and frames == NATIVE_MEL_BLOCK_FRAMES:
                    mel = compress_prefix(mel, frames, scales[index])
                print("BREATH_TIMING " + json.dumps({
                    "block": index, "cursor": self.pre_step_cursor, "final": final,
                    "frames": frames, "removed": frames - mel.shape[-1],
                    "monotonic": monotonic(),
                }), flush=True)
            return super().after_mel(mel, final)

    def refresh(session, core, slot, cursor=0):
        render = session.R
        render.pre_step_cursor = cursor
        if cursor != 0:
            render.left_first_token = True
        # The checkpoint shares breath's feature channel with gasp. Retain the
        # exact committed event spelling as well as verifying the compiled cue.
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

    upstream.Render = BreathRender
    upstream.Session.refresh = refresh
    upstream.FG.prep = prep


def attach_first_vocoder_trace(upstream, torch):
    native_batch = upstream.EN._hift_batch
    native_output = upstream.Render.after_wav

    def batch(vocoder, requests):
        openings = [(render, offset) for render, offset, _ in requests if render.off == 0]
        if not openings:
            return native_batch(vocoder, requests)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        wall = monotonic()
        start.record()
        outputs = native_batch(vocoder, requests)
        end.record()
        for render, offset in openings:
            render.opening_vocoder = (wall, start, end, render.mel_cum.shape[-1] - offset)
        return outputs

    def output(render, waveform, offset):
        samples = native_output(render, waveform, offset)
        trace = getattr(render, "opening_vocoder", None)
        if trace is not None and len(samples):
            render.opening_vocoder = None
            wall, start, end, frames = trace
            # The original PCM handoff copies device output to host on this stream.
            print("FIRST_VOCODER " + json.dumps({
                "entered": wall, "pcm_ready": monotonic(), "frames": frames,
                "samples": len(samples), "gpu_stream_ms": start.elapsed_time(end) if end.query() else None,
            }), flush=True)
        return samples

    upstream.EN._hift_batch = batch
    upstream.Render.after_wav = output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, default=9300)
    parser.add_argument("--compact-weights", action="store_true",
                        help="Use host token lookup and the verified native BF16 graph storage")
    parser.add_argument("--arm", choices=("stock", "stop-consensus", "breath-lead", "breath-local"), required=True)
    parser.add_argument("--leading-breath-percent", type=int)
    parser.add_argument("--breath-timing-fit", type=Path)
    parser.add_argument("--breath-timing-fit-sha256")
    parser.add_argument("--breath-timing-control", action="store_true")
    parser.add_argument("--breath-timing-second-block", action="store_true")
    parser.add_argument("--breath-level-fit", type=Path)
    parser.add_argument("--breath-level-fit-sha256")
    parser.add_argument("--breath-level-control", action="store_true")
    parser.add_argument("--breath-level-audit-dir", type=Path)
    parser.add_argument("--lexical-handoff-fit", type=Path)
    parser.add_argument("--lexical-handoff-fit-sha256")
    parser.add_argument("--segment-pacing-fit", type=Path)
    parser.add_argument("--segment-pacing-fit-sha256")
    parser.add_argument("--punctuation-advance-fit", type=Path)
    parser.add_argument("--punctuation-advance-fit-sha256")
    parser.add_argument("--punctuation-advance-strength", type=float, default=1.)
    parser.add_argument("--trace-native-schedule", type=Path)
    parser.add_argument("--trace-first-vocoder", action="store_true")
    args = parser.parse_args()
    if args.leading_breath_percent is not None and (
        args.arm != "stock" or not 0 < args.leading_breath_percent < 100
    ):
        parser.error("leading breath strength must be tested independently at 1 to 99 percent")
    if args.breath_timing_fit and (args.arm != "stock" or args.leading_breath_percent is not None
                                  or not args.breath_timing_fit_sha256):
        parser.error("breath timing requires its pinned fit and the original Talker settings")
    if not args.breath_timing_fit and (args.breath_timing_fit_sha256 or args.breath_timing_control
                                      or args.breath_timing_second_block):
        parser.error("breath timing comparisons require a fit")
    if args.breath_level_fit and (args.arm != "stock" or args.leading_breath_percent is not None
                                 or args.breath_timing_fit is not None or not args.breath_level_fit_sha256):
        parser.error("breath level requires its pinned fit and original Talker settings")
    if not args.breath_level_fit and (args.breath_level_fit_sha256 or args.breath_level_control):
        parser.error("breath level comparisons require a fit")
    if args.breath_level_audit_dir is not None and (not args.breath_level_fit or args.breath_level_control):
        parser.error("breath level audit packets require active attenuation")
    if bool(args.lexical_handoff_fit) != bool(args.lexical_handoff_fit_sha256) or (
        args.lexical_handoff_fit and (args.arm not in {"stock", "stop-consensus"} or args.leading_breath_percent is not None
                                      or args.breath_level_fit or args.breath_timing_fit)
    ):
        parser.error("the lexical handoff requires a pinned fit and a stock or stop-consensus arm")
    if bool(args.segment_pacing_fit) != bool(args.segment_pacing_fit_sha256) or (
        args.segment_pacing_fit and (args.arm != "stock" or args.leading_breath_percent is not None
                                     or args.breath_timing_fit or args.breath_level_fit or args.lexical_handoff_fit)
    ):
        parser.error("segment pacing requires a pinned fit and the original Talker settings")
    if (bool(args.punctuation_advance_fit) != bool(args.punctuation_advance_fit_sha256)
            or not 0. <= args.punctuation_advance_strength <= 1.
            or (args.punctuation_advance_fit and (args.arm != "stock" or args.segment_pacing_fit
                                                 or args.breath_level_fit or args.breath_timing_fit
                                                 or args.lexical_handoff_fit or args.leading_breath_percent is not None))):
        parser.error("punctuation advance uses a pinned fit at 0 to 1 strength on an isolated original Talker")
    upstream = args.upstream.resolve()
    for name, digest in SOURCE_SHA256.items():
        verify(upstream / name, digest)
    verify(args.model / "voices" / "chelsie.safetensors", VOICE_SHA256)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        raise RuntimeError("expected the exact broker-leased device")
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one CUDA device")
    memory_fraction = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < memory_fraction <= 1:
        raise ValueError("the Talker memory cap must fit the leased device")
    torch.manual_seed(620261206)
    torch.cuda.set_per_process_memory_fraction(memory_fraction)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model.resolve()), S220_SLOTS="1",
                      S220_NT="2", S220_AHEAD="1.5", S220_KVC_WARM="0", S220_AD_GRAPH="0",
                      S220_HIFT_GRAPH="0", S220_PREP_WARM="0", S_SPGAIN="3.0", S_EVGAIN="1",
                      T32_SPLIT="0" if args.punctuation_advance_fit else "1",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(upstream))
    if args.compact_weights:
        from host_talker_embeddings import keep_graph_weights_in_native_precision, use_host_embeddings

        spec = importlib.import_module("engine220").S
        use_host_embeddings(spec)
        keep_graph_weights_in_native_precision(spec, decoder=True)
    if args.arm == "stop-consensus":
        attach_stop_guard(importlib.import_module("engine220"), torch)
    elif args.arm in {"breath-lead", "breath-local"}:
        from stream_breath_lead import attach_breath_lead

        attach_breath_lead(importlib.import_module("engine220"), initial_segment=initial_segment,
                           local_conditioning=args.arm == "breath-local")
    elif args.leading_breath_percent is not None:
        attach_breath_strength(importlib.import_module("engine220"), args.leading_breath_percent)
    elif args.breath_timing_fit is not None:
        verify(args.breath_timing_fit, args.breath_timing_fit_sha256)
        info = json.loads(args.breath_timing_fit.read_bytes())
        attach_breath_timing(importlib.import_module("engine220"),
                             1. if args.breath_timing_control else info["selected_scale"],
                             leave_first_block=args.breath_timing_second_block)
    elif args.breath_level_fit is not None:
        from stream_breath_level import attach_breath_level

        verify(args.breath_level_fit, args.breath_level_fit_sha256)
        info = json.loads(args.breath_level_fit.read_bytes())
        if args.breath_level_audit_dir is not None:
            args.breath_level_audit_dir.mkdir(mode=0o700)
        attach_breath_level(importlib.import_module("engine220"),
                            0 if args.breath_level_control else info["selected_gain_db"],
                            initial_segment=initial_segment, audit_dir=args.breath_level_audit_dir)
    if args.lexical_handoff_fit is not None:
        from stream_talker_lexical_handoff import LEXICAL_TOKENS, attach_lexical_handoff

        verify(args.lexical_handoff_fit, args.lexical_handoff_fit_sha256)
        fit = json.loads(args.lexical_handoff_fit.read_bytes())
        if fit["voice_sha256"] != VOICE_SHA256 or fit["lexical_tokens"] != LEXICAL_TOKENS:
            raise ValueError("the lexical handoff fit uses a different voice or native lexical scope")
        verify(args.model / "talker220/model.safetensors", fit["base_talker_sha256"])
        weights = args.lexical_handoff_fit.with_name("handoff.safetensors")
        verify(weights, fit["adapter_sha256"])
        attach_lexical_handoff(importlib.import_module("engine220"), weights, initial_segment=initial_segment)
    if args.trace_native_schedule:
        from stream_talker_trace import attach_talker_trace

        args.trace_native_schedule.touch(mode=0o600, exist_ok=False)
        attach_talker_trace(importlib.import_module("engine220"), torch, args.trace_native_schedule)
    if args.trace_first_vocoder:
        attach_first_vocoder_trace(importlib.import_module("engine220"), torch)
    if args.punctuation_advance_fit:
        from tokenizers import Tokenizer
        from stream_punctuation_advance import attach_punctuation_advance

        verify(args.punctuation_advance_fit, args.punctuation_advance_fit_sha256)
        fit = json.loads(args.punctuation_advance_fit.read_bytes())
        if (fit["schema"] != "phosphor.talker.punctuation-advance.v1"
                or fit["native_source_revision"] != PUNCTUATION_SOURCE_REVISION or fit["voice_sha256"] != VOICE_SHA256):
            raise ValueError("the published punctuation fit uses a different schema, source revision or default voice")
        verify(args.model / "talker220/model.safetensors", fit["base_talker_sha256"])
        tokenizer_path = args.model / "talker220/tokenizer.json"
        verify(tokenizer_path, fit["tokenizer_sha256"])
        original = importlib.import_module("engine220")
        if fit["cue_token"] != original.S.P_ID:
            raise ValueError("the published model uses a different native event token")
        attach_punctuation_advance(original, fit, Tokenizer.from_file(str(tokenizer_path)), args.punctuation_advance_strength)
    worker = upstream / "talker220_server.py"
    sys.argv = [str(worker), "--port", str(args.port)]
    if args.segment_pacing_fit:
        from training_suite.sophon_pacing_worker import load_pacing_fit, run_worker

        run_worker(worker, load_pacing_fit(args.segment_pacing_fit, args.segment_pacing_fit_sha256))
    else:
        runpy.run_path(str(worker), run_name="__main__")


if __name__ == "__main__":
    main()
