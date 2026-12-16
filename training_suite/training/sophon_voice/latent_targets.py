"""Capture native-generated Talker latents and exercise the original decoder."""

from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import sys
import wave

from training_suite.sophon_speech import SAMPLE_RATE, validate_speech_text
from training_suite.training.sophon_voice.audit import sha256


def read_panel(path: Path, expected: str) -> list:
    if sha256(path) != expected:
        raise ValueError("native speech panel digest changed")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("native speech panel requires a nonempty ordered list")
    seen = set()
    for row in data:
        if not isinstance(row, list) or len(row) != 3 or not all(isinstance(item, str) for item in row):
            raise ValueError("native panel rows require an identifier, language, and tagged text")
        identifier, language, tagged_text = row
        if not re.fullmatch(r"[a-z0-9-]{1,80}", identifier) or identifier in seen or language not in {"en", "zh"}:
            raise ValueError("native panel has an invalid case identifier or unsupported language")
        validate_speech_text(tagged_text)
        seen.add(identifier)
    return data


def _wav(path: Path, pcm: bytes) -> None:
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        stream.writeframes(pcm)


def replay_latents(core, engine, language, frames, adapter_plans, decoder_batches, *,
                   condition=None, vocode=None, emitted_samples=None) -> bytes:
    """Route saved native frames through the released acoustic renderer modules."""
    import numpy as np
    import torch

    vocode = engine.EN._hift_batch if vocode is None else vocode
    with torch.no_grad():
        render = engine.Render(core, language)
        pending = []
        count = len(frames)
        for plan in adapter_plans:
            start, stop, _, _ = plan
            projected = engine.ad_batch(core, [frames[None, start:stop].float()])[0]
            render.ad_apply(projected, plan)
        offset_frames = 0
        for batch_size in decoder_batches:
            blocks = [render.take(True, count) for _ in range(batch_size)]
            if any(block is None for block in blocks):
                raise RuntimeError("saved native decoder schedule exceeds the feature chunks")
            requests = []
            for features, _ in blocks:
                conditioned = condition(features, offset_frames) if condition is not None else features
                requests.append((render.v2, conditioned))
                offset_frames += features.shape[-1]
            mels = engine.e2b_all(core.eb, requests)
            windows = [(render, *render.after_mel(mel, final)) for mel, (_, final) in zip(mels, blocks, strict=True)]
            audio = vocode(core.hift, windows)
            for waveform, (_, offset, _) in zip(audio, windows, strict=True):
                clipped = np.clip(render.after_wav(waveform, offset), -1, 1)
                pending.append((clipped * 32767).astype("<i2").tobytes())
                if emitted_samples is not None and clipped.size:
                    emitted_samples.append(clipped.size)
        if render.take(True, count) is not None:
            raise RuntimeError("saved native decoder schedule left feature chunks unused")
        return b"".join(pending)


def captured_cursor_rows(trace, encoded, emitted):
    """Validate clock and encoding for a fixed complete-text native capture."""
    if len(encoded) != 1 or not trace:
        raise ValueError("cursor capture requires a fixed native text sequence")
    ids = encoded[0]
    rows = [item[:5] for item in trace if item[5]]
    if not rows or len(rows) != emitted or [row[0] for row in rows] != list(range(emitted)):
        raise ValueError("cursor trace does not cover the exact emitted frame sequence")
    if any(row[2] != len(ids) or not 0 <= row[1] < len(ids) or row[3:] != rows[0][3:] for row in rows):
        raise ValueError("cursor, context offset, or register changed outside the fixed capture contract")
    if any(later[1] < earlier[1] for earlier, later in zip(rows, rows[1:])):
        raise ValueError("native emitted text cursor moved backward")
    return {"token_ids": ids, "text_context_length": rows[0][3], "register": rows[0][4],
            "pre_step_cursors": [row[1] for row in rows]}


def leading_breath_condition(engine, conditions, percent):
    """Scale the first compiled breath feature for a single native speech slot."""
    if not conditions or len(conditions) != 1 or not conditions[0]:
        return conditions, False
    options = conditions[0]
    ids = options.get("ids")
    if ids is None or not ids or ids[0] != engine.S.P_ID:
        return conditions, False
    channel = engine.MK.PT["[breath]"] - 1
    if not bool(options["evv"][0, channel]):
        return conditions, False
    if percent is None:
        return conditions, True
    # Preserve the compiler's original event mask for the native cursor.
    features = options["evv"].clone()
    features[0, channel] *= percent / 100
    return [{**options, "evv": features}], True


def delivery_condition_digest(condition):
    return hashlib.sha256(condition.detach().to(device="cpu").contiguous().numpy().tobytes()).hexdigest()


def delivery_panel_digest(conditions, seeds):
    records = [(key, delivery_condition_digest(value) if value is not None else None, seeds[key])
               for key, value in sorted(conditions.items())]
    return hashlib.sha256(json.dumps(records, separators=(",", ":")).encode()).hexdigest()


def capture_targets(*, upstream: Path, model_dir: Path, output: Path, panel: list, seed: int,
                    lease_gpu: str, memory_mib: int, identity: dict, max_audio_hours: float,
                    resume: bool = False, track_cursors: bool = False, track_text_memory: bool = False,
                    leading_breath_frames: int | None = None, leading_breath_percent: int | None = None,
                    delivery_condition=None, advance_controls=None, advance_lookahead: int | None = None,
                    independent_render_phase: bool = False, track_advance: bool = False,
                    restore_advance_phase: bool = False, advance_mode: str = "tilt", pause_fit=None, pause_tilts=None,
                    delivery_conditions=None, case_seeds=None, punctuation_fit=None,
                    punctuation_strength: float = 1.) -> dict:
    import torch
    from safetensors.torch import save_file

    if os.environ.get("CUDA_VISIBLE_DEVICES") != lease_gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("native latent capture requires exactly the leased CUDA device")
    if not 0 < memory_mib * 1024**2 <= torch.cuda.get_device_properties(0).total_memory:
        raise ValueError("native latent capture memory limit does not fit the leased device")
    torch.cuda.set_per_process_memory_fraction(memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory)
    torch.manual_seed(seed)
    os.environ.update(SOPHON_MODEL_DIR=str(model_dir), S220_SLOTS="1", S220_NT="2", S220_KVC_WARM="0",
                      S220_AD_GRAPH="0", S220_HIFT_GRAPH="0", S220_PREP_WARM="0", S220_AHEAD="0",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(upstream / "sophon_expressive"))
    engine = importlib.import_module("engine220")
    track_cursors = (track_cursors or track_text_memory or track_advance or delivery_condition is not None
                     or delivery_conditions is not None or advance_controls is not None or punctuation_fit is not None)
    if punctuation_fit is not None:
        from tokenizers import Tokenizer
        from .punctuation_advance import PunctuationAdvance

        tokenizer_path = model_dir / "talker220/tokenizer.json"
        if (sha256(tokenizer_path) != punctuation_fit["tokenizer_sha256"]
                or punctuation_fit["cue_token"] != engine.S.P_ID
                or punctuation_fit["voice_sha256"] != identity["voice_sha256"]):
            raise ValueError("Use the punctuation advance fit with its verified Talker tokenizer and voice")
        if advance_controls is not None and (punctuation_fit.get("kind") != "terminal_readiness_v1"
                                             or not punctuation_fit.get("qualifies_for_native_replay")
                                             or not restore_advance_phase or advance_lookahead is None
                                             or pause_fit is not None):
            raise ValueError("Joint native advance requires qualified terminal readiness and protected fractional progress")
        punctuation_tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if delivery_conditions is not None or case_seeds is not None:
        keys = {row[0] for row in panel}
        if (delivery_condition is not None or delivery_conditions is None or case_seeds is None
                or set(delivery_conditions) != keys or set(case_seeds) != keys
                or any(type(value) is not int or not 0 <= value < 2**63 for value in case_seeds.values())):
            raise ValueError("Per-utterance conditioning requires a complete seeded panel")
        if any(value is not None and (value.shape != (engine.S.d,) or value.dtype != torch.float32
                                      or not torch.isfinite(value).all())
               for value in delivery_conditions.values()):
            raise ValueError("Each delivery condition must use the native float32 geometry")
        if identity.get("delivery_panel_sha256") != delivery_panel_digest(delivery_conditions, case_seeds):
            raise ValueError("The per-utterance conditioning or seeds changed")
    if advance_lookahead is not None and advance_lookahead != engine.S.LA:
        raise ValueError("advance ending protection requires the native lookahead")
    if restore_advance_phase and advance_lookahead is None:
        raise ValueError("fractional restoration requires native ending protection")
    if advance_mode not in ("tilt", "transport") or (advance_mode == "transport"
            and (advance_controls is None or not restore_advance_phase or pause_fit is not None)):
        raise ValueError("Transport requires protected native advance controls")
    if (pause_fit is None) != (pause_tilts is None) or (pause_fit is not None and
                                                       (advance_controls is None or advance_lookahead is None)):
        raise ValueError("pause advance requires a pinned classifier, tilts and native ending protection")
    if advance_controls is not None:
        from .advance import MAX_TILT, controls_digest, terminal_advance_scale, tilt_logits, transport_logits

        control_logits = transport_logits if advance_mode == "transport" else tilt_logits

        if (set(advance_controls) != {row[0] for row in panel}
                or any(value.shape != (engine.S.d + 1,) or not torch.isfinite(value).all()
                       for value in advance_controls.values())
                or identity.get("advance_controls_sha256") != controls_digest(advance_controls)):
            raise ValueError("native advance capture requires pinned finite controls for the full panel")
        # The graph reads the same device storage after each case updates it.
        active_advance = torch.zeros(engine.S.d + 1, dtype=torch.float32, device="cuda")
    if pause_fit is not None:
        from tokenizers import Tokenizer
        from .pause_advance import PreviousFramePauseGate, pause_tilts_digest, scale_pause_progress

        tokenizer_path = model_dir / "talker220/tokenizer.json"
        if (sha256(tokenizer_path) != pause_fit["tokenizer_sha256"]
                or set(pause_tilts) != set(advance_controls)
                or any(not -MAX_TILT <= value <= MAX_TILT for value in pause_tilts.values())
                or identity.get("pause_response", "tilt") not in ("tilt", "progress")
                or identity.get("pause_tilts_sha256") != pause_tilts_digest(pause_tilts)):
            raise ValueError("native pause advance requires the verified tokenizer and bounded per-case tilts")
        pause_tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if delivery_condition is not None:
        delivery_condition = delivery_condition.detach().to(device="cpu", dtype=torch.float32).contiguous()
        actual_digest = delivery_condition_digest(delivery_condition)
        if (delivery_condition.shape != (engine.S.d,) or not torch.isfinite(delivery_condition).all()
                or identity.get("delivery_condition_sha256") != actual_digest):
            raise ValueError("native delivery capture needs a pinned finite condition vector")
        delivery_condition = delivery_condition.to(device="cuda")
    compare_breath = leading_breath_frames is not None or leading_breath_percent is not None
    if compare_breath and not (track_cursors and engine.EVTOK):
        raise ValueError("the leading breath comparison requires native event tokens and cursors")
    if leading_breath_frames is not None and (
        leading_breath_percent is not None or not 0 < leading_breath_frames < engine.EVCAP_AT
    ):
        raise ValueError("the dwell limit must be lower than stock and tested independently of conditioning strength")
    if leading_breath_percent is not None and not 0 < leading_breath_percent < 100:
        raise ValueError("leading breath strength must be between 1 and 99 percent")
    original_render = engine.Render
    original_e2b = engine.e2b_all
    original_prep = engine.FG.prep
    original_refresh = engine.Session.refresh

    class MeasuredRender(original_render):
        def __init__(self, *args):
            super().__init__(*args)
            self.adapter_plans = []
            self.v2.capture_batches = []

        def ad_apply(self, features, plan):
            self.adapter_plans.append(plan)
            return super().ad_apply(features, plan)

    def measured_e2b(backend, requests):
        stream = requests[0][0]
        if not all(item[0] is stream for item in requests):
            raise RuntimeError("native target capture requires one isolated stream")
        stream.capture_batches.append(len(requests))
        return original_e2b(backend, requests)

    engine.Render = MeasuredRender
    engine.e2b_all = measured_e2b
    output.mkdir(mode=0o700, exist_ok=resume)
    contract = {**identity, "seed": seed, "decoder_steps": 2, "sample_rate_hz": SAMPLE_RATE,
                "capture_code_sha256": sha256(Path(__file__)),
                "dtype": "native_stream_frames", "scope": "Native-generated latent and waveform pairs"}
    if track_cursors:
        contract["cursors"] = "pre_step_native_cursor_for_each_emitted_frame"
        contract["waveform_seed"] = ("pinned_per_utterance" if case_seeds is not None
                                     else "run_seed_plus_zero_based_panel_index")
    if advance_lookahead is not None:
        contract["terminal_lookahead"] = advance_lookahead
    if independent_render_phase:
        contract["independent_render_phase"] = True
    if restore_advance_phase:
        contract["restore_advance_phase"] = True
    if advance_mode != "tilt":
        contract["advance_mode"] = advance_mode
    if track_advance:
        contract["advance_trace"] = "position,cursor,progress,stall,next_cursor,next_progress,next_stall,stop_logit"
    if track_text_memory:
        contract["text_memory"] = "native_text_memory_and_optional_global_condition_before_frame_generation"
    if punctuation_fit is not None:
        contract["punctuation_strength"] = punctuation_strength
        if punctuation_fit.get("kind") == "terminal_readiness_v1":
            from . import terminal_readiness
            if not punctuation_fit.get("qualifies_for_native_replay"):
                raise ValueError("Readiness must pass speaker-disjoint timing before native evaluation")
            contract["terminal_readiness_sha256"] = sha256(Path(terminal_readiness.__file__))
    if leading_breath_frames is not None:
        contract["leading_breath_frames"] = leading_breath_frames
    if leading_breath_percent is not None:
        contract["leading_breath_percent"] = leading_breath_percent
    pinned = output / "source.json"
    if resume:
        if json.loads(pinned.read_text()) != contract:
            raise ValueError("native capture resume source or seed changed")
    else:
        pinned.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    rows = []
    total_seconds = 0.
    core = engine.Core()
    advance_hook = None
    pause_gate = None
    punctuation_gate = None
    if punctuation_fit is not None:
        gate_type = (terminal_readiness.TerminalReadiness
                     if punctuation_fit.get("kind") == "terminal_readiness_v1" else PunctuationAdvance)
        punctuation_gate = gate_type(core.eng, punctuation_fit, punctuation_tokenizer,
                                     engine.S.P_ID, punctuation_strength)
        if advance_controls is None:
            advance_hook = core.m.adv.register_forward_hook(punctuation_gate)
    if pause_fit is not None:
        pause_gate = PreviousFramePauseGate(core.eng, pause_fit, pause_tokenizer)
        scale_pause = identity.get("pause_response") == "progress"
        active_pause_tilt = torch.zeros((), dtype=torch.float32, device="cuda")
        pause_steps = torch.arange(engine.S.NADV, dtype=torch.float32, device="cuda")
        applied_pause = torch.zeros_like(core.eng.cur, dtype=torch.bool)
    if advance_controls is not None:
        if restore_advance_phase:
            from .advance import expected_advance, terminal_fractional_progress

            carried = torch.zeros_like(core.eng.cf)
            prior_prediction = torch.zeros_like(core.eng.cf)

        def apply_advance(_module, inputs, output):
            scale = (terminal_advance_scale(core.eng.cur, core.eng.n, advance_lookahead)
                     if advance_lookahead is not None else 1.)
            controlled = control_logits(inputs[0], output, active_advance, scale=scale)
            if pause_gate is not None:
                permit = pause_gate()
                shift = permit.float() * scale * active_pause_tilt
                controlled = (scale_pause_progress(controlled, shift) if scale_pause else
                              controlled + shift[:, None] * pause_steps)
                applied_pause.copy_(shift != 0)
            if restore_advance_phase:
                progress = core.eng.cf
                # A native stall-forced advance replaces fractional progress with an integer.
                continuous = (core.eng.first == 0) & ((progress - prior_prediction).abs() < 1e-4)
                offset = torch.where(continuous, carried, 0.)
                updated = terminal_fractional_progress(progress, core.eng.cur, offset, scale)
                native_advance, controlled_advance = expected_advance(output), expected_advance(controlled)
                progress.copy_(updated)
                carried.copy_(torch.where(scale > 0, offset + controlled_advance - native_advance, 0.))
            if punctuation_gate is not None:
                controlled = punctuation_gate(_module, inputs, controlled)
            if restore_advance_phase:
                final_advance = expected_advance(controlled) if punctuation_gate is not None else controlled_advance
                prior_prediction.copy_(updated + final_advance)
            return controlled

        advance_hook = core.m.adv.register_forward_hook(apply_advance)
    trace, advance_trace, pause_trace, punctuation_trace, encoded, text_state = [], [], [], [], [], []
    stop_hook = None
    if track_advance:
        stop_logit = torch.empty(1, dtype=torch.float32, device="cuda")

        def capture_stop(_module, _inputs, output):
            stop_logit.copy_(output[:, 0])

        stop_hook = core.m.stop.register_forward_hook(capture_stop)
    leading_breath = False
    literal_breath = False
    if track_cursors:
        original_step = core.eng.step

        def measured_step():
            state = core.eng
            before = torch.stack((state.pos, state.cur, state.n, state.off, state.reg), dim=1)
            if track_advance:
                prior_advance = torch.stack((state.pos, state.cur, state.cf, state.stall), dim=1)
            original_step()
            trace.append(torch.cat((before, (~state.done).long()[:, None]), dim=1)[0])
            if pause_gate is not None:
                pause_trace.append(torch.stack((pause_gate.last_gate & ~state.done, applied_pause & ~state.done), dim=1)[0])
            if punctuation_gate is not None:
                punctuation_trace.append((punctuation_gate.applied & ~state.done).clone())
            if track_advance:
                after_advance = torch.stack((state.cur, state.cf, state.stall, stop_logit), dim=1)
                advance_trace.append(torch.cat((prior_advance, after_advance), dim=1)[0])

        def measured_prep(model, tokenizer, texts, langs, conds=None):
            nonlocal leading_breath
            if literal_breath:
                conds, leading_breath = leading_breath_condition(engine, conds, leading_breath_percent)
            result = original_prep(model, tokenizer, texts, langs, conds)
            if delivery_condition is not None:
                result = [(memory, count, offset, delivery_condition if condition is None
                           else condition + delivery_condition) for memory, count, offset, condition in result]
            for index, text in enumerate(texts):
                options = (conds or [None] * len(texts))[index] or {}
                ids = options.get("ids")
                tokens = list(ids) if ids is not None else tokenizer(text, add_special_tokens=False).input_ids + [core.IM]
                encoded.append(tokens)
                if pause_gate is not None:
                    pause_gate.load_tokens(tokens)
                if punctuation_gate is not None:
                    punctuation_gate.load_tokens(tokens)
            if track_text_memory:
                text_state.extend(result)
            return result

        core.eng.step = measured_step
        engine.FG.prep = measured_prep
    if leading_breath_frames is not None:
        def refresh_with_breath_limit(session, active_core, slot, cursor=0):
            loaded = session.loaded
            original_refresh(session, active_core, slot, cursor)
            if session.loaded != loaded and leading_breath:
                active_core.eng.slim[slot, 0] = leading_breath_frames

        engine.Session.refresh = refresh_with_breath_limit
    (output / "ready.json").write_text(json.dumps({"gpu": lease_gpu, "memory_mib": memory_mib}) + "\n")
    try:
        for index, (identifier, language, text) in enumerate(panel):
            manifest = output / f"{identifier}.json"
            latent = output / f"{identifier}.safetensors"
            wav = output / f"{identifier}.wav"
            replay = output / f"{identifier}-replay.wav"
            if manifest.is_file() and resume:
                row = json.loads(manifest.read_text())
                if any(sha256(path) != row[key] for path, key in (
                        (latent, "latent_sha256"), (wav, "waveform_sha256"), (replay, "replay_sha256"))):
                    raise ValueError(f"native latent resume artifact changed for {identifier}")
                rows.append(row)
                total_seconds += row["audio_seconds"]
                continue
            if total_seconds >= max_audio_hours * 3600:
                break
            pcm = bytearray()
            trace.clear()
            advance_trace.clear()
            pause_trace.clear()
            punctuation_trace.clear()
            encoded.clear()
            text_state.clear()
            leading_breath = False
            literal_breath = compare_breath and text.lstrip().startswith("[breath]")
            if track_cursors:
                torch.manual_seed(case_seeds[identifier] if case_seeds is not None else seed + index)
            if delivery_conditions is not None:
                case_condition = delivery_conditions[identifier]
                delivery_condition = case_condition.to("cuda") if case_condition is not None else None
            if independent_render_phase:
                # Isolate native packet scheduling from the length of the prior case.
                core._tick = 0
            if advance_controls is not None:
                active_advance.copy_(advance_controls[identifier])
            if pause_gate is not None:
                active_pause_tilt.fill_(pause_tilts[identifier])
            session = engine.Session(core, language, None, pcm.extend)
            session.add_text(text)
            session.finish()
            core.submit(session)
            if not session.done_ev.wait(timeout=70):
                session.cancel()
                raise TimeoutError(f"native Talker case timed out: {identifier}")
            if not pcm or not session.frames or any(flag in session.stats for flag in ("error", "truncated")):
                raise RuntimeError(f"native Talker did not finish {identifier}: {session.stats}")
            if total_seconds + len(pcm) / (2 * SAMPLE_RATE) > max_audio_hours * 3600:
                break
            frames = torch.stack(session.frames)
            adapter_plans = session.R.adapter_plans
            decoder_batches = session.R.v2.capture_batches
            replay_pcm = replay_latents(core, engine, language, frames, adapter_plans, decoder_batches)
            if not replay_pcm or len(replay_pcm) % 2:
                raise RuntimeError(f"native latent replay produced invalid PCM for {identifier}")
            tensors = {"frames": frames.cpu().contiguous()}
            if track_text_memory:
                if len(text_state) != 1:
                    raise ValueError("text memory capture requires one complete-text preparation")
                memory, count, context, condition = text_state[0]
                if count != len(encoded[0]) or memory.shape != (context + count, core.m.bos.numel()):
                    raise ValueError("prepared text memory differs from the captured token geometry")
                tensors["text_memory"] = memory.cpu().contiguous()
                if condition is not None:
                    tensors["text_condition"] = condition.cpu().contiguous()
            save_file(tensors, str(latent))
            _wav(wav, pcm)
            _wav(replay, replay_pcm)
            row = {"id": identifier, "language": language, "tagged_text": text,
                   "text_sha256": hashlib.sha256(text.encode()).hexdigest(), "latent_shape": list(frames.shape),
                   "latent_sha256": sha256(latent), "waveform_sha256": sha256(wav), "replay_sha256": sha256(replay),
                   "native_stats": session.stats, "audio_seconds": len(pcm) / (2 * SAMPLE_RATE),
                   "native_adapter_plans": adapter_plans, "native_decoder_batches": decoder_batches,
                   "native_replay_exact": bytes(pcm) == replay_pcm, "replay_samples": len(replay_pcm) // 2}
            if track_cursors:
                step_trace = torch.stack(trace).cpu().tolist() if trace else []
                row["text_alignment"] = captured_cursor_rows(step_trace, encoded, len(frames))
            if track_advance:
                row["advance_dynamics"] = torch.stack(advance_trace).cpu().tolist()
            if pause_gate is not None:
                events = torch.stack(pause_trace).cpu().tolist()
                row["pause_detected_frames"] = [n for n, (seen, _) in enumerate(events) if seen]
                row["pause_applied_frames"] = [n for n, (_, applied) in enumerate(events) if applied]
            if punctuation_gate is not None:
                active = torch.cat(punctuation_trace).cpu().tolist()
                row["punctuation_advance_frames"] = [frame for frame, applied in enumerate(active) if applied]
            if leading_breath_frames is not None:
                row["leading_breath_limit_applied"] = leading_breath
            if leading_breath_percent is not None:
                row["leading_breath_strength_applied"] = leading_breath
            temporary = manifest.with_suffix(".json.partial")
            temporary.write_text(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
            temporary.replace(manifest)
            total_seconds += row["audio_seconds"]
            rows.append(row)
    finally:
        with core.cv:
            core.stop = True
            core.cv.notify_all()
        core.th.join(timeout=3)
        if advance_hook is not None:
            advance_hook.remove()
        if stop_hook is not None:
            stop_hook.remove()
        engine.Render = original_render
        engine.e2b_all = original_e2b
        engine.FG.prep = original_prep
        if leading_breath_frames is not None:
            engine.Session.refresh = original_refresh
    summary = {"planned": len(panel), "completed": len(rows), "audio_seconds": total_seconds,
               "replay_exact": sum(row["native_replay_exact"] for row in rows), "rows": rows}
    temporary = output / "summary.json.partial"
    temporary.write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output / "summary.json")
    return summary
