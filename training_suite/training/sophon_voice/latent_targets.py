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


def replay_latents(core, engine, language, frames, adapter_plans, decoder_batches) -> bytes:
    """Route saved native frames through the released acoustic renderer modules."""
    import numpy as np
    import torch

    with torch.no_grad():
        render = engine.Render(core, language)
        pending = []
        count = len(frames)
        for plan in adapter_plans:
            start, stop, _, _ = plan
            projected = engine.ad_batch(core, [frames[None, start:stop].float()])[0]
            render.ad_apply(projected, plan)
        for batch_size in decoder_batches:
            blocks = [render.take(True, count) for _ in range(batch_size)]
            if any(block is None for block in blocks):
                raise RuntimeError("saved native decoder schedule exceeds the feature chunks")
            mels = engine.e2b_all(core.eb, [(render.v2, features) for features, _ in blocks])
            windows = [(render, *render.after_mel(mel, final)) for mel, (_, final) in zip(mels, blocks, strict=True)]
            audio = engine.EN._hift_batch(core.hift, windows)
            for waveform, (_, offset, _) in zip(audio, windows, strict=True):
                clipped = np.clip(render.after_wav(waveform, offset), -1, 1)
                pending.append((clipped * 32767).astype("<i2").tobytes())
        if render.take(True, count) is not None:
            raise RuntimeError("saved native decoder schedule left feature chunks unused")
        return b"".join(pending)


def capture_targets(*, upstream: Path, model_dir: Path, output: Path, panel: list, seed: int,
                    lease_gpu: str, memory_mib: int, identity: dict, max_audio_hours: float,
                    resume: bool = False) -> dict:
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
    original_render = engine.Render
    original_e2b = engine.e2b_all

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
    pinned = output / "source.json"
    if resume:
        if json.loads(pinned.read_text()) != contract:
            raise ValueError("native capture resume source or seed changed")
    else:
        pinned.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    rows = []
    total_seconds = 0.
    core = engine.Core()
    (output / "ready.json").write_text(json.dumps({"gpu": lease_gpu, "memory_mib": memory_mib}) + "\n")
    try:
        for identifier, language, text in panel:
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
            save_file({"frames": frames.cpu().contiguous()}, str(latent))
            _wav(wav, pcm)
            _wav(replay, replay_pcm)
            row = {"id": identifier, "language": language, "tagged_text": text,
                   "text_sha256": hashlib.sha256(text.encode()).hexdigest(), "latent_shape": list(frames.shape),
                   "latent_sha256": sha256(latent), "waveform_sha256": sha256(wav), "replay_sha256": sha256(replay),
                   "native_stats": session.stats, "audio_seconds": len(pcm) / (2 * SAMPLE_RATE),
                   "native_adapter_plans": adapter_plans, "native_decoder_batches": decoder_batches,
                   "native_replay_exact": bytes(pcm) == replay_pcm, "replay_samples": len(replay_pcm) // 2}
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
        engine.Render = original_render
        engine.e2b_all = original_e2b
    summary = {"planned": len(panel), "completed": len(rows), "audio_seconds": total_seconds,
               "replay_exact": sum(row["native_replay_exact"] for row in rows), "rows": rows}
    temporary = output / "summary.json.partial"
    temporary.write_text(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output / "summary.json")
    return summary
