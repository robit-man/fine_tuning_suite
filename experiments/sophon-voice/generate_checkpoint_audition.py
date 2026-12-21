"""Generate fresh audible speech through the original Talker and sealed native HiFT checkpoint."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time
import wave

# Use the audited native environment first; the suite supplies its web/validation dependencies.
REPO = Path(__file__).resolve().parents[2]
sys.path.append(str(REPO / ".venv-test/lib/python3.12/site-packages"))

from training_suite.observatory.audition import atomic, digest


def generate(folder: Path, gpu: str, memory_mib: int):
    (folder / "native.pid").write_text(str(os.getpid()))
    import torch
    from safetensors.torch import load_file
    from training_suite.sophon_affect import AffectProfile, install_renderer, split_affect
    from training_suite.sophon_causal_drain import fence_terminal_drains
    from training_suite.sophon_speech import validate_speech_text
    from training_suite.sophon_voice_profiles import _session_class
    from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
    from training_suite.training.sophon_voice.native_hift_context import NativeHiFTContextCorrection, NativeHiFTContextInput
    from fit_opening_codes import reserve_device

    request = json.loads((folder / "request.json").read_text())
    checkpoint = request["checkpoint"]
    text = request["text"]
    validate_speech_text(text)
    cue, spoken = split_affect(text)
    model, audit_path, weights = (Path(checkpoint[k]) for k in ("model", "audit", "checkpoint"))
    if digest(audit_path) != checkpoint["audit_sha256"] or digest(weights) != checkpoint["id"]:
        raise ValueError("Pinned audition model or checkpoint changed")
    audit = json.loads(audit_path.read_text())
    upstream = Path(os.environ.get("FTS_SOPHON_SOURCE", str(REPO / "runs/sophon-omni-native/intake/sophon")))
    if _verified_sources(upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("Original Talker source changed")
    verify_speech_assets(model, audit)
    profile = None
    if cue is not None:
        affect = model / "affect-controls.json"
        if digest(affect) != checkpoint["affect_sha256"]:
            raise ValueError("Pinned affect controls changed")
        profile = AffectProfile.load(affect)
    reserve_device(gpu, memory_mib)
    os.environ.update(SOPHON_MODEL_DIR=str(model), S220_SLOTS="1", S220_NT="2", S220_KVC_WARM="0",
                      S220_AD_GRAPH="0", S220_HIFT_GRAPH="0", S220_PREP_WARM="0", S220_AHEAD="0",
                      E2V2_KVC="1", S220_E2B_ALL="1", E2V2_CFG="0", E2V2_OUT_GAIN="0.5",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path[:0] = [str(upstream / "sophon_expressive"), str(upstream)]
    import engine220 as engine

    torch.manual_seed(20261217)
    core = engine.Core()
    stock_take = fence_terminal_drains(engine)
    restore_affect = install_renderer(engine, profile) if profile is not None else None
    strength = request["strength"]
    if strength not in checkpoint["strengths"]:
        raise ValueError("Correction strength is outside the registered fit")
    if (core.hift.f0_predictor.condnet[0].causal_padding != checkpoint["geometry"]["pitch_right_frames"]
            or core.hift.conv_pre_look_right != checkpoint["geometry"]["conv_right_frames"]):
        raise ValueError("Audition native decoder geometry differs from the fit")
    calls = 0
    def observed(_module, _args, _output):
        nonlocal calls
        calls += 1
    handle = None
    if strength:
        learned = NativeHiFTContextCorrection(**checkpoint["architecture"]).cuda().eval().requires_grad_(False)
        learned.load_state_dict(load_file(weights, device="cuda"), strict=True)
        handle = learned.register_forward_hook(observed)
        core.hift.conv_pre = NativeHiFTContextInput(core.hift.conv_pre, learned, strength).eval()
    atomic(folder / "ready.json", {"gpu": gpu, "pid": os.getpid(), "strength": strength, "checkpoint_sha256": checkpoint["id"]})
    pcm = bytearray()
    try:
        torch.manual_seed(request["seed"])
        language = request["language"]
        session_type = _session_class(engine.Session, {}, affect_profile=profile)
        voice = None if cue is None else f"brand_{language}\x1f{cue.style}\x1f{cue.grade}"
        session = session_type(core, language, voice, pcm.extend)
        session.add_text(spoken)
        session.finish()
        started = time.perf_counter()
        core.submit(session)
        if not session.done_ev.wait(timeout=150):
            session.cancel()
            raise TimeoutError("Original Talker did not finish the requested sample")
        if not pcm or len(pcm) % 2 or session.cancelled or not session.frames or any(k in session.stats for k in ("error", "truncated")):
            raise RuntimeError(f"Original Talker returned incomplete PCM: {session.stats}")
        if strength and calls == 0:
            raise RuntimeError("No actual invocation of the selected native correction")
        target = folder / "sample.wav"
        with wave.open(str(target), "wb") as audio:
            audio.setparams((1, 2, 24000, 0, "NONE", "not compressed"))
            audio.writeframes(pcm)
        atomic(folder / "receipt.json", {"checkpoint_sha256": checkpoint["id"], "audit_sha256": checkpoint["audit_sha256"],
               "voice_sha256": audit["conditioning"]["sha256"], "upstream_revision": audit["source_revision"],
               "affect_sha256": checkpoint["affect_sha256"] if cue is not None else None,
               "seed": request["seed"], "text": text, "strength": strength, "correction_calls": calls,
               "samples": len(pcm) // 2, "sample_rate_hz": 24000, "audio_sha256": digest(target),
               "generation_seconds": time.perf_counter() - started, "peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
               "path": "Original Talker session, eager native HiFT convolution with selected trained correction; original PCM"})
    finally:
        if handle is not None:
            handle.remove()
        with core.cv:
            core.stop = True
            core.cv.notify_all()
        core.th.join(timeout=5)
        engine.Render.take = stock_take
        if restore_affect is not None:
            restore_affect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("gpu")
    parser.add_argument("memory_mib", type=int)
    args = parser.parse_args()
    generate(args.folder, args.gpu, args.memory_mib)
