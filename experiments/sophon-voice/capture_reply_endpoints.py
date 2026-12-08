"""Compare the original Talker endpoint with the native stop-head guard."""

import argparse
import importlib
from itertools import groupby
import json
import os
from pathlib import Path
import sys

import torch

from fit_shared_talker import verify_capture_model
from hift_reference_oracle import HOP, SAMPLE_RATE, sha256, verify
from stream_stop_guard import STRONG_STOP, attach_stop_guard
from training_suite.training.sophon_voice.audit import _verified_sources
from training_suite.training.sophon_voice.latent_targets import _wav, read_panel


def mel_frames(talker_frames):
    # The pinned adapter emits eight mel frames per Talker step. Its cadence
    # mask drops each 26th pair before the original E2 stream sees it.
    return talker_frames * 8 - (talker_frames * 4 // 26) * 2


def cursor_segments(steps, tokens):
    frames = [step for step in steps if step["emitted"]]
    if [step["frame"] for step in frames] != list(range(len(frames))):
        raise ValueError("the cursor trace does not cover the emitted Talker clock")
    segments = []
    for position, group in groupby(frames, key=lambda step: step["cursor"]):
        active = list(group)
        start = active[0]["frame"]
        stop = start + len(active)
        segments.append({"cursor": position, "token": tokens[position],
                         "talker_frames": len(active), "start_mel_frame": mel_frames(start),
                         "stop_mel_frame": mel_frames(stop),
                         "strong_stop_votes": sum(step["stop_logit"] >= STRONG_STOP for step in active)})
    return segments


def render(core, engine, arm, language, text):
    pcm, steps = bytearray(), []
    session = engine.Session(core, language, None, pcm.extend)
    session.stop_guard_enabled = arm == "stop-consensus"
    session.endpoint_steps = steps
    session.add_text(text)
    session.finish()
    core.submit(session)
    if not session.done_ev.wait(timeout=40):
        session.cancel()
        raise TimeoutError("the native Talker did not finish the endpoint fixture")
    if not pcm or session.stats.get("error") or session.stats.get("truncated"):
        raise RuntimeError(f"invalid endpoint capture: {session.stats}")
    waveform_samples = len(pcm) // 2
    frames = len(session.frames)
    tokens = session.stop_guard_tokens
    segments = cursor_segments(steps, tokens)
    if sum(segment["talker_frames"] for segment in segments) != frames or waveform_samples != HOP * mel_frames(frames):
        raise ValueError("the source cursor and saved PCM clocks differ")
    return pcm, {"applied": getattr(session, "stop_guard_applied", False),
                 "waveform_samples": waveform_samples, "waveform_seconds": waveform_samples / SAMPLE_RATE,
                 "emitted_frames": frames, "token_text": tokens, "eligible_suffix": session.stop_guard_suffix,
                 "segments": segments, "steps": steps}


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("endpoint capture requires the exact broker-scoped CUDA device")
    fraction = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < fraction <= 1:
        raise ValueError("allocator cap must fit the leased device")
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    verify(args.audit, args.audit_sha256)
    audit = json.loads(args.audit.read_bytes())
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("the live Talker source differs from the frozen audit")
    verify_capture_model(args.model, audit, args.overlay_sha256)
    panel = read_panel(args.panel, args.panel_sha256)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model.resolve()), S220_SLOTS="1", S220_NT="2", S220_AHEAD="0",
                      S220_KVC_WARM="0", S220_AD_GRAPH="0", S220_HIFT_GRAPH="0", S220_PREP_WARM="0",
                      S220_EVTOK="1", S220_EVCAP_AT="20", S220_EVCAP_NEXT="20", S220_EVCAP_END="10",
                      S_SPGAIN="3.0", S_EVGAIN="1", E2V2_OUT_GAIN=".5", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine = importlib.import_module("engine220")

    def trace_step(session, row):
        session.endpoint_steps.append(row)

    attach_stop_guard(engine, torch, trace_step=trace_step)
    core = engine.Core()
    args.out.mkdir(mode=0o700)
    (args.out / "ready.json").write_text(json.dumps({"gpu": args.gpu, "voice_sha256": audit["conditioning"]["sha256"],
                                                   "overlay_sha256": args.overlay_sha256}) + "\n")
    try:
        with (args.out / "trace.jsonl").open("x", buffering=1) as output:
            arms = ("stock", "stop-consensus")
            for index, (name, language, text) in enumerate(panel):
                for arm in arms if index % 2 == 0 else reversed(arms):
                    if args.overlay_sha256 is not None:
                        torch.manual_seed(args.seed + index)
                    pcm, row = render(core, engine, arm, language, text)
                    path = args.out / f"{name}-{arm}.wav"
                    _wav(path, pcm)
                    row.update(case=name, language=language, arm=arm, text=text,
                               wav_sha256=sha256(path), panel_sha256=args.panel_sha256, overlay_sha256=args.overlay_sha256)
                    output.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                print(name, flush=True)
    finally:
        with core.cv:
            core.stop = True
            core.cv.notify_all()
        core.th.join(timeout=3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "upstream", "model", "panel", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("audit-sha256", "panel-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", required=True, type=int)
    parser.add_argument("--overlay-sha256")
    parser.add_argument("--seed", type=int, default=620261206)
    run(parser.parse_args())
