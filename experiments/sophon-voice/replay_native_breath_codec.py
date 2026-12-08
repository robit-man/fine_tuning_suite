"""Compare hard speech codes and continuous conditioning on native breath transitions."""

import argparse
from collections import Counter
import importlib
from math import pi
import os
from pathlib import Path
import sys

from safetensors.torch import load_file, save_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from fit_shared_talker import verify_capture_model
from replay_native_lexical_conditioning import MEL_ROWS_PER_TALKER_FRAME, NativeCodecTrace
from replay_saved_talker_frames import prime_renderer, render
from training_suite.training.sophon_voice.audit import _verified_sources
from training_suite.training.sophon_voice.latent_targets import _wav


STOCK = "stock"
RESET = "reset-after-short-breath"
CODE_ONLY = "-code-only"
LOCAL_WINDOWS = ("breath-window", "lexical-window")
TAPER_ROWS = 4


def transition_gain(frames, start, stop, device):
    stride = MEL_ROWS_PER_TALKER_FRAME
    if not 0 <= start < stop <= frames:
        raise ValueError("residual window must fit the native utterance clock")
    gain = torch.ones(stride * frames, device=device)
    first, end = stride * start, stride * stop
    distance = torch.arange(end - first, 0, -1, device=device)
    if first:
        distance = torch.minimum(distance, torch.arange(1, end - first + 1, device=device))
    gain[first:end] = torch.cos(distance.float().clamp(max=TAPER_ROWS) * (pi / (2 * TAPER_ROWS))).square()
    return gain


def load_inputs(args):
    frames = read_pinned(args.frames / "manifest.json", args.frames_sha256)
    audio = read_pinned(args.audio / "manifest.json", args.audio_sha256)
    reset = read_pinned(args.reset / "manifest.json", args.reset_sha256)
    audit = read_pinned(args.audit, args.audit_sha256)
    panel = read_pinned(args.panel, frames["panel_sha256"])["cases"]
    if (frames["audit_sha256"] != args.audit_sha256 or frames["source_revision"] != audit["source_revision"]
            or frames["voice_sha256"] != audit["conditioning"]["sha256"]
            or audio["frame_manifest_sha256"] != args.frames_sha256 or audio["panel_sha256"] != frames["panel_sha256"]
            or reset["audio_sha256"] != args.audio_sha256 or reset["frames_sha256"] != args.frames_sha256
            or _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]):
        raise ValueError("speech archives, frames, and original model must have the same pinned lineage")
    verify_capture_model(args.model, audit, None)
    reference = {row["id"]: row for row in reset["rows"]}
    ids = [case["id"] for case in panel]
    if (len(set(ids)) != len(ids) or ids != list(reference) or ids != [row["id"] for row in audio["rows"]]
            or set(ids) != set(frames["rows"]) or frames["cases"] != len(ids)):
        raise ValueError("all native and readout archives must contain the exact registered cases")
    return panel, frames, reference, reset["duration"]


def load_frames(directory, receipts, identifier):
    record = receipts[identifier][STOCK]
    path = directory / record["file"]
    if digest(path) != record["sha256"]:
        raise ValueError(f"original Talker frames changed for {identifier}")
    frames = load_file(path, device="cuda")["frames"]
    if len(frames) != record["frames"]:
        raise ValueError(f"incorrect native Talker frame count for {identifier}")
    return frames


def compare_case(args, engine, core, trace, case, kin, references, duration, tick, seed):
    identifier = case["id"]
    reference = references[identifier]
    role = reference["role"]
    stock = load_frames(args.frames, kin, identifier)
    sequence = {STOCK: stock}
    local = {}
    if role == "breath":
        plain = identifier.removesuffix("-breath") + "-plain"
        tagged = reference["text"]
        if (plain not in references or not tagged.startswith("[breath] ")
                or tagged.removeprefix("[breath] ") != references[plain]["text"]):
            raise ValueError(f"missing literal breath and matched words for {identifier}")
        cursors = kin[identifier][STOCK]["post_step_cursors"]
        after_breath = next(index + 1 for index, cursor in enumerate(cursors) if cursor > 0)
        prefix = min(after_breath, duration["short_prefix_frames"])
        if prefix != reference["short_breath_frames"] or after_breath != reference["original_breath_frames"]:
            raise ValueError(f"duration or saved reset alignment changed for {identifier}")
        sequence[RESET] = torch.cat((stock[:prefix], load_frames(args.frames, kin, plain)))
        if args.local_residual:
            if after_breath >= len(stock):
                raise ValueError(f"missing emitted lexical region for {identifier}")
            local = {LOCAL_WINDOWS[0]: (0, after_breath),
                     LOCAL_WINDOWS[1]: (after_breath, min(after_breath + duration["short_prefix_frames"], len(stock)))}
    arms = {}
    codes = {}
    labels = torch.empty(0, dtype=torch.long, device=stock.device)
    for label, frames in sequence.items():
        expected = reference["arms"][label]
        variants = [(label, "fitted-full", None), (label + CODE_ONLY, "fitted-code-only", None)]
        if label == STOCK:
            variants.extend((variant, "fitted-full", window) for variant, window in local.items())
        for variant, mode, window in variants:
            gain = transition_gain(len(frames), *window, frames.device) if window else None
            trace.begin(labels, mode, residual_time_gain=gain)
            pcm, plans, decoder = render(engine, core, case, frames, tick, seed)
            generated, served, rms = trace.finish()
            if variant == label:
                codes[label] = generated.cpu()
            if (not torch.equal(generated, served) or not torch.equal(codes[label], served.cpu())
                    or len(frames) != expected["frames"] or len(pcm) // 2 != expected["samples"]
                    or plans != expected["adapter_plans"] or decoder != expected["decoder_batches"]):
                raise RuntimeError(f"codec ablation broke exact sample, frame, or scheduler pairing on {identifier}/{variant}")
            path = args.out / f"{identifier}-{variant}.wav"
            _wav(path, pcm)
            actual = digest(path)
            if variant == label and (actual != expected["sha256"] or digest(args.reset / expected["file"]) != actual):
                raise RuntimeError(f"original continuous path failed archive parity on {identifier}/{variant}")
            arms[variant] = {"file": path.name, "sha256": actual, "samples": len(pcm) // 2,
                             "code_count": len(served), "original_residual_rms": rms}
            if window:
                arms[variant]["transition_talker_frame_window"] = list(window)
    path = args.out / f"{identifier}-codes.safetensors"
    save_file(codes, path)
    return {"id": identifier, "reference": reference["reference"], "role": role,
            "partition": reference["partition"], "language": case["language"], "arms": arms,
            "hard_codes_file": path.name, "hard_codes_sha256": digest(path)}, len(stock)


def run(args):
    panel, captured, references, duration = load_inputs(args)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("original acoustic replay requires exactly the negotiated CUDA device")
    fraction = args.memory_mib * (1024 ** 2) / torch.cuda.get_device_properties(0).total_memory
    if not 0 < fraction <= 1:
        raise ValueError("the acoustic memory budget must fit its device")
    torch.cuda.set_per_process_memory_fraction(fraction)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model.resolve()), S220_SLOTS="1", S220_NT="2", S220_AHEAD="0",
                      S220_KVC_WARM="0", S220_AD_GRAPH="0", S220_HIFT_GRAPH="0", S220_PREP_WARM="0",
                      S220_HIFT_FOLD="1", S220_E2B_ALL="1", S220_RENDER_EVERY="2", E2V2_OUT_GAIN="0.5",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    torch.manual_seed(captured["seed"])
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine = importlib.import_module("engine220")
    args.out.mkdir(mode=0o700)
    core = prime_renderer(engine)
    trace = NativeCodecTrace(engine, core)
    (args.out / "ready").touch()
    rows, tick = [], 0
    try:
        for index, case in enumerate(panel):
            row, stock_frames = compare_case(args, engine, core, trace, case, captured["rows"],
                                             references, duration, tick, captured["seed"] + index)
            rows.append(row)
            tick += stock_frames + 1
            print(row["id"], list(row["arms"]), flush=True)
    finally:
        trace.hook.remove()
        with core.cv:
            core.stop = True
            core.cv.notify_all()
        core.th.join(timeout=3)
    write_json(args.out / "manifest.json", {
        "scope": "Exact archived Talker frames through the original E2 and HiFT. Hard codes fixed within each source arm.",
        "frames_sha256": args.frames_sha256, "audio_sha256": args.audio_sha256, "reset_sha256": args.reset_sha256,
        "voice_sha256": captured["voice_sha256"], "cases_by_role": Counter(row["role"] for row in rows),
        "reset_reference_timing": duration, "local_residual_windows": list(LOCAL_WINDOWS) if args.local_residual else [],
        "taper_pre_drop_mel_rows": TAPER_ROWS, "rows": rows,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frames", "audio", "reset", "audit", "panel", "model", "upstream", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("frames-sha256", "audio-sha256", "reset-sha256", "audit-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--local-residual", action="store_true")
    run(parser.parse_args())
