"""Replay verified frames through the original native acoustic scheduler."""

import argparse
from hashlib import sha256 as hash_bytes
import importlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

from fit_shared_talker import load_manifest, verify_capture_model
from training_suite.training.sophon_voice.audit import _verified_sources, sha256
from training_suite.training.sophon_voice.latent_targets import _wav


class SavedFrames:
    """Supply immutable decoder outputs to the pinned, unmodified acoustic loop."""

    def __init__(self, width):
        self.cur = torch.zeros(1, device="cuda", dtype=torch.long)
        self.done = torch.ones(1, device="cuda", dtype=torch.bool)
        self.fout = torch.empty((1, width), device="cuda")
        self.Tmax = 2048

    def reset_slot(self, slot):
        if slot != 0:
            raise ValueError("saved-frame acoustic replay uses one slot")
        self.position = 0
        self.done.fill_(False)

    def step(self):
        if self.position == len(self.frames):
            self.done.fill_(True)
        else:
            self.fout[0].copy_(self.frames[self.position])
            self.position += 1


def prime_renderer(engine):
    original_load, original_encoder = engine.S.load, engine.FG.Engine
    original_render, original_decoder = engine.Render, engine.e2b_all

    class ReceiptRender(original_render):
        def __init__(self, *args):
            super().__init__(*args)
            self.adapter_plans = []
            self.v2.decoder_batches = []

        def ad_apply(self, features, plan):
            self.adapter_plans.append(list(plan))
            return super().ad_apply(features, plan)

    def record_decoder(backend, requests):
        stream = requests[0][0]
        if any(other is not stream for other, _ in requests):
            raise RuntimeError("saved-frame comparison received more than one stream")
        stream.decoder_batches.append(len(requests))
        return original_decoder(backend, requests)

    # Keep the native acoustic initialization and scheduling loop. A finalized
    # session in this probe supplies stored frames and never uses a tokenizer.
    engine.S.load = lambda *_: (None, SimpleNamespace(convert_tokens_to_ids=lambda _: None))
    engine.FG.Engine = lambda *_: SavedFrames(engine.S.D_V)
    engine.Render = ReceiptRender
    engine.e2b_all = record_decoder
    try:
        return engine.Core()
    finally:
        engine.S.load, engine.FG.Engine = original_load, original_encoder


def render(engine, core, row, frames, tick, seed):
    if not 0 < len(frames) < min(core.eng.Tmax - 4, engine.FRAME_CAP):
        raise ValueError("saved frame count exceeds the native single-slot replay window")
    torch.manual_seed(seed)
    core._tick = tick
    core.eng.frames = frames
    pcm = bytearray()
    session = engine.Session(core, row["language"], None, pcm.extend)
    session.refresh = lambda *_: None
    session.finish()
    core.submit(session)
    if (not session.done_ev.wait(45) or not pcm or len(session.frames) != len(frames)
            or {"error", "truncated"} & session.stats.keys()):
        session.cancel()
        raise RuntimeError(f"native acoustic scheduling failed for {row['id']}: {session.stats}")
    return bytes(pcm), session.R.adapter_plans, session.R.v2.decoder_batches


def run(args):
    audit = load_manifest(args.audit, args.audit_sha256)
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("native engine differs from the pinned speech audit")
    verify_capture_model(args.model, audit, args.overlay_sha256)
    source = load_manifest(args.archive / "source.json", args.source_sha256)
    archive = load_manifest(args.archive / "summary.json", args.summary_sha256)
    probe = load_manifest(args.probe, args.probe_sha256)
    if (source["overlay_sha256"] != args.overlay_sha256 or source["audit_sha256"] != args.audit_sha256
            or source["panel_sha256"] != probe["panel_sha256"] or source["decoder_steps"] != 2
            or source["waveform_seed"] != "run_seed_plus_zero_based_panel_index"
            or archive["completed"] != archive["planned"] or archive["replay_exact"] != archive["planned"]
            or len(archive["rows"]) != archive["planned"] or len(probe["rows"]) != archive["planned"]):
        raise ValueError("archived PCM and endpoint frames require the same pinned native experiment")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("saved-frame replay requires its broker-scoped CUDA device")
    fraction = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < fraction <= 1:
        raise ValueError("acoustic allocator cap must fit the scoped device")
    torch.cuda.set_per_process_memory_fraction(fraction)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model.resolve()), S220_SLOTS="1", S220_NT="2", S220_AHEAD="0",
                      S220_KVC_WARM="0", S220_AD_GRAPH="0", S220_HIFT_GRAPH="0", S220_PREP_WARM="0",
                      S220_HIFT_FOLD="1", S220_E2B_ALL="1", S220_RENDER_EVERY="2", E2V2_OUT_GAIN="0.5",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    torch.manual_seed(source["seed"])
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine = importlib.import_module("engine220")
    core = prime_renderer(engine)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    try:
        rows, held, tick = [], [], 0
        for index, (row, case) in enumerate(zip(archive["rows"], probe["rows"], strict=True)):
            identifier = row["id"]
            latent = args.archive / f"{identifier}.safetensors"
            if (identifier != case["id"] or row["tagged_text"] != case["tagged_text"]
                    or not case["shared_frame_prefix_exact"] or sha256(latent) != row["latent_sha256"]):
                raise ValueError(f"guarded frames lack qualified stock lineage for {identifier}")
            stock_frames = load_file(latent)["frames"]
            actual_hashes = [hash_bytes(frame.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                             for frame in stock_frames]
            if actual_hashes != case["original"]["frame_hashes"]:
                raise ValueError(f"endpoint frame baseline differs from the exact archive for {identifier}")
            frames = stock_frames.to("cuda")
            seed = source["seed"] + index
            pcm, plans, batches = render(engine, core, row, frames, tick, seed)
            stock = args.out / f"{identifier}-stock.wav"
            _wav(stock, pcm)
            match = sha256(stock) == row["waveform_sha256"]
            schedule_exact = plans == row["native_adapter_plans"] and batches == row["native_decoder_batches"]
            rows.append({"id": identifier, "baseline_pcm_exact": match, "schedule_exact": schedule_exact})
            if case["guard"]["guard_applied"]:
                resulting = case["guard"]["frame_hashes"]
                if not resulting or resulting != actual_hashes[:len(resulting)] or len(resulting) >= len(actual_hashes):
                    raise ValueError(f"guard did not produce a shortened native frame prefix for {identifier}")
                held.append((index, tick, row, len(resulting), stock_frames))
            tick += len(frames) + 1
            print(f"{identifier} archive PCM exact={match} native schedule exact={schedule_exact}", flush=True)
        parity = {"rows": rows, "archive_pcm_exact": sum(row["baseline_pcm_exact"] for row in rows),
                  "schedule_exact": sum(row["schedule_exact"] for row in rows), "expected": archive["planned"]}
        (args.out / "parity.json").write_text(json.dumps(parity, indent=2) + "\n")
        if parity["archive_pcm_exact"] != parity["expected"] or parity["schedule_exact"] != parity["expected"]:
            raise RuntimeError("saved-frame acoustic replay failed exact archive parity")

        guarded = []
        for index, origin_tick, row, count, frames in held:
            candidate = args.out / f"{row['id']}-guarded.wav"
            pcm, plans, batches = render(engine, core, row, frames[:count].to("cuda"), origin_tick, source["seed"] + index)
            _wav(candidate, pcm)
            guarded.append({"id": row["id"], "text": row["tagged_text"], "frames": count,
                            "guarded_sha256": sha256(candidate), "baseline_sha256": row["waveform_sha256"],
                            "samples": len(pcm) // 2, "adapter_plans": plans, "decoder_batches": batches})
        result = {"scope": "Archive-exact replay through original E2 and HiFT after exact frame-prefix validation",
                  "archive_sha256": args.summary_sha256, "endpoint_probe_sha256": args.probe_sha256, "rows": guarded}
        (args.out / "guarded.json").write_text(json.dumps(result, indent=2) + "\n")
    finally:
        with core.cv:
            core.stop = True
            core.cv.notify_all()
        core.th.join(timeout=3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("upstream", "model", "archive", "audit", "probe", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("audit-sha256", "overlay-sha256", "source-sha256", "summary-sha256", "probe-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    run(parser.parse_args())
