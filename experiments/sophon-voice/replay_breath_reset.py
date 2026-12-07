"""Compare separate native breath and lexical states through one acoustic render."""

import argparse
import importlib
from itertools import groupby
import os
from pathlib import Path
from statistics import median
import sys

import numpy as np
from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from fit_shared_talker import verify_capture_model
from replay_saved_talker_frames import prime_renderer, render
from training_suite.training.sophon_voice.audit import _verified_sources
from training_suite.training.sophon_voice.latent_targets import _wav


ARMS = ("stock", "reset-at-transition", "reset-after-short-breath")


def duration_from_human(path, pin):
    manifest = read_pinned(path, pin)
    cache = path.with_name("frames.npz")
    if digest(cache) != manifest["frames_sha256"]:
        raise ValueError("source human breath-frame archive differs")
    step = manifest["label_hop_samples"] / manifest["sample_rate_hz"]
    with np.load(cache, allow_pickle=False) as arrays:
        durations = [max(sum(1 for _ in run) for active, run in groupby(arrays[f"{row['key']}-labels"] == 0)
                         if active) * step for row in manifest["rows"] if row["split"] == "train"]
    # The pinned adapter emits four code rows per frame, keeping 25 of 26, with two 20 ms mel rows per code.
    frame_s = 4 * (25 / 26) * 2 * .02
    length = median(durations)
    return {"training_examples": len(durations), "median_proxy_s": length, "talker_frame_s": frame_s,
            "short_prefix_frames": max(1, round(length / frame_s))}


def run(args):
    archive = read_pinned(args.frames / "manifest.json", args.frames_sha256)
    baseline = read_pinned(args.audio / "manifest.json", args.audio_sha256)
    audit = read_pinned(args.audit, args.audit_sha256)
    panel = read_pinned(args.panel, archive["panel_sha256"])["cases"]
    if (archive["audit_sha256"] != args.audit_sha256 or archive["source_revision"] != audit["source_revision"]
            or archive["voice_sha256"] != audit["conditioning"]["sha256"]
            or baseline["frame_manifest_sha256"] != args.frames_sha256 or baseline["panel_sha256"] != archive["panel_sha256"]
            or _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]):
        raise ValueError("matched native frame and acoustic archives need the same sources and baked voice")
    verify_capture_model(args.model, audit, None)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("native acoustic replay requires the scoped GPU")
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model.resolve()), S220_SLOTS="1", S220_NT="2", S220_AHEAD="0",
                      S220_KVC_WARM="0", S220_AD_GRAPH="0", S220_HIFT_GRAPH="0", S220_PREP_WARM="0",
                      S220_HIFT_FOLD="1", S220_E2B_ALL="1", S220_RENDER_EVERY="2", E2V2_OUT_GAIN="0.5",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    torch.manual_seed(archive["seed"])
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine = importlib.import_module("engine220")
    duration = duration_from_human(args.human, args.human_sha256)
    by_id = {row["id"]: row for row in baseline["rows"]}
    if (len(by_id) != archive["cases"] or set(by_id) != set(archive["rows"])
            or list(by_id) != [row["id"] for row in panel]):
        raise ValueError("every archived native case needs one frozen waveform")
    args.out.mkdir(mode=0o700)
    core = prime_renderer(engine)
    (args.out / "ready").touch()

    def frames(identifier):
        trace = archive["rows"][identifier]["stock"]
        path = args.frames / trace["file"]
        if digest(path) != trace["sha256"]:
            raise ValueError(f"native frame digest changed for {identifier}")
        data = load_file(path, device="cuda")["frames"]
        if len(data) != trace["frames"]:
            raise ValueError(f"unexpected frame count for {identifier}")
        return data, trace

    rows, tick = [], 0
    try:
        for index, (row, fixture) in enumerate(zip(baseline["rows"], panel, strict=True)):
            identifier = row["id"]
            stock, trace = frames(identifier)
            variants = {"stock": stock}
            prefix = short = None
            if row["role"] == "breath":
                plain_id = identifier.removesuffix("-breath") + "-plain"
                plain = by_id[plain_id]
                if (plain["role"] != "plain" or not row["text"].startswith("[breath] ")
                        or row["text"].removeprefix("[breath] ") != plain["text"]):
                    raise ValueError(f"native reset needs identical tagged speech after the opening for {identifier}")
                clean, _ = frames(plain_id)
                prefix = next(frame_index + 1 for frame_index, cursor in enumerate(trace["post_step_cursors"]) if cursor > 0)
                short = min(prefix, duration["short_prefix_frames"])
                variants.update({ARMS[1]: torch.cat((stock[:prefix], clean)), ARMS[2]: torch.cat((stock[:short], clean))})
            results = {}
            for arm, data in variants.items():
                pcm, plans, batches = render(engine, core, fixture, data, tick, archive["seed"] + index)
                path = args.out / f"{identifier}-{arm}.wav"
                _wav(path, pcm)
                result = {"file": path.name, "sha256": digest(path), "samples": len(pcm) // 2,
                          "frames": len(data), "adapter_plans": plans, "decoder_batches": batches}
                if arm == "stock" and any(result[key] != row["arms"]["stock"][key]
                                          for key in ("sha256", "samples", "adapter_plans", "decoder_batches")):
                    raise RuntimeError(f"native baseline waveform or schedule drifted on {identifier}")
                results[arm] = result
            tick += len(stock) + 1
            rows.append({"id": identifier, "text": row["text"], "reference": row["reference"], "role": row["role"],
                         "partition": row["partition"], "original_breath_frames": prefix, "short_breath_frames": short,
                         "arms": results})
            print(identifier, list(results), flush=True)
    finally:
        with core.cv:
            core.stop = True
            core.cv.notify_all()
        core.th.join(timeout=3)
    write_json(args.out / "manifest.json", {"scope": "Fixed complete-text native frames and one continuous E2 and HiFT render",
                                          "frames_sha256": args.frames_sha256, "audio_sha256": args.audio_sha256,
                                          "human_sha256": args.human_sha256, "duration": duration, "rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frames", "audio", "panel", "audit", "human", "upstream", "model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("frames-sha256", "audio-sha256", "audit-sha256", "human-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    run(parser.parse_args())
