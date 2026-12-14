"""Recover exact original decoder mels for the registered spectral effort fit."""

from argparse import ArgumentParser
from collections import defaultdict
import os
from pathlib import Path
import sys

import numpy as np
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_strength_mels import replay_observed_mel
from native_delivery_pitch import load_engine
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import SAMPLE_RATE


def registered_anchors(targets, paired, audit_sha, voice_sha):
    paired_ids = {row["pair"]["id"]: row["pair"] for row in paired["rows"]}
    index = {}
    assignments = defaultdict(list)
    anchors = {}
    seeds = set()
    for row in targets["rows"]:
        key = row["case"]
        if row["split"] != "train" or key not in paired_ids:
            raise ValueError("Native mel anchors must come from registered fitting cases")
        pair = paired_ids[key]
        path = Path(pair["native_latent_file"])
        if path.stem != row["native_reference"] or pair["speaker"] != row["actor"]:
            raise ValueError(f"The neutral Talker anchor differs for {key}")
        directory = path.parent
        if directory not in index:
            source_path, summary_path = (directory / name for name in ("source.json", "summary.json"))
            source_sha, summary_sha = digest(source_path), digest(summary_path)
            source = read_pinned(source_path, source_sha)
            receipt = read_pinned(summary_path, summary_sha)
            if (source["arm"] != "stock" or source["audit_sha256"] != audit_sha or source["voice_sha256"] != voice_sha
                    or receipt["completed"] != receipt["planned"] or receipt["replay_exact"] != receipt["planned"]):
                raise ValueError("Original encoder references require an exact stock capture")
            index[directory] = {"source_sha256": source_sha, "summary_sha256": summary_sha,
                                "takes": {take["id"]: take for take in receipt["rows"]}}
            seeds.add(source["seed"])
        take = index[directory]["takes"][path.stem]
        if take["latent_sha256"] != pair["native_latent_sha256"] or not take["native_replay_exact"]:
            raise ValueError(f"The paired original latent digest changed for {key}")
        anchors[path] = take
        assignments[path].append(key)
    if len(seeds) != 1 or not anchors:
        raise ValueError("All fitting anchors must use the same original rendering seed")
    return anchors, assignments, index, seeds.pop()


@torch.no_grad()
def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or not args.gpu.startswith("GPU-") or torch.cuda.device_count() != 1:
        raise ValueError("Use the exact broker scope")
    audit = read_pinned(args.audit, args.audit_sha256)
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("The original Talker renderer differs from its audit")
    verify_speech_assets(args.model, audit)
    fit = read_pinned(args.guarded, args.guarded_sha256)
    paired = read_pinned(args.paired_frames, fit["targets_sha256"])
    targets = read_pinned(args.targets, args.targets_sha256)
    voice = audit["conditioning"]["sha256"]
    if (fit["audit_sha256"] != args.audit_sha256 or fit["voice_sha256"] != voice or paired["audit_sha256"] != args.audit_sha256
            or fit["registration_sha256"] != targets["native_registration_sha256"]):
        raise ValueError("Bind the spectral targets to the exact original fitting and voice receipts")
    anchors, assignments, index, seed = registered_anchors(targets, paired, args.audit_sha256, voice)
    fraction = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < fraction <= 1:
        raise ValueError("The native renderer allocator must fit the scoped broker lease")
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    os.environ.update(S220_EVTOK="1", S220_EVCAP_AT="20", S220_EVCAP_NEXT="20", S220_EVCAP_END="10",
                      S_SPGAIN="3", E2V2_OUT_GAIN="0.5")
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine, core = load_engine(args.model, replay=True)
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    results = []
    for number, (path, take) in enumerate(sorted(anchors.items()), 1):
        waveform = path.with_suffix(".wav")
        mel = replay_observed_mel(engine, core, take, waveform)
        if mel.shape != (80, take["replay_samples"] // 480):
            raise ValueError(f"The original decoder mel clock changed for {take['id']}")
        output = args.out / f"neutral-{number:03}.npy"
        np.save(output, mel, allow_pickle=False)
        results.append({"id": take["id"], "latent": str(path), "latent_sha256": take["latent_sha256"],
                        "waveform_sha256": take["waveform_sha256"], "samples": take["replay_samples"],
                        "mel": output.name, "mel_sha256": digest(output), "mel_shape": list(mel.shape),
                        "paired_targets": sorted(assignments[path])})
        print(f"Exact neutral effort mel {number}/{len(anchors)} {take['id']}", flush=True)
    write_json(args.out / "summary.json", {
        "scope": "Original neutral decoder mels on byte-exact replay of fitting-only native Talker references",
        "targets_sha256": args.targets_sha256, "paired_frames_sha256": fit["targets_sha256"],
        "audit_sha256": args.audit_sha256, "voice_sha256": voice, "seed": seed, "sample_rate_hz": SAMPLE_RATE,
        "original_capture_receipts": {str(path): {key: value for key, value in item.items() if key != "takes"}
                                      for path, item in index.items()},
        "waveforms": len(results), "rows": results,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("audit", "model", "upstream", "guarded", "paired-frames", "targets", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("audit", "guarded", "targets"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    run(parser.parse_args())
