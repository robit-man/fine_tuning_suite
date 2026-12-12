"""Observe exact original Talker mels for the registered phrase optimizer anchors."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys

import numpy as np
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_strength_mels import replay_observed_mel
from native_delivery_pitch import load_engine
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets


def run(args):
    registration = read_pinned(args.registration, args.registration_sha256)
    pin = registration["inputs"]["target_frames"]
    targets = read_pinned(Path(pin["path"]), pin["sha256"])
    audit_pin = registration["native_audit"]
    audit = read_pinned(Path(audit_pin["path"]), audit_pin["sha256"])
    source = read_pinned(args.stock / "source.json", args.stock_source_sha256)
    summary = read_pinned(args.stock / "summary.json", args.stock_summary_sha256)
    if (source["arm"] != "stock" or source["audit_sha256"] != audit_pin["sha256"]
            or source["voice_sha256"] != audit["conditioning"]["sha256"] or source["decoder_steps"] != 2
            or source["sample_rate_hz"] != 24_000 or summary["completed"] != summary["replay_exact"]
            or _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]):
        raise ValueError("Optimizer anchors require original stock replay and audited Talker assets")
    verify_speech_assets(args.model, audit)
    stock = {row["id"]: row for row in summary["rows"]}
    selected = {}
    for row in targets["rows"]:
        pair = row["pair"]
        path = Path(pair["native_latent_file"])
        original = stock[path.stem]
        if (path.parent != args.stock or not original["native_replay_exact"]
                or pair["native_latent_sha256"] != original["latent_sha256"]
                or pair["native_frames"] != original["latent_shape"][0]
                or pair["text_alignment"]["pre_step_cursors"] != original["text_alignment"]["pre_step_cursors"]):
            raise ValueError(f"Original neutral anchor changed for {pair['id']}")
        selected.setdefault(path.stem, []).append(pair["id"])
    expected = set(registration["groups"]["train"] + registration["groups"]["validation"])
    if {key for group in selected.values() for key in group} != expected or len(expected) != targets["completed"]:
        raise ValueError("Optimizer anchor capture requires the full registered split")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise ValueError("Optimizer anchor capture requires its broker-scoped CUDA device")
    fraction = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < fraction <= 1:
        raise ValueError("Memory cap must fit the broker GPU")
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.manual_seed(source["seed"])
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine, core = load_engine(args.model, replay=True)

    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    results = []
    for index, (key, ids) in enumerate(sorted(selected.items()), 1):
        take = stock[key]
        mel = replay_observed_mel(engine, core, take, args.stock / f"{key}.wav")
        if mel.shape != (80, take["replay_samples"] // 480) or take["replay_samples"] % 480:
            raise ValueError(f"Native mel samples changed for {key}")
        path = args.out / f"{key}.npy"
        np.save(path, mel, allow_pickle=False)
        results.append({"id": key, "paired_targets": ids, "mel_shape": list(mel.shape), "mel": path.name,
                        "mel_sha256": digest(path), "latent_sha256": take["latent_sha256"],
                        "waveform_sha256": take["waveform_sha256"], "pcm_samples": take["replay_samples"]})
        print(f"{index}/{len(selected)} {key} exact native PCM", flush=True)
    write_json(args.out / "summary.json", {
        "scope": "Original neutral mel anchors with byte-exact 24 kHz PCM replay",
        "registration_sha256": args.registration_sha256, "stock_source_sha256": args.stock_source_sha256,
        "stock_summary_sha256": args.stock_summary_sha256, "audit_sha256": audit_pin["sha256"],
        "voice_sha256": source["voice_sha256"], "anchors": len(results), "paired_targets": len(expected), "rows": results,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("registration", "stock", "model", "upstream", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("registration-sha256", "stock-source-sha256", "stock-summary-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    run(parser.parse_args())
