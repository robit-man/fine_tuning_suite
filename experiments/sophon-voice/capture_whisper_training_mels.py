"""Save original Talker mel frames for speaker- and script-disjoint whisper training."""

import os
import sys
from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from audit_opening_breath import digest, read_pinned, write_json
from capture_strength_mels import replay_observed_mel
from native_delivery_pitch import load_engine

from training_suite.training.sophon_voice.audit import (
    _verified_sources,
    verify_speech_assets,
)


def capture(args):
    registration = read_pinned(args.registration, args.registration_sha256)
    pin = registration["native_audit"]
    audit = read_pinned(Path(pin["path"]), pin["sha256"])
    identity = read_pinned(args.stock / "source.json", args.source_sha256)
    stock = read_pinned(args.stock / "summary.json", args.stock_sha256)
    if (
        identity["arm"] != "stock"
        or identity["audit_sha256"] != pin["sha256"]
        or identity["panel_sha256"] != registration["panel_sha256"]
        or identity["voice_sha256"] != audit["conditioning"]["sha256"]
        or _verified_sources(args.upstream, audit["source_revision"])
        != audit["upstream_sources"]
    ):
        raise ValueError(
            "Training anchors require the registered original Talker and conditioning voice"
        )
    takes = stock["rows"]
    if (
        stock["completed"] != stock["replay_exact"]
        or [row["id"] for row in takes] != registration["train_ids"]
        or not all(take["native_replay_exact"] for take in takes)
    ):
        raise ValueError(
            "The original training panel must replay exactly in its registered order"
        )
    verify_speech_assets(args.model, audit)
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu
        or torch.cuda.device_count() != 1
    ):
        raise ValueError("Use only the broker-scoped GPU for native mel observation")
    fraction = (
        args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    )
    if not 0 < fraction <= 1:
        raise ValueError("The model memory budget must fit the scoped GPU")
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.manual_seed(identity["seed"])
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    engine, core = load_engine(args.model, replay=True)

    args.out.mkdir(mode=0o700)
    rows = []
    for index, take in enumerate(takes, 1):
        name = take["id"]
        windows = [] if args.vocoder_windows else None
        mel = replay_observed_mel(engine, core, take, args.stock / f"{name}.wav", vocoder_batches=windows)
        count, remainder = divmod(take["replay_samples"], 480)
        if remainder or mel.shape != (80, count):
            raise ValueError(f"The original native mel clock changed for {name}")
        path = args.out / f"{name}.npy"
        np.save(path, mel, allow_pickle=False)
        rows.append(
            {
                "id": name,
                "file": path.name,
                "sha256": digest(path),
                "mel_frames": count,
                "pcm_samples": take["replay_samples"],
                "waveform_sha256": take["waveform_sha256"],
                "latent_sha256": take["latent_sha256"],
            }
        )
        if windows is not None:
            if [len(batch) for batch in windows] != take["native_decoder_batches"]:
                raise ValueError(f"The original vocoder window count changed for {name}")
            rows[-1]["vocoder_batches"] = windows
        print(f"Exact native whisper training input {index}/{len(takes)}", flush=True)
    write_json(
        args.out / "summary.json",
        {
            "scope": "Original Talker mel observed on unchanged scheduled native PCM",
            "registration_sha256": args.registration_sha256,
            "stock_sha256": args.stock_sha256,
            "sample_rate_hz": 24_000,
            "mel_hop_samples": 480,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("registration", "stock", "model", "upstream", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("registration-sha256", "source-sha256", "stock-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--vocoder-windows", action="store_true",
                        help="Record the original HiFT window boundaries and batches alongside each mel")
    capture(parser.parse_args())
