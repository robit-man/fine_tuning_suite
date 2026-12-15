"""Measure the mel input to HiFT on byte-exact native Talker replays."""

from argparse import ArgumentParser
import importlib
from pathlib import Path
import sys

import numpy as np
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_strength_mels import replay_observed_mel
from fit_opening_codes import reserve_device
from host_talker_embeddings import keep_graph_weights_in_native_precision, use_host_embeddings
from native_delivery_pitch import load_engine
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets


def load_audited_engine(args, identity):
    audit = read_pinned(args.audit, identity["audit_sha256"])
    if (
        identity["upstream_commit"] != audit["source_revision"]
        or identity["voice_sha256"] != audit["conditioning"]["sha256"]
        or _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]
    ):
        raise ValueError("Changed original Talker sources or voice conditioning")
    verify_speech_assets(args.model, audit)
    reserve_device(args.gpu, args.memory_mib)
    source = (args.upstream / "sophon_expressive").resolve()
    sys.path.insert(0, str(source))
    if identity.get("weight_storage") == "host_embeddings_native_graph_precision":
        spec = importlib.import_module("talker220_model")
        if Path(spec.__file__).resolve() != source / "talker220_model.py":
            raise ValueError("Compact replay requires the audited Talker model source")
        use_host_embeddings(spec)
        keep_graph_weights_in_native_precision(spec, decoder=True)
    torch.manual_seed(identity["seed"])
    return load_engine(args.model, replay=True)


def capture(args):
    folder = args.capture
    summary = read_pinned(folder / "summary.json", args.summary_sha256)
    identity = read_pinned(folder / "source.json", args.source_sha256)
    rows = summary["rows"]
    if not rows or not summary["completed"] == summary["planned"] == summary["replay_exact"] == len(rows):
        raise ValueError("Complete byte-exact reference capture required")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate capture ID")
    engine, core = load_audited_engine(args, identity)
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    result = []
    for index, row in enumerate(rows):
        torch.manual_seed(identity["seed"] + index)
        name = row["id"]
        path = args.out / f"{name}.npy"
        batches = []
        mel = replay_observed_mel(
            engine, core, row, folder / f"{name}.wav", vocoder_batches=batches
        )
        np.save(path, mel, allow_pickle=False)
        result.append({
            "id": name,
            "mel_shape": list(mel.shape),
            "mel_sha256": digest(path),
            "pcm_samples": row["replay_samples"],
            "waveform_sha256": row["waveform_sha256"],
            "vocoder_batches": batches,
        })
        print(f"{index + 1}/{len(rows)} {name} {mel.shape} byte-exact", flush=True)
    write_json(args.out / "summary.json", {
        "capture_summary_sha256": args.summary_sha256,
        "capture_source_sha256": args.source_sha256,
        "source_sha256": digest(Path(__file__)),
        "rows": result,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("audit", "capture", "model", "out", "upstream"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("gpu", "summary-sha256", "source-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", required=True, type=int)
    capture(parser.parse_args())
