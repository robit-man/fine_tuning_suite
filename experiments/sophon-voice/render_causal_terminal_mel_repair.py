"""Decode pre-registered terminal acoustic checkpoints on the actual causal clock."""

from argparse import ArgumentParser
from pathlib import Path
import os
import wave

import numpy as np
import torch
from safetensors.torch import load_file

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from fit_causal_terminal_mel_repair import TerminalMelRepair
from fit_laugh_excitation import load_mel
from native_hift_excitation import render
from training_suite.training.sophon_voice.latent_targets import _wav


def load(path):
    return read_pinned(path, digest(path))


def pcm(path):
    with wave.open(str(path), "rb") as stream:
        return stream.readframes(stream.getnframes())


def run(args):
    fit = load(args.fit / "fit.json")
    registration = read_pinned(args.fit / "registration.json", fit["registration_sha256"])
    if args.partition == "calibration":
        rows = [row for row in registration["rows"] if row["partition"] in ("fit", "internal-calibration")]
        epochs = [row["epoch"] for row in fit["epochs"] if "checkpoint_sha256" in row]
    else:
        selected = load(args.selection)
        if selected["fit_sha256"] != digest(args.fit / "fit.json") or selected["selected_epoch"] is None:
            raise ValueError("Separate held rendering requires a sealed qualifying calibration decision")
        rows = [row for row in registration["rows"] if row["partition"] == "separate-validation"]
        epochs = [selected["selected_epoch"]]
    weights = {}
    for epoch in epochs:
        path = args.fit / f"epoch-{epoch}.safetensors"
        expected = next(row["checkpoint_sha256"] for row in fit["epochs"] if row["epoch"] == epoch)
        if digest(path) != expected:
            raise ValueError("Registered acoustic checkpoint changed")
        model = TerminalMelRepair().eval().requires_grad_(False)
        model.load_state_dict(load_file(path))
        weights[epoch] = model
    identity = load(Path(rows[0]["causal_root"]) / "capture/source.json")
    engine, core = load_audited_engine(args, identity)
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "pid": os.getpid(), "memory_mib": args.memory_mib})
    outputs = []
    for row in rows:
        root = Path(row["causal_root"])
        mel = torch.from_numpy(load_mel(root, row["causal"]))[None]
        zero = np.zeros((mel.shape[-1], 2), dtype=np.float32)
        batches = row["causal"]["vocoder_batches"]
        if any(len(batch) != 1 for batch in batches):
            raise ValueError("Learned repair must use the qualified causal HiFT order")
        base = root / "capture" / f'{row["name"]}.wav'
        expected = pcm(base)
        if digest(base) != row["source_pcm"]:
            raise ValueError("Changed causal original PCM")
        baseline, _ = render(engine, core.hift, mel.cuda(), batches, zero, strength=0.)
        if baseline != expected:
            raise ValueError(f'Native causal zero control failed for {row["id"]}')
        if row["repair_target"]:
            teacher_mel = torch.from_numpy(load_mel(Path(row["target_root"]), row["target"]))[None].cuda()
            teaching_pcm, _ = render(engine, core.hift, teacher_mel, batches, zero, strength=0.)
            path = args.out / f'{row["id"]}-teacher.wav'
            _wav(path, teaching_pcm)
            if digest(path) != row["target_pcm"]:
                raise ValueError(f'Native causal repair teacher replay changed: {row["id"]}')
        for epoch, model in weights.items():
            delta = model(mel)
            samples, joins = render(engine, core.hift, (mel + delta).cuda(), batches, zero, strength=0.)
            if len(samples) != len(expected):
                raise ValueError("Learned native correction changed complete PCM duration")
            name = f'{row["id"]}-epoch-{epoch}.wav'
            path = args.out / name
            _wav(path, samples)
            outputs.append({**{k: row[k] for k in ("id", "name", "family", "partition", "text", "repair_target")},
                            "arm": f"epoch-{epoch}", "source": str(base), "source_sha256": digest(base),
                            "file": str(path), "sha256": digest(path), "samples": len(samples) // 2, "joins": joins,
                            "delta_rms": float(delta.square().mean().sqrt()), "delta_max": float(delta.abs().max())})
            print(f'render {len(outputs)}/{len(rows)*len(weights)} {name}', flush=True)
    write_json(args.out / "summary.json", {"scope": "Original-level actual native HiFT with the qualified causal schedule, identical source PCM on every zero control and matching teacher evidence.",
               "fit_sha256": digest(args.fit / "fit.json"), "partition": args.partition, "rows": outputs})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("fit", "audit", "model", "upstream", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--partition", choices=("calibration", "held"), required=True)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    with torch.inference_mode():
        run(parser.parse_args())
