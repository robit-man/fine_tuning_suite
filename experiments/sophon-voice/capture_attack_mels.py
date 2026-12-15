"""Recover native incoming mel frames for the independent phone training pairs."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch
from audit_attack_phones import inventory
from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, words, write_json
from capture_pause_context import blocks, observer
from fit_opening_acoustics import engine_for
from fit_opening_codes import reserve_device
from fit_pause_window import first_access
from safetensors.torch import load_file

from training_suite.training.sophon_voice.latent_targets import replay_latents


def schedules(root, plan, audit):
    results = read_pinned(root / "audit.json", plan["phone_audit"])
    if not results["supports_followup"]:
        raise ValueError("Phone evidence required")
    _, pairs = inventory(root, results["aligned_sha256"])
    native = {}
    for (role, key), (_, item) in pairs.items():
        if role.startswith("native_"):
            previous = native.setdefault(item["sha256"], item)
            if previous["family"] != item["family"] or previous["text"] != item["text"]:
                raise ValueError("Shared waveform differs in text")
    if len(native) != plan["total"]:
        raise ValueError("Invalid unique training inventory")
    data = {}
    for spec in plan["groups"]:
        folder = Path(spec["path"])
        origin = read_pinned(folder / "source.json", spec["source"])
        rows = read_pinned(folder / "summary.json", spec["summary"])["rows"]
        if (
            origin["voice_sha256"] != audit["conditioning"]["sha256"]
            or origin["upstream_commit"] != audit["source_revision"]
            or origin["waveform_seed"] != "run_seed_plus_zero_based_panel_index"
            or origin["decoder_steps"] != 2
            or origin["model"] != audit["model"]
        ):
            raise ValueError("Changed native source")
        for i, row in enumerate(rows):
            pin = row["waveform_sha256"]
            if pin not in native:
                continue
            item = native[pin]
            key = row["id"]
            if (
                pin in data
                or Path(key).name != key
                or words(row["tagged_text"]) != words(item["text"])
                or not row["native_replay_exact"]
                or pin != row["replay_sha256"]
                or digest(folder / (key + ".wav")) != pin
                or digest(folder / (key + ".safetensors")) != row["latent_sha256"]
            ):
                raise ValueError("Native inputs changed")
            data[pin] = (folder, row, origin["seed"] + i, item["family"])
    if data.keys() != native.keys():
        raise ValueError("Unmatched native audio")
    return data


@torch.no_grad()
def capture(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    audit = read_pinned(args.audit, plan["audit"])
    data = schedules(args.plan.parent, plan, audit)
    if args.verify_only:
        print(f"{len(data)} distinct original native recordings")
        return
    reserve_device(args.gpu, args.memory_mib)
    torch.manual_seed(20261215)
    engine, core = engine_for(args, audit)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    records = []
    for pin, (folder, row, seed, family) in data.items():
        key = row["id"]
        frames = load_file(folder / (key + ".safetensors"), device="cuda")["frames"]
        trace = {"end": 0, "windows": [], "pitch": []}
        torch.manual_seed(seed)
        pcm = replay_latents(
            core,
            engine,
            row["language"],
            frames,
            row["native_adapter_plans"],
            row["native_decoder_batches"],
            vocode=observer(engine.EN._hift_batch, trace),
        )
        wave = pcm16(folder / (key + ".wav"), pin)
        if trace["end"] != row["replay_samples"] or not np.array_equal(
            np.frombuffer(pcm, dtype="<i2"), wave * 32768
        ):
            raise ValueError(f"Native waveform mismatch for {key}")
        mel = blocks([trace["mel"]])
        pitch = torch.cat(trace["pitch"]).float().cpu().numpy()
        windows = np.array(trace["windows"])
        n = len(wave) // 480
        if (
            n * 480 != len(wave)
            or mel.shape != (80, n)
            or pitch.shape != (n,)
            or not all(np.isfinite(t).all() for t in (mel, pitch))
        ):
            raise ValueError("Incorrect native geometry")
        ends = first_access(n, windows[:, 1])
        path = args.out / (pin + ".npz")
        np.savez_compressed(path, mel=mel, pitch=pitch, windows=windows, ends=ends)
        records.append(
            {"sha256": pin, "id": key, "family": family, "seed": seed, "mel_sha256": digest(path), "frames": n}
        )
        print(f"{len(records)}/{len(data)} {key} exact", flush=True)
    write_json(
        args.out / "summary.json",
        {
            "code_sha256": digest(Path(__file__)),
            "plan_sha256": args.plan_sha256,
            "rows": records,
            "exact": len(records),
            "frames": sum(r["frames"] for r in records),
            "gpu": args.gpu,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("plan", "audit", "model", "upstream", "out"):
        cli.add_argument("--" + name, type=Path, required=name in ("plan", "audit"))
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--gpu")
    cli.add_argument("--memory-mib", type=int)
    cli.add_argument("--verify-only", action="store_true")
    ns = cli.parse_args()
    if not ns.verify_only and not all([ns.model, ns.upstream, ns.out, ns.gpu, ns.memory_mib]):
        cli.error("Capture requires scoped accelerator and engine paths")
    capture(ns)
