"""Bind CPU vocoder energy derivatives to the audited native Talker conditioning path."""

from argparse import ArgumentParser
import os
from pathlib import Path
import sys

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from audit_vocoder_energy_directions import stock_gradients
from compare_native_vocoder_energy import load_archive, load_model
from probe_phrase_delivery_gradient import load_mel
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets


def read_cases(plan, output):
    archive = plan["archive"]
    capture = read_pinned(Path(archive["path"]), archive["sha256"])
    rows, sources, audit, _ = load_archive(capture, output)
    legacy = plan["prior_talker_proof"]
    proof = read_pinned(Path(legacy["path"]), legacy["sha256"])
    if proof["mel_receipt_sha256"] != capture["capture_inputs"]["native_mels_sha256"] or proof["scripts"] != 6:
        raise ValueError("The proof and archive must use the same six audited feature clocks")
    by_id = {row["id"]: row for row in rows}
    cases = []
    for recorded in proof["rows"]:
        row = by_id[recorded["id"]]
        stock = row["arms"]["stock"]
        observed = sources[stock["waveform"]]
        if recorded["style"] != row["style"] or recorded["mel_frames"] != observed[1]["mel_shape"][1]:
            raise ValueError("The prior native gradient proof recorded a different style or mel clock")
        cases.append((row, stock, observed))
    if len({row["style"] for row, _, _ in cases}) != 6:
        raise ValueError("The native gradient comparison requires every original style")
    return capture, audit, cases


def export(args, plan, capture, audit, cases):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("The vocoder derivative export is scoped to CPU")
    model, source = load_model(Path(capture["upstream"]), audit, Path(capture["weights"]), capture["phase_seed"])
    frozen = plan["optimizer_weights"]
    weights = Path(frozen["path"])
    if digest(weights) != frozen["sha256"]:
        raise ValueError("The energy comparison requires the exact current optimizer readout")
    with np.load(weights, allow_pickle=False) as coefficients:
        mel_weights = torch.from_numpy(coefficients["optimizer_mel_terms"].copy()).double()
    args.out.mkdir(mode=0o700)
    result = []
    for index, (row, take, observed) in enumerate(cases, 1):
        mel = torch.from_numpy(load_mel(observed).copy())
        level, _, gradients = stock_gradients(model, source, mel, mel_weights)
        path = args.out / f"{index:02d}.safetensors"
        save_file({name: tensor.contiguous() for name, tensor in gradients.items()}, path)
        result.append({"id": row["id"], "style": row["style"], "file": path.name, "sha256": digest(path),
                       "mel_sha256": observed[1]["mel_sha256"], "waveform_sha256": take["waveform_sha256"],
                       "native_frame_sha256": take["latent_sha256"], "whole_vocoder_spread_db": float(level),
                       "norms": {name: float(value.norm()) for name, value in gradients.items()}})
        print(f"{index}/6 {row['id']} original anchored mel derivatives sealed", flush=True)
    write_json(args.out / "summary.json", {"scope": "CPU derivatives at exact archived original Talker mel anchors",
                                           "plan_sha256": args.plan_sha256, "script_sha256": digest(Path(__file__)),
                                           "mel_cases": result})


def prove(args, capture, audit, cases):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise ValueError("The complete Talker gradient check requires its broker-assigned CUDA device")
    fraction = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < fraction <= 1:
        raise ValueError("The memory cap must fit the assigned device")
    torch.cuda.set_per_process_memory_fraction(fraction)
    upstream = Path(capture["upstream"])
    if _verified_sources(upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("The native Talker proof requires the unmodified audited source")
    verify_speech_assets(args.model, audit)
    receipt = read_pinned(args.derivatives, args.derivatives_sha256)
    if receipt["plan_sha256"] != args.plan_sha256 or len(receipt["mel_cases"]) != len(cases):
        raise ValueError("The CPU derivatives disagree with the fixed Talker registration")
    torch.manual_seed(capture["phase_seed"])
    sys.path.insert(0, str(upstream / "sophon_expressive"))
    from native_delivery_pitch import load_engine
    from probe_phrase_delivery_talker import condition_mel_response

    engine, core = load_engine(args.model)
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    results = []
    for index, ((row, take, observed), bound) in enumerate(zip(cases, receipt["mel_cases"], strict=True), 1):
        path = args.derivatives.parent / bound["file"]
        if (path.name != bound["file"] or digest(path) != bound["sha256"] or bound["id"] != row["id"]
                or bound["mel_sha256"] != observed[1]["mel_sha256"] or bound["waveform_sha256"] != take["waveform_sha256"]
                or bound["native_frame_sha256"] != take["latent_sha256"]):
            raise ValueError("The derivative binding changed the input mel or original speech")
        cotangents = load_file(path, device="cuda")
        condition, archived, _, delta, checks = condition_mel_response(engine, core, row, load_mel(observed))
        anchored = archived + delta
        torch.testing.assert_close(anchored, archived, rtol=0, atol=0)
        gradients = {}
        for name in ("optimizer_mel", "vocoder"):
            gradient, = torch.autograd.grad(anchored, condition, grad_outputs=cotangents[name].to(anchored),
                                            retain_graph=name == "optimizer_mel")
            if not torch.isfinite(gradient).all() or gradient.norm() <= 0:
                raise ValueError(f"The {name} derivative did not reach the original conditioning input")
            gradients[name] = gradient
        cosine = torch.nn.functional.cosine_similarity(
            gradients["optimizer_mel"].flatten(), gradients["vocoder"].flatten(), dim=0)
        results.append({"id": row["id"], "style": row["style"], **checks, "gradient_cosine": float(cosine),
                        "norms": {name: float(value.norm()) for name, value in gradients.items()}})
        print(f"{index}/6 {row['id']} vocoder and optimizer gradients reached native Talker condition", flush=True)
    write_json(args.out / "summary.json", {
        "scope": "Original Talker to eager E2 to verified CPU vocoder derivative at the production mel anchor",
        "plan_sha256": args.plan_sha256, "derivatives_sha256": args.derivatives_sha256,
        "gpu": args.gpu, "checks": len(results), "rows": results,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    modes = cli.add_subparsers(required=True, dest="mode")
    cpu = modes.add_parser("export", help="Seal derivatives on CPU")
    gpu = modes.add_parser("prove", help="Check whether the sealed derivatives reach native conditioning")
    for command in (cpu, gpu):
        command.add_argument("--plan", required=True, type=Path)
        command.add_argument("--plan-sha256", required=True)
        command.add_argument("--out", required=True, type=Path)
    gpu.add_argument("--gpu", required=True)
    gpu.add_argument("--memory-mib", required=True, type=int)
    gpu.add_argument("--model", required=True, type=Path)
    gpu.add_argument("--derivatives", required=True, type=Path)
    gpu.add_argument("--derivatives-sha256", required=True)
    args = cli.parse_args()
    torch.set_num_threads(2)
    plan = read_pinned(args.plan, args.plan_sha256)
    capture, audit, cases = read_cases(plan, args.out)
    if args.mode == "export":
        export(args, plan, capture, audit, cases)
    else:
        prove(args, capture, audit, cases)
