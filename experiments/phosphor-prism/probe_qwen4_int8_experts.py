"""Measure resident int8 weight-only experts on the actual Qwen4 router and banks."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeTextExperts

from probe_qwen4_expert_dispatch import Qwen4MoeTextConfig, load_layer
from training_suite.models.qwen4_audio_backplane import _host_experts_forward, _host_experts_single_token_forward
from training_suite.models.qwen4_int8_experts import Qwen4Int8Experts
from training_suite.sophon_native_server import configure_scoped_cuda


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def resident_bf16(host, config):
    with torch.device("meta"):
        local = Qwen4MoeTextExperts(config)
    for name, value in host.named_parameters(recurse=False):
        local.register_parameter(name, torch.nn.Parameter(value.to("cuda:0"), requires_grad=False))
    return local.eval()


def time_methods(arms, entries, repeats):
    for run in arms.values():
        run(*entries[0])
    measurements = {name: [] for name in arms}
    methods = list(arms.items())
    for repetition in range(repeats):
        ordered = methods[repetition % len(methods):] + methods[:repetition % len(methods)]
        for name, run in ordered:
            torch.cuda.synchronize()
            started = perf_counter()
            for entry in entries:
                run(*entry)
            torch.cuda.synchronize()
            measurements[name].append((perf_counter() - started) * 1000 / len(entries))
    return measurements


def measure_errors(reference, observed):
    left, right = reference.float(), observed.float()
    residual = right - left
    norm = torch.linalg.vector_norm(left, dim=-1).clamp_min(1e-10)
    relative = torch.linalg.vector_norm(residual, dim=-1) / norm
    return {
        "finite": bool(torch.isfinite(right).all()),
        "exact_tokens": int((reference == observed).all(dim=-1).sum()),
        "relative_l2": float(torch.linalg.vector_norm(residual) / torch.linalg.vector_norm(left).clamp_min(1e-10)),
        "per_token_relative_l2_p95": float(torch.quantile(relative, .95)),
        "max_absolute_error": float(residual.abs().max()),
    }


@torch.inference_mode()
def run(args):
    configure_scoped_cuda(args.cuda_memory_limit_mib)
    config_path = args.snapshot / "config.json"
    index_path = args.snapshot / "model.safetensors.index.json"
    prior = json.loads(args.reference.read_text())
    if digest(args.reference) != args.reference_sha256 or digest(config_path) != prior["config_sha256"]:
        raise ValueError("checkpoint geometry or experimental reference changed")
    if digest(index_path) != args.index_sha256:
        raise ValueError("native checkpoint inventory changed")
    config = Qwen4MoeTextConfig.from_dict(json.loads(config_path.read_text())["text_config"])
    config._experts_implementation = "eager"
    index = json.loads(index_path.read_text())["weight_map"]
    generator = torch.Generator(device="cpu").manual_seed(4921)
    hidden = torch.randn((256, config.hidden_size), generator=generator).to("cuda:0", torch.bfloat16)
    report = {"scope": "Routed synthetic inputs and exact BF16 checkpoint tensors on one A100. No full-model generation.",
              "config_sha256": prior["config_sha256"], "index_sha256": args.index_sha256,
              "reference_sha256": args.reference_sha256, "gpu": os.environ["CUDA_VISIBLE_DEVICES"],
              "torch": torch.__version__, "layers": {}}
    for layer in args.layer:
        torch.cuda.reset_peak_memory_stats()
        host, router, pins = load_layer(args.snapshot, index, config, layer, host_stored=True)
        if pins != prior["layers"][str(layer)]["weights"]:
            raise ValueError(f"the original routed projections or router changed at layer {layer}")
        local = resident_bf16(host, config)
        int8_row = Qwen4Int8Experts(host, group_size=0)
        int8_group = Qwen4Int8Experts(host, group_size=128)
        torch.cuda.synchronize()
        if not args.ready.exists():
            args.ready.write_text(f"layer {layer}\n")
        arms = {"host_bf16": lambda *entry: _host_experts_single_token_forward(host, *entry),
                "resident_bf16": local,
                "resident_bf16_matched_dispatch": lambda *entry: _host_experts_forward(local, *entry),
                "resident_int8_row": int8_row, "resident_int8_group128": int8_group}
        cases = {}
        for count in (1, 8, 64, 256):
            states = hidden[:48].split(1) if count == 1 else (hidden[:count],)
            entries = []
            for state in states:
                _, weights, choices = router(state)
                entries.append((state, choices, weights))
            expected = torch.cat([local(*entry) for entry in entries])
            errors = {}
            for name, method in arms.items():
                actual = torch.cat([method(*entry) for entry in entries])
                errors[name] = measure_errors(expected, actual)
            times = time_methods(arms, entries, args.repeats)
            for name, timing in times.items():
                errors[name].update(median_wall_ms_per_call=median(timing), timed_rounds_ms=timing)
            cases[str(count)] = {"calls": len(entries), "arms": errors}
        sizes = {"resident_bf16": sum(tensor.nbytes for tensor in local.parameters()),
                 "resident_int8_row": sum(tensor.nbytes for tensor in int8_row.buffers()),
                 "resident_int8_group128": sum(tensor.nbytes for tensor in int8_group.buffers())}
        report["layers"][str(layer)] = {"weight_pins": pins, "shapes": cases, "expert_storage_bytes": sizes,
                                         "gpu_probe_peak_bytes": torch.cuda.max_memory_allocated()}
        temp = args.out.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temp.replace(args.out)
        print(json.dumps({"layer": layer, "expert_storage_bytes": sizes,
                          "one_token": {name: {key: arm[key] for key in ("median_wall_ms_per_call", "relative_l2")}
                                        for name, arm in cases["1"]["arms"].items()}}), flush=True)
        del arms, local, host, int8_row, int8_group, router, method


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "reference", "ready", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("reference-sha256", "index-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--layer", action="append", type=int, required=True)
    parser.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    parser.add_argument("--repeats", type=int, default=4)
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("need at least two timed rounds")
    run(args)
