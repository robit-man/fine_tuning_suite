"""Measure grouped int8 Qwen4 prefill on pinned native router and expert banks."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from probe_qwen4_expert_dispatch import Qwen4MoeTextConfig, load_layer
from probe_qwen4_int8_experts import digest, measure_errors, time_methods
from training_suite.models.qwen4_int8_experts import Qwen4Int8Experts
from training_suite.models.qwen4_int8_prefill import routed_int8_prefill
from training_suite.sophon_native_server import configure_scoped_cuda


@torch.inference_mode()
def run(args):
    configure_scoped_cuda(args.cuda_memory_limit_mib)
    config_path = args.snapshot / "config.json"
    index_path = args.snapshot / "model.safetensors.index.json"
    if digest(args.reference) != args.reference_sha256:
        raise ValueError("expert reference changed")
    reference = json.loads(args.reference.read_text())
    if digest(config_path) != reference["config_sha256"] or digest(index_path) != args.index_sha256:
        raise ValueError("Qwen4 checkpoint configuration or tensor inventory changed")
    index = json.loads(index_path.read_text())["weight_map"]
    config = Qwen4MoeTextConfig.from_dict(json.loads(config_path.read_text())["text_config"])
    config._experts_implementation = "eager"
    generator = torch.Generator(device="cpu").manual_seed(4921)
    hidden = torch.randn((max(args.tokens), config.hidden_size), generator=generator).to("cuda:0", torch.bfloat16)
    hidden[::13, ::193] *= 8
    report = {
        "scope": "Synthetic multi-token inputs with pinned native Qwen4 BF16 router and identical resident int8 banks in both arms.",
        "config_sha256": reference["config_sha256"], "index_sha256": args.index_sha256,
        "reference_sha256": args.reference_sha256, "gpu": os.environ["CUDA_VISIBLE_DEVICES"],
        "torch": torch.__version__, "layers": {},
    }
    for layer in args.layer:
        torch.cuda.reset_peak_memory_stats()
        host, router, pins = load_layer(args.snapshot, index, config, layer, host_stored=True)
        if pins != reference["layers"][str(layer)]["weights"]:
            raise ValueError(f"native weight pins differ at layer {layer}")
        experts = Qwen4Int8Experts(host)
        fused = lambda *entry: routed_int8_prefill(experts, *entry)
        initial = hidden[:8]
        _, initial_weights, initial_choices = router(initial)
        torch.cuda.synchronize()
        started = perf_counter()
        fused(initial, initial_choices, initial_weights)
        torch.cuda.synchronize()
        initial_ms = (perf_counter() - started) * 1000
        if not args.ready.exists():
            args.ready.write_text(f"warmed layer {layer}\n")
        sentinel_ids = torch.full_like(initial_choices, config.num_experts)
        sentinel_weights = torch.full_like(initial_weights, float("nan"))
        sentinel = fused(initial, sentinel_ids, sentinel_weights)
        if not torch.equal(sentinel, torch.zeros_like(sentinel)):
            raise ValueError("all-sentinel tokens must have exact zero routed output")
        mixed_ids = initial_choices.clone()
        mixed_weights = initial_weights.clone()
        mixed_ids[::2, -1] = config.num_experts
        mixed_weights[::2, -1] = float("nan")
        mixed = measure_errors(experts(initial, mixed_ids, mixed_weights), fused(initial, mixed_ids, mixed_weights))
        if not mixed["finite"]:
            raise ValueError("mixed sentinel routing produced nonfinite output")
        cases = {}
        for size in args.tokens:
            state = hidden[:size]
            _, weights, choices = router(state)
            entry = (state, choices, weights)
            expected = experts(*entry)
            observed = fused(*entry)
            comparisons = measure_errors(expected, observed)
            times = time_methods({"eager_int8": experts, "grouped_int8": fused}, [entry], 6)
            cases[str(size)] = {"comparisons": comparisons, "timing": {
                arm: {"median_wall_ms_per_call": median(samples), "rounds_ms": samples}
                for arm, samples in times.items()
            }}
        row = {"first_dispatch_ms": initial_ms, "all_sentinels_zero": True, "mixed_sentinel_control": mixed,
               "shapes": cases, "gpu_probe_peak_bytes": torch.cuda.max_memory_allocated()}
        report["layers"][str(layer)] = row
        temp = args.out.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temp.replace(args.out)
        print(json.dumps({"layer": layer, "benchmarks": {
            n: {"eager_ms": c["timing"]["eager_int8"]["median_wall_ms_per_call"],
                "grouped_ms": c["timing"]["grouped_int8"]["median_wall_ms_per_call"],
                "relative_l2": c["comparisons"]["relative_l2"]} for n, c in cases.items()
        }}), flush=True)
        del fused, experts, host, router


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "reference", "ready", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("reference-sha256", "index-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--layer", action="append", type=int, required=True)
    parser.add_argument("--tokens", action="append", type=int, required=True)
    parser.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    args = parser.parse_args()
    if len(set(args.tokens)) != len(args.tokens) or min(args.tokens) < 8:
        parser.error("provide distinct multi-token counts of at least eight")
    run(args)
