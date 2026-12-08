"""Compare fused and eager single-token decode on identical native int8 expert banks."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from probe_qwen4_expert_dispatch import Qwen4MoeTextConfig, load_layer
from probe_qwen4_int8_experts import digest, measure_errors, resident_bf16, time_methods
from training_suite.models.qwen4_int8_decode import routed_int8_decode
from training_suite.models.qwen4_int8_experts import Qwen4Int8Experts
from training_suite.sophon_native_server import configure_scoped_cuda


@torch.inference_mode()
def run(args):
    configure_scoped_cuda(args.cuda_memory_limit_mib)
    native = args.snapshot / "config.json"
    index = args.snapshot / "model.safetensors.index.json"
    if digest(args.reference) != args.reference_sha256:
        raise ValueError("expert comparison reference changed")
    reference = json.loads(args.reference.read_text())
    if digest(native) != reference["config_sha256"] or digest(index) != args.index_sha256:
        raise ValueError("native checkpoint inventory or geometry changed")
    weight_map = json.loads(index.read_text())["weight_map"]
    config = Qwen4MoeTextConfig.from_dict(json.loads(native.read_text())["text_config"])
    config._experts_implementation = "eager"
    generator = torch.Generator(device="cpu").manual_seed(4921)
    hidden = torch.randn((64, config.hidden_size), generator=generator).to("cuda:0", torch.bfloat16)
    # Include 16 inputs with a few amplified channels to exercise accumulation.
    hidden[48:, ::193] *= 8
    report = {
        "scope": "One routed synthetic decode token per call, actual pinned experts and native router. "
                 "Fused and eager use the same int8 weights, with BF16 activations and output.",
        "config_sha256": reference["config_sha256"], "index_sha256": args.index_sha256,
        "reference_sha256": args.reference_sha256, "gpu": os.environ["CUDA_VISIBLE_DEVICES"],
        "torch": torch.__version__, "layers": {},
    }
    for layer in args.layer:
        torch.cuda.reset_peak_memory_stats()
        host, router, pins = load_layer(args.snapshot, weight_map, config, layer, host_stored=True)
        if pins != reference["layers"][str(layer)]["weights"]:
            raise ValueError(f"native expert weights or router changed at layer {layer}")
        eager = Qwen4Int8Experts(host)
        baseline = resident_bf16(host, config)
        entries = []
        for state in hidden.split(1):
            _, weights, choices = router(state)
            entries.append((state, choices, weights))
        fused = lambda *entry: routed_int8_decode(eager, *entry)
        torch.cuda.synchronize()
        started = perf_counter()
        fused(*entries[0])
        torch.cuda.synchronize()
        first_dispatch_ms = (perf_counter() - started) * 1000
        if not args.ready.exists():
            args.ready.write_text(f"warmed layer {layer}\n")
        full_precision = torch.cat([baseline(*entry) for entry in entries])
        pytorch = torch.cat([eager(*entry) for entry in entries])
        result = torch.cat([fused(*entry) for entry in entries])
        ids = torch.full_like(entries[0][1], config.num_experts)
        weights = torch.full_like(entries[0][2], float("nan"))
        sentinel = fused(entries[0][0], ids, weights)
        if not torch.equal(sentinel, torch.zeros_like(sentinel)):
            raise ValueError("masked sentinel slots must contribute exact zeros")
        runtimes = time_methods({"eager_int8": eager, "fused_int8": fused, "native_bf16": baseline}, entries[:48], 6)
        row = {
            "eager_vs_bf16": measure_errors(full_precision, pytorch),
            "fused_vs_bf16": measure_errors(full_precision, result),
            "fused_vs_eager": measure_errors(pytorch, result),
            "fused_regular_vs_eager": measure_errors(pytorch[:48], result[:48]),
            "fused_outliers_vs_eager": measure_errors(pytorch[48:], result[48:]),
            "sentinel_zero_exact": True, "first_dispatch_ms": first_dispatch_ms,
            "timing": {name: {"median_wall_ms_per_token": median(samples), "rounds": samples}
                       for name, samples in runtimes.items()},
            "tested_tokens": len(entries), "timed_tokens": 48,
            "gpu_probe_peak_bytes": torch.cuda.max_memory_allocated(),
        }
        report["layers"][str(layer)] = row
        write = args.out.with_suffix(".tmp")
        write.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        write.replace(args.out)
        print(json.dumps({"layer": layer, "fused_vs_eager": row["fused_vs_eager"], "timing": row["timing"]}),
              flush=True)
        del fused, eager, baseline, router, host


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "reference", "ready", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("reference-sha256", "index-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--layer", action="append", type=int, required=True)
    parser.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    run(parser.parse_args())
