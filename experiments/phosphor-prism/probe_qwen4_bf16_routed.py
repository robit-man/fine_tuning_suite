"""Compare eager and fused dispatch on the original resident Qwen4 expert weights."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from probe_qwen4_expert_dispatch import Qwen4MoeTextConfig, load_layer
from probe_qwen4_int8_experts import digest, measure_errors, time_methods
from training_suite.models.qwen4_int8_decode import routed_bf16_decode, routed_int8_decode
from training_suite.models.qwen4_int8_experts import Qwen4Int8Experts
from training_suite.models.qwen4_int8_prefill import routed_bf16_prefill, routed_int8_prefill
from training_suite.sophon_native_server import configure_scoped_cuda


def routed_inputs(router, states):
    _, weights, ids = router(states)
    return states, ids, weights


def paired_dispatch(experts, compressed, fixtures, *, decode):
    fused = routed_bf16_decode if decode else routed_bf16_prefill
    int8 = routed_int8_decode if decode else routed_int8_prefill

    def fused_bf16(*entry):
        return fused(experts, *entry)

    def fused_int8(*entry):
        return int8(compressed, *entry)

    reference = torch.cat([experts(*entry) for entry in fixtures])
    observed = torch.cat([fused_bf16(*entry) for entry in fixtures])
    compressed_reference = torch.cat([compressed(*entry) for entry in fixtures])
    compressed_actual = torch.cat([fused_int8(*entry) for entry in fixtures])
    methods = {"eager_bf16": experts, "fused_bf16": fused_bf16, "fused_int8": fused_int8}
    timing = time_methods(methods, fixtures, 6)
    return {
        "bf16_vs_eager_bf16": measure_errors(reference, observed),
        "int8_vs_eager_int8": measure_errors(compressed_reference, compressed_actual),
        "median_ms_per_call": {name: median(samples) for name, samples in timing.items()},
        "rounds_ms_per_call": timing,
    }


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
    hidden = torch.randn((4096, config.hidden_size), generator=generator).to("cuda:0", torch.bfloat16)
    hidden[::13, ::193] *= 8
    report = {
        "scope": "Synthetic inputs with exact Qwen4 sources, actual per-layer router choices and resident BF16 weights.",
        "config_sha256": reference["config_sha256"], "index_sha256": args.index_sha256,
        "reference_sha256": args.reference_sha256, "gpu": os.environ["CUDA_VISIBLE_DEVICES"],
        "torch": torch.__version__, "decode_calls_per_layer": 48, "layers": {},
    }
    for layer in args.layer:
        torch.cuda.reset_peak_memory_stats()
        experts, router, pins = load_layer(args.snapshot, index, config, layer)
        if pins != reference["layers"][str(layer)]["weights"]:
            raise ValueError(f"native weight pins differ at layer {layer}")
        compressed = Qwen4Int8Experts(experts)
        first = routed_inputs(router, hidden[:8])
        started = perf_counter()
        for fused in (routed_bf16_prefill, routed_int8_prefill):
            fused(experts if fused is routed_bf16_prefill else compressed, *first)
        torch.cuda.synchronize()
        first_ms = (perf_counter() - started) * 1000
        if not args.ready.exists():
            args.ready.write_text(f"warmed layer {layer}\n")
        sentinel = torch.full_like(first[1], config.num_experts)
        sentinel_weights = torch.full_like(first[2], float("nan"))
        for count, operation in ((1, routed_bf16_decode), (8, routed_bf16_prefill)):
            checked = operation(experts, first[0][:count], sentinel[:count], sentinel_weights[:count])
            if not torch.equal(checked, torch.zeros_like(checked)):
                raise ValueError("all-sentinel tokens must have exact zero routed output")
        individual = [routed_inputs(router, state) for state in hidden[:48].split(1)]
        results = {"1": paired_dispatch(experts, compressed, individual, decode=True)}
        for size in (8, 64, 256, 1024, 4096):
            fixture = routed_inputs(router, hidden[:size])
            results[str(size)] = paired_dispatch(experts, compressed, [fixture], decode=False)
        report["layers"][str(layer)] = {
            "first_two_prefill_dispatches_ms": first_ms, "all_bf16_sentinels_zero": True,
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(), "shapes": results,
        }
        print(json.dumps({
            "layer": layer,
            "results": {size: (row["median_ms_per_call"], row["bf16_vs_eager_bf16"]["relative_l2"])
                        for size, row in results.items()},
        }), flush=True)
        temp = args.out.with_suffix(".tmp")
        temp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        temp.replace(args.out)
        del experts, compressed, router


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "reference", "ready", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("reference-sha256", "index-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--layer", action="append", type=int, required=True)
    parser.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    run(parser.parse_args())
