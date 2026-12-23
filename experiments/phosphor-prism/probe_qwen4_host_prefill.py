"""Compare original native BF16 expert prefill on identical GPU-routed tokens."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

from probe_qwen4_expert_dispatch import load_layer, measure
from training_suite.models.qwen4_audio_backplane import _host_experts_forward
from training_suite.sophon_native_server import configure_scoped_cuda


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--layer", action="append", type=int, required=True)
    parser.add_argument("--length", action="append", type=int, required=True)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--ready", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or min(args.length) < 2:
        raise ValueError("native prefill probe requires exact scoped GPU and multi-token input")
    torch.set_num_threads(args.threads)
    configure_scoped_cuda(args.memory_mib)
    config = Qwen4MoeTextConfig.from_dict(json.loads((args.snapshot / "config.json").read_text())["text_config"])
    config._experts_implementation = "eager"
    index = json.loads((args.snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    generator = torch.Generator("cpu").manual_seed(4921)
    report = {"scope": "matched synthetic native multi-token component, original BF16 weights, no full-model claim",
              "gpu": args.gpu, "cpu_threads": torch.get_num_threads(), "cases": [], "weights": {}}
    for layer in args.layer:
        experts, router, pins = load_layer(args.snapshot, index, config, layer, host_stored=True)
        report["weights"][str(layer)] = pins
        args.ready.touch()
        for length in args.length:
            inputs = torch.randn((length, config.hidden_size), generator=generator).to("cuda:0", torch.bfloat16)
            _, probabilities, choices = router(inputs)
            fixture = (inputs, choices, probabilities)
            reference = _host_experts_forward(experts, *fixture)
            candidate = _host_experts_forward(experts, *fixture, compute_on_cpu=True)
            delta = candidate.float() - reference.float()
            ref_time = measure(lambda *x: _host_experts_forward(experts, *x), [fixture], 3)
            cpu_time = measure(lambda *x: _host_experts_forward(experts, *x, compute_on_cpu=True), [fixture], 3)
            ref_ms = ref_time["median_wall_ms_per_token"]
            cpu_ms = cpu_time["median_wall_ms_per_token"]
            row = {"layer": layer, "tokens": length, "reference_batch_ms": ref_ms,
                   "cpu_batch_ms": cpu_ms, "speedup": ref_ms / max(cpu_ms, 1e-9),
                   "reference_finite": bool(torch.isfinite(reference).all()),
                   "candidate_finite": bool(torch.isfinite(candidate).all()),
                   "relative_l2": float(delta.norm() / reference.float().norm().clamp_min(1e-12)),
                   "max_absolute_error": float(delta.abs().max())}
            report["cases"].append(row)
            args.out.write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps({**row, "done": len(report["cases"])}), flush=True)
        del experts, router, reference, candidate


if __name__ == "__main__":
    main()
