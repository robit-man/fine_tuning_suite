"""Fit the native Qwen4 connector on the frozen, screened acoustic-tool recipe."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fit_qwen4_acoustic_connector import fit_cached_examples, load_examples
from training_suite.sophon_native_server import _load_backplane, configure_scoped_cuda, read_profile


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profile", "recipe", "state", "checkpoint", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("host-expert-layers", "cuda-memory-limit-mib"):
        parser.add_argument(f"--{name}", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.host_expert_layers < 0:
        parser.error("host expert storage requires a nonnegative number of layers")
    profile = read_profile(args.profile)
    if "qwen4" not in profile or "donor_safetensors" not in profile:
        raise ValueError("the native tool fit requires a pinned Qwen4 and original acoustic tower profile")
    profile["qwen4"]["host_expert_layers"] = args.host_expert_layers
    data = load_examples(args.recipe)
    configure_scoped_cuda(args.cuda_memory_limit_mib)
    backplane, metadata = _load_backplane(profile, None)
    (args.out / "ready").write_text("Qwen4 compute weights resident on scoped CUDA\n")
    _, report = fit_cached_examples(backplane, args.recipe, state=args.state, checkpoint=args.checkpoint,
                                    resume=args.resume, examples=data)
    result = {"scope": "connector-only update, lexical replay and screened structured tool targets",
              "runtime": metadata, "train": report, "peak_reserved_cuda_bytes": torch.cuda.max_memory_reserved()}
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
