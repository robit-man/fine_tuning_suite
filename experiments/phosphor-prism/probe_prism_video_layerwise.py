"""Check whether scoped residuals can reach native Qwen4 visual prefill and cache."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
from threading import Event

import torch

from probe_prism_video_raster import PROMPT, SYSTEM, load_fixtures, sha, write_json
from training_suite.sophon_native_server import load_acoustic_stack, read_profile


def hook_for(expected_length, positions, width, streams, amplitude, records):
    def add_visual_residual(_module, _args, states):
        if states.shape[1] == 1:
            # Cached decode consumes its own token. The visual prefix is already in the cache.
            records["decode_skipped"] += 1
            return None
        if states.shape != (1, expected_length, width * streams):
            raise RuntimeError("the pinned Qwen4 decoder layer changed its native stream shape")
        residual = states.new_zeros((1, positions.numel(), width))
        residual[..., 0] = amplitude
        projected = residual.repeat(1, 1, streams)
        records["prefills"] += 1
        return states.index_add(1, positions, projected)

    return add_visual_residual


def probe(backplane, packed, positions, *, width, streams, amplitude=None):
    layers = backplane.model.model.layers[:3]
    counts = [{"prefills": 0, "decode_skipped": 0} for _ in layers]
    with ExitStack() as stack:
        if amplitude is not None:
            for layer, records in zip(layers, counts, strict=True):
                stack.enter_context(layer.register_forward_hook(
                    hook_for(packed.input_ids.size(1), positions, width, streams, amplitude, records),
                ))
        with torch.inference_mode():
            baseline_last = backplane.prefill(packed).logits.cpu()
            tokens, complete = backplane.generate_token_ids(packed, max_new_tokens=6, cancelled=Event())
    if amplitude is not None and any(row["prefills"] != 2 or not row["decode_skipped"] for row in counts):
        raise RuntimeError("the hook probe did not exercise native prefill and cache decode")
    return baseline_last, tokens, complete, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("profile", "fixtures", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--fixtures-sha256", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--cuda-memory-limit-mib", required=True, type=int)
    args = parser.parse_args()
    fixtures, frames = load_fixtures(args)
    profile = read_profile(args.profile)
    if profile.get("prism_video", {}).get("source") != "qwen4_original":
        raise ValueError("this diagnostic requires the preserved native Qwen4 tower")
    args.out.mkdir(mode=0o700)
    backplane, _, runtime = load_acoustic_stack(profile, args.cuda_memory_limit_mib)
    config = backplane.model.config
    width, streams = config.hidden_size, config.hc_count
    case = fixtures["cases"][0]
    clip = {"type": "video", "fps": 2, "frames": [frames[key] for key in case["frames"]]}
    history = [{"role": "system", "content": SYSTEM},
               {"role": "user", "content": [{"type": "text", "text": PROMPT}, clip]}]
    with torch.inference_mode():
        packed = backplane.pack(history)
    marker = backplane.tokenizer.tokenize_segment("<|video_pad|>", allow_special=True)
    if len(marker) != 1:
        raise RuntimeError("the native video pad must be a single token")
    positions = packed.input_ids[0].eq(marker[0]).nonzero().flatten()
    if not positions.numel():
        raise RuntimeError("the probe found no visual positions")
    evidence = {"runtime": runtime, "gpu": args.gpu, "profile_sha256": sha(args.profile),
                "fixtures_sha256": args.fixtures_sha256, "case": case["id"],
                "prefill_tokens": packed.input_ids.size(1), "visual_tokens": positions.numel(),
                "base_hidden_width": width, "hyper_connection_streams": streams}
    write_json(args.out / "ready.json", evidence)
    reference, ids, complete, _ = probe(backplane, packed, positions, width=width, streams=streams)
    zero, zero_ids, zero_complete, zero_calls = probe(backplane, packed, positions, width=width, streams=streams, amplitude=0)
    shifted, shifted_ids, shifted_complete, calls = probe(backplane, packed, positions, width=width, streams=streams, amplitude=0.125)
    result = {**evidence, "zero_logits_exact": torch.equal(reference, zero),
              "zero_cached_decode_exact": (ids, complete) == (zero_ids, zero_complete),
              "nonzero_max_logit_delta": float((reference.float() - shifted.float()).abs().max()),
              "nonzero_cached_decode_changed": (ids, complete) != (shifted_ids, shifted_complete),
              "zero_hooks": zero_calls, "nonzero_hooks": calls}
    write_json(args.out / "summary.json", result)
    if not result["zero_logits_exact"] or not result["zero_cached_decode_exact"] or not result["nonzero_max_logit_delta"]:
        raise RuntimeError("layerwise visual intervention failed its zero or nonzero control")


if __name__ == "__main__":
    main()
