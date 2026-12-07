"""Measure native HiFT startup windows from frozen Talker mels."""

import argparse
import importlib
import json
import os
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter
from types import SimpleNamespace

import torch

from fit_breath_voicing import setup
from fit_e2_breath_duration import compress_prefix, read_mel, read_pinned_json, second_block_scale
from hift_reference_oracle import HOP
from stream_stop_guard import NATIVE_MEL_BLOCK_FRAMES as BLOCK_FRAMES, VOICE_SHA256, verify


def measure(native, vocoder, chunks):
    render = SimpleNamespace(mel_cum=None)
    elapsed = []
    previous = 0
    for chunk in chunks:
        render.mel_cum = chunk if render.mel_cum is None else torch.cat((render.mel_cum, chunk), dim=-1)
        # The first two windows retain the complete causal left context.
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        wall = perf_counter()
        start.record()
        output, = native._hift_batch(vocoder, [(render, 0, False)])
        end.record()
        end.synchronize()
        wall_ms = (perf_counter() - wall) * 1000
        total = output.shape[-1]
        if not previous < total <= render.mel_cum.shape[-1] * HOP or not torch.isfinite(output).all():
            raise RuntimeError("native HiFT returned unexpected opening PCM")
        elapsed.append({"mel_frames": render.mel_cum.shape[-1], "pcm_samples": total - previous,
                        "gpu_stream_ms": start.elapsed_time(end), "wall_ms": wall_ms})
        previous = total
    return elapsed


def sample_variants(mel, scale):
    first, next_block = mel[..., :2 * BLOCK_FRAMES].split(BLOCK_FRAMES, dim=-1)
    shorter = tuple(compress_prefix(block, BLOCK_FRAMES, scale) for block in (first, next_block))
    removed = sum(BLOCK_FRAMES - mel.shape[-1] for mel in shorter)
    # Move the same frame removal into the second block where the cursor permits it.
    later_scale = second_block_scale(BLOCK_FRAMES, scale)
    later = (first, compress_prefix(next_block, BLOCK_FRAMES, later_scale))
    if later[1].shape[-1] != BLOCK_FRAMES - removed:
        raise ValueError("the compared placements must remove the same number of frames")
    return {"stock": (first, next_block), "both_blocks": shorter, "second_only": later}


def run(args):
    from hift_reference_oracle import sha256

    fit = read_pinned_json(args.fit, args.fit_sha256)
    capture = read_pinned_json(args.capture / "summary.json", args.capture_sha256)
    verify(args.model / "voices" / "chelsie.safetensors", VOICE_SHA256)
    if capture["voice_sha256"] != VOICE_SHA256 or fit["mel_source_sha256"] != args.mel_source_sha256:
        raise ValueError("the fit, capture and native voice must share provenance")
    vocoder, _ = setup(args)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model.resolve()), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    # Use the same batching, source phase state and synthesis code as engine220.
    import sys
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    native = importlib.import_module("engine")
    widths = [BLOCK_FRAMES, BLOCK_FRAMES]
    inputs = {}
    for row in capture["rows"]:
        if row["first_lexical_s"] is not None and row["e2_mel"]["frames_per_decoder_chunk"][:2] == widths:
            inputs[row["id"]] = sample_variants(read_mel(args.capture, row, "cuda"), fit["selected_scale"])
    if not inputs:
        raise ValueError("no qualified two-block windows were captured")
    args.out.mkdir(mode=0o700)
    order = Random(args.seed)
    rows = []
    with torch.no_grad():
        for arm, blocks in next(iter(inputs.values())).items():
            for iteration in range(6):
                timings = measure(native, vocoder, blocks)
                rows.append({"warmup": True, "arm": arm, "iteration": iteration, "blocks": timings})
        (args.out / "ready").touch()
        for iteration in range(args.rounds):
            for identifier, variants in inputs.items():
                shuffled = list(variants)
                order.shuffle(shuffled)
                for arm in shuffled:
                    timings = measure(native, vocoder, variants[arm])
                    rows.append({"warmup": False, "case": identifier, "arm": arm,
                                 "iteration": iteration, "blocks": timings})
    configurations = next(iter(inputs.values())).keys()
    stages = {}
    for index in range(2):
        timings = {arm: [r["blocks"][index] for r in rows if not r["warmup"] and r["arm"] == arm]
                   for arm in configurations}
        stages[str(index)] = {arm: {"samples": len(values), "mel_frames": values[0]["mel_frames"],
                                    "median_wall_ms": median(r["wall_ms"] for r in values),
                                    "median_gpu_stream_ms": median(r["gpu_stream_ms"] for r in values)}
                              for arm, values in timings.items()}
    result = {"scope": "Interleaved A100 original eager HiFT with captured native mel windows. Isolates eager vocoder.",
              "gpu": args.gpu, "checkpoint_voice_sha256": VOICE_SHA256, "native_engine_sha256": sha256(Path(native.__file__)),
              "capture_sha256": args.capture_sha256, "fit_sha256": args.fit_sha256,
              "cases": list(inputs), "rounds": args.rounds, "stages": stages,
              "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 1024**2, 2),
              "trials": rows}
    (args.out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "upstream", "model", "fit", "capture", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("audit-sha256", "fit-sha256", "capture-sha256", "mel-source-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", required=True, type=int)
    parser.add_argument("--seed", type=int, default=620261206)
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.rounds <= 30:
        parser.error("the profiler requires 1 to 30 repetitions per placement and clip")
    run(args)
