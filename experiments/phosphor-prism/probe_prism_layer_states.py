"""Compare frozen and learned Omni video rows with the native Qwen4 vision path."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from probe_prism_video_raster import PROMPT, SYSTEM, load_fixtures, sha, write_json
from training_suite.models.qwen4_audio_backplane import Qwen4AudioBackplane
from training_suite.models.qwen4_video_backplane import load_original_video, pack_video_rows, video_layer_residuals
from training_suite.sophon_native_server import load_acoustic_stack, read_profile


class _CapturedPrefix(Exception):
    pass


def visual_states(backplane, packed, *, layers=None, stop_after_capture=False):
    marker, = backplane.tokenizer.tokenize_segment("<|video_pad|>", allow_special=True)
    positions = (packed.input_ids[0] == marker).nonzero(as_tuple=True)[0]
    if not positions.numel():
        raise ValueError("native video prefix is missing its visual positions")
    selected = tuple(backplane.model.model.layers[:3] if layers is None else
                     (backplane.model.model.layers[index] for index in layers))
    if not selected:
        raise ValueError("decoder-state capture needs at least one layer")
    records = []

    def capture(_block, _inputs, hidden):
        records.append(hidden[0].index_select(0, positions).float().cpu())
        if stop_after_capture and len(records) == len(selected):
            raise _CapturedPrefix

    with torch.inference_mode(), video_layer_residuals(backplane.model, packed), ExitStack() as stack:
        for block in selected:
            stack.enter_context(block.register_forward_hook(capture))
        try:
            Qwen4AudioBackplane.prefill(backplane, packed)
        except _CapturedPrefix:
            pass
    if len(records) != len(selected):
        raise RuntimeError("missing native visual decoder states")
    return records


def similarity(reference, candidate):
    relative_rmse = float((reference - candidate).square().mean().sqrt() / reference.square().mean().sqrt())
    row_cosine = float(F.cosine_similarity(reference, candidate, dim=-1).mean())
    first = reference - reference.mean(0, keepdim=True)
    second = candidate - candidate.mean(0, keepdim=True)
    row_gram_first, row_gram_second = first @ first.T, second @ second.T
    cka = F.cosine_similarity(row_gram_first.flatten(), row_gram_second.flatten(), dim=0)
    return {"relative_rmse": relative_rmse, "row_cosine": row_cosine, "linear_cka": float(cka)}


def run(args):
    data, frames = load_fixtures(args)
    profile = read_profile(args.profile)
    settings = profile["prism_video"]
    if "layerwise_projector" not in settings:
        raise ValueError("the comparison requires a fitted layerwise Omni video candidate")
    backplane, _embed, metadata = load_acoustic_stack(profile, args.cuda_memory_limit_mib)
    formatter, encode_original, tensor_count = load_original_video(
        settings, SimpleNamespace(config=backplane.geometry.config, model=backplane.geometry), device="cuda:0",
    )
    args.out.mkdir(mode=0o700)
    ready = {"gpu": args.gpu, "profile_sha256": sha(args.profile), "fixture_sha256": args.fixtures_sha256,
             "qwen4_vision_tensors": tensor_count, "runtime": metadata}
    write_json(args.out / "ready.json", ready)
    report = []
    for case in data["cases"]:
        video = [frames[name] for name in case["frames"]]
        qualified_rows, native_grid = encode_original(video)
        residuals, omni_grid = backplane.encode_video(video)
        if not torch.equal(native_grid, omni_grid):
            raise ValueError("native and donor video towers produced different grids")
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": [{"type": "text", "text": PROMPT}, {"type": "video"}]}]

        def pack(rows):
            return pack_video_rows(backplane, backplane.geometry, formatter, messages, rows, native_grid, 2,
                                   frame_count=len(video))

        with torch.inference_mode():
            native, inherited, learned = [pack(rows) for rows in (qualified_rows, residuals.embeddings, residuals)]
        for candidate in (inherited, learned):
            if not torch.equal(native.input_ids, candidate.input_ids) or not torch.equal(native.position_ids, candidate.position_ids):
                raise RuntimeError("the video lanes must use the same native prefix and positions")
        teacher, before, after = (visual_states(backplane, item) for item in (native, inherited, learned))
        item = {"id": case["id"], "grid": native_grid.tolist(), "visual_rows": int(teacher[0].shape[0]),
                "layers": [{"layer": i, "inherited": similarity(a, b), "learned": similarity(a, c)}
                           for i, (a, b, c) in enumerate(zip(teacher, before, after, strict=True))]}
        report.append(item)
        print(item, flush=True)
    write_json(args.out / "summary.json", {**ready, "scope": "matched visual positions at the first three Qwen4 decoder block outputs",
                                           "cases": report})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("profile", "fixtures", "out"):
        parser.add_argument(f"--{arg}", required=True, type=Path)
    parser.add_argument("--fixtures-sha256", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--cuda-memory-limit-mib", required=True, type=int)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
