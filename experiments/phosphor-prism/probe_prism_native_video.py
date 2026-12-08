"""Evaluate held-out Qwen3-Omni and native Qwen4 video rows in the exact Qwen4 trunk."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from threading import Event
from time import perf_counter
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

from training_suite.models.qwen4_audio_backplane import (
    Qwen4AudioBackplane,
    load_qwen4_conditional_checkpoint,
    place_qwen4_compute,
    qwen4_text_trunk,
    verified_qwen4_codec,
)

from training_suite.models.qwen4_video_backplane import pack_video_rows, pinned_video_formatter

QUESTION = "What color is the object at the beginning of the video? Reply with only its English color name."
AUDIO_QUESTION = "Listen to the audio and write only the exact spoken words."


def pack_video(backplane, composite, processor, video, grid, fps, *, question=QUESTION, audio=None):
    parts = [{"type": "video"}, {"type": "text", "text": question}]
    if audio is not None:
        parts.insert(0, {"type": "audio"})
    messages = [{"role": "user", "content": parts}]
    return pack_video_rows(backplane, composite.model, processor, messages, video, grid, fps, audio=audio)


def color_candidates(tokenizer, colors):
    # Include both normal casing choices while keeping the diagnostic to one token.
    candidates = [[tokenizer.tokenize_segment(cased, allow_special=False) for cased in (color, color.capitalize())]
                  for color in colors]
    if any(len(tokens) != 1 for alternatives in candidates for tokens in alternatives):
        raise ValueError(f"the predeclared color names are not one native token: {colors}")
    return [[tokens[0] for tokens in alternatives] for alternatives in candidates]


def native_response(backplane, packed, *, max_tokens):
    tokens, complete = backplane.generate_token_ids(packed, max_new_tokens=max_tokens, cancelled=Event())
    parsed = backplane.parse_assistant_ids(tokens, backplane.tokenizer)
    return {"greedy_finished": complete, "greedy_response": parsed["content"]}


def audio_controls(backplane, composite, processor, args):
    fixtures = json.loads((args.audio_fixtures / "native_probes.json").read_text())
    video = load_file(args.fixtures / "temporal-0-forward.safetensors")
    video_metadata = json.loads((args.fixtures / "native_probes.json").read_text())[0]
    # Fix the shortest held-out item before decoding to keep this engineering probe bounded.
    fixture = min(fixtures, key=lambda item: len(item["transcript"].split()))
    acoustic = load_file(args.audio_fixtures / f"{fixture['id']}.safetensors")
    candidates = color_candidates(backplane.tokenizer, video_metadata["color_order"])
    results = []
    for lane, audio in acoustic.items():
        if lane == "reference_audio":
            questions = ("audio_only",)
        elif lane == "bridged_silence":
            questions = ("joint_audio", "joint_video")
        else:
            questions = ("audio_only", "joint_audio", "joint_video")
        for question in questions:
            if question == "audio_only":
                media = SimpleNamespace(embeddings=audio[None], attention_mask=torch.ones(audio.shape[:1], dtype=torch.bool)[None])
                packed = backplane.pack([{"role": "user", "content": AUDIO_QUESTION}], media)
            else:
                packed = pack_video(backplane, composite, processor, video["bridged_video"], video["grid_thw"],
                                    video_metadata["fps"], question=AUDIO_QUESTION if question == "joint_audio" else QUESTION,
                                    audio=audio)
            started = perf_counter()
            expected = fixture["transcript"] if question != "joint_video" else video_metadata["color_order"][0]
            result = {"id": fixture["id"], "lane": lane, "prompt": question,
                      "expected": expected, "tokens": packed.input_ids.shape[1]}
            if question == "joint_video":
                logits = backplane.prefill(packed).logits[0, -1].float().log_softmax(-1)
                probability = logits[torch.tensor(candidates, device=logits.device)].logsumexp(-1).tolist()
                result["first_color_log_probability"], result["other_color_log_probability"] = probability
            else:
                result.update(native_response(backplane, packed, max_tokens=min(42, 2 * len(expected.split()) + 8)))
            result["elapsed_seconds"] = perf_counter() - started
            results.append(result)
            print(result, flush=True)
    return results


def run(args):
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not gpu.startswith("GPU-") or "," in gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("native video inference requires one broker-scoped CUDA device")
    fraction = args.cuda_memory_limit_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < fraction <= 1:
        raise ValueError("the CUDA allocator limit must fit the one scoped device")
    torch.cuda.set_per_process_memory_fraction(fraction, device=0)
    verified = json.loads(args.verified.read_text())
    snapshot = Path(verified["snapshot"])
    processor_snapshot = Path(verified["base_metadata_snapshot"])
    meta = verified["metadata_sha256"]
    tokenizer, codec = verified_qwen4_codec(snapshot, tokenizer_sha256=meta["tokenization_qwen4.py"],
                                           encoder_sha256=meta["encoding_qwen4.py"])
    print("Loading original model with strict key checks", flush=True)
    composite = load_qwen4_conditional_checkpoint(snapshot)
    model, tables = qwen4_text_trunk(composite)
    processor = pinned_video_formatter(processor_snapshot, args.processor_sha256, composite.config.vision_config)
    layers = tuple(range(model.config.num_hidden_layers - args.host_expert_layers, model.config.num_hidden_layers))
    if len(layers) != args.host_expert_layers or not all(i >= 0 for i in layers):
        raise ValueError("invalid explicit host expert storage count")
    place_qwen4_compute(model, tables, host_expert_layers=layers)
    backplane = Qwen4AudioBackplane(model, tokenizer, codec.Qwen4ChatEncoder(tokenizer), codec.parse_assistant_response_ids)
    (args.out / "ready").write_text(gpu + "\n")
    fixtures = json.loads((args.fixtures / "native_probes.json").read_text())
    scores = []
    with (args.out / "cases.jsonl").open("x") as evidence, torch.inference_mode():
        for fixture in fixtures:
            path = args.fixtures / f"{fixture['id']}.safetensors"
            features = load_file(path)
            candidates = color_candidates(tokenizer, fixture["color_order"])
            for lane in ("text_only", "native_video", "bridged_video", "raw_donor_video"):
                started = perf_counter()
                if lane == "text_only":
                    packed = backplane.pack([{"role": "user", "content": QUESTION}])
                else:
                    packed = pack_video(backplane, composite, processor, features[lane],
                                        features["grid_thw"], fixture["fps"])
                logits = backplane.prefill(packed).logits[0, -1].float().log_softmax(-1)
                values = logits[torch.tensor(candidates, device=logits.device)].logsumexp(-1).tolist()
                top_id = int(logits.argmax())
                result = {
                    "id": fixture["id"], "lane": lane, "colors": fixture["color_order"],
                    "first_color_log_probability": values[0], "other_color_log_probability": values[1],
                    "prefers_first_color": values[0] > values[1], "top_next_token": tokenizer.decode([top_id]),
                    "prefill_seconds": perf_counter() - started,
                    "tokens": packed.input_ids.shape[1],
                    "rope_delta": int(packed.rope_delta.item()) if packed.rope_delta is not None else None,
                }
                if fixture["id"].startswith("temporal-0-") and lane in ("native_video", "bridged_video"):
                    result.update(native_response(backplane, packed, max_tokens=12))
                evidence.write(json.dumps(result) + "\n")
                evidence.flush()
                print(result["id"], lane, values, result.get("greedy_response", ""), flush=True)
                scores.append(result)
    lanes = {row["lane"] for row in scores}
    report = {"scope": "paired synthetic color-order diagnostic; exact BF16 decoder",
              "gpu_uuid": gpu, "expert_banks_host_storage": layers,
              "processor_sha256": args.processor_sha256, "torch": torch.__version__,
              "prefer_first_color": {lane: sum(row["prefers_first_color"] for row in scores if row["lane"] == lane)
                                      for lane in sorted(lanes)},
              "clips_per_lane": len(fixtures), "peak_reserved_cuda_bytes": torch.cuda.max_memory_reserved()}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    if args.audio_fixtures is not None:
        with torch.inference_mode():
            results = audio_controls(backplane, composite, processor, args)
        (args.out / "audio_controls.json").write_text(json.dumps(results, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verified", type=Path, required=True)
    parser.add_argument("--fixtures", type=Path, required=True)
    parser.add_argument("--audio-fixtures", type=Path)
    parser.add_argument("--processor-sha256", required=True)
    parser.add_argument("--host-expert-layers", type=int, required=True)
    parser.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
