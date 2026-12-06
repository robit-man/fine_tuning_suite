"""Fit the native Omni video projection to Qwen4 answer tokens and visual features."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
from threading import Event

from PIL import Image
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from fit_prism_video_projector import sha, synthetic_clip, TRAIN_SEED, EVAL_SEED, COLORS
from native_tool_holdout import normalized
from prism_sign_curriculum import sign_clips
from training_suite.models.qwen4_video_backplane import (
    LayerwiseVideoRows, bind_video_encoder, check_digest, load_omni_video_encoder, pack_video_rows,
    video_deepstack_count, video_layer_residuals,
)
from training_suite.models.qwen4_video_residuals import SCHEMA, VideoResidualProjector
from training_suite.sophon_native_server import _load_backplane, configure_scoped_cuda, read_profile
from training_suite.training.feature_alignment import fit_affine_ridge


@dataclass(frozen=True)
class Example:
    frames_sha256: str
    kind: str
    question: str
    answer: str
    source: torch.Tensor
    target: torch.Tensor
    grid: torch.Tensor
    frame_count: int


def samples(font, train, *, frame_size, paired_order):
    import numpy as np

    prompts = ("Read both signs in the order they appear.", "What does the first sign say?", "Read the last sign.")
    count = (48 if train else 16) if paired_order else None
    for i, (frames, record) in enumerate(sign_clips(font, train=train, frame_size=frame_size, count=count)):
        question = prompts[i % 3]
        names = record["venues"]
        versions = [(frames, names)]
        if paired_order:
            middle = len(frames) // 2
            versions.append((np.concatenate((frames[middle:], frames[:middle])), names[::-1]))
        for video, order in versions:
            venues = [name.title() for name in order]
            answer = (f"{venues[0]}; then {venues[1]}", venues[0], venues[1])[i % 3]
            digest = hashlib.sha256(video.tobytes()).hexdigest()
            yield video, "sign", question, answer, digest, order
    rng = np.random.default_rng(TRAIN_SEED if train else EVAL_SEED)
    for _ in range(32 if train else 12):
        colors = tuple(rng.choice(list(COLORS), size=2, replace=False).tolist())
        frames = synthetic_clip(rng, "train" if train else "held_out", colors, frame_size=frame_size)
        yield frames, "color", "What color appears first?", colors[0], hashlib.sha256(frames.tobytes()).hexdigest(), []


def encode_cohort(font, train, donor, original, *, frame_size, paired_order):
    items, venues = [], set()
    for frames, kind, question, answer, digest, shown in samples(
        font, train, frame_size=frame_size, paired_order=paired_order,
    ):
        images = [Image.fromarray(frame) for frame in frames]
        source, source_grid = donor(images)
        target, target_grid = original(images)
        if not torch.equal(source_grid, target_grid) or source.shape[0] != target.shape[0]:
            raise ValueError("native visual towers disagreed on the ordered clip grid")
        items.append(Example(digest, kind, question, answer, source.detach().to("cpu", torch.float32),
                             target.detach().to("cpu", torch.float32), source_grid.cpu(), len(images)))
        venues.update(shown)
    return items, venues


def project_example(backplane, projector, sample, *, supervised, layerwise=None):
    source = sample.source.to(projector.weight.device)
    rows = projector(source)
    video = rows if layerwise is None else LayerwiseVideoRows(rows, layerwise(source))
    history = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": sample.question}]}]
    packed = pack_video_rows(backplane, backplane.geometry, backplane.formatter, history, video, sample.grid, 2,
                             frame_count=sample.frame_count, response=sample.answer if supervised else None)
    return packed, rows


def losses(backplane, packed, rows, sample):
    labels = packed.labels[0, 1:]
    positions = (labels != -100).nonzero().flatten()
    logits = backplane.model(inputs_embeds=packed.inputs_embeds, ple_input_ids=packed.input_ids,
                             position_ids=packed.position_ids, logits_to_keep=positions, use_cache=False).logits[0]
    return F.cross_entropy(logits.float(), labels[positions]), F.mse_loss(rows, sample.target.to(rows.device))


@torch.no_grad()
def measure(backplane, projector, items, decode_budget, *, layerwise=None):
    groups = {}
    backplane.model.eval()
    for kind in ("sign", "color"):
        cohort = [sample for sample in items if sample.kind == kind]
        values = []
        for sample in cohort:
            packed, rows = project_example(backplane, projector, sample, supervised=True, layerwise=layerwise)
            with video_layer_residuals(backplane.model, packed):
                values.append(losses(backplane, packed, rows, sample))
        decodes = []
        for sample in cohort[:8]:
            packed, _ = project_example(backplane, projector, sample, supervised=False, layerwise=layerwise)
            tokens, complete = backplane.generate_token_ids(packed, max_new_tokens=decode_budget, cancelled=Event())
            try:
                parsed = backplane.parse_assistant_ids(tokens, backplane.tokenizer)
            except ValueError:
                parsed = {"content": "", "tool_calls": []}
            text = parsed["content"] or ""
            decodes.append({"frames_sha256": sample.frames_sha256, "answer": sample.answer, "predicted": text,
                            "complete": complete,
                            "exact": complete and not parsed["tool_calls"] and normalized(text) == normalized(sample.answer)})
        groups[kind] = {"clips": len(values), "token_loss": sum(float(token) for token, _ in values) / len(values),
                        "feature_mse": sum(float(feature) for _, feature in values) / len(values),
                        "exact_decodes": sum(row["exact"] for row in decodes), "decodes": decodes}
    return groups


def sampled_updates(items, updates, seed, *, paired_order):
    rng = random.Random(seed)
    if not paired_order:
        return rng.sample(range(len(items)), updates)
    signs = [i for i, item in enumerate(items) if item.kind == "sign"]
    colors = [i for i, item in enumerate(items) if item.kind == "color"]
    pairs = list(zip(signs[::2], signs[1::2], strict=True))
    if any(items[a].question != items[b].question or items[a].answer == items[b].answer for a, b in pairs):
        raise ValueError("paired visual scheduling needs intact opposite-order questions")
    minimum = (max(0, updates - len(colors)) + 1) // 2
    maximum = min(len(pairs), updates // 2)
    if minimum > maximum:
        raise ValueError("the update budget cannot preserve whole sign pairs")
    pair_count = max(minimum, min(maximum, round(updates * len(pairs) / len(items))))
    blocks = rng.sample(pairs, pair_count)
    blocks.extend((index,) for index in rng.sample(colors, updates - 2 * pair_count))
    rng.shuffle(blocks)
    return [i for block in blocks for i in block]


def run(args):
    reference = read_profile(args.original_profile)
    source = read_profile(args.donor_profile)
    if (reference["model"] != source["model"] or reference["prism_video"]["source"] != "qwen4_original"
            or source["prism_video"].get("source", "qwen3_omni_projected") != "qwen3_omni_projected"
            or "adapter" in reference["qwen4"]):
        raise ValueError("video fit needs matching original and projected profiles with a frozen Qwen4 model")
    check_digest(args.font, args.font_sha256)
    check_digest(args.eval_font, args.eval_font_sha256)
    check_digest(args.venue_holdout, args.venue_holdout_sha256)
    geometry = json.loads(args.venue_holdout.read_text())
    test_names = {case["target"] for case in geometry["cases"] if case.get("target")}
    frame_size = reference["prism_video"]["frame_size"]
    if source["prism_video"]["frame_size"] != frame_size:
        raise ValueError("paired tower alignment requires the same fixed raster on both profiles")
    configure_scoped_cuda(args.cuda_memory_limit_mib)
    backplane, runtime = _load_backplane(reference, None)
    settings = source["prism_video"]
    _, donor, processor, count = load_omni_video_encoder(settings, source["donor_config"], source["donor_safetensors"],
                                                       backplane.geometry.config.vision_config, device="cuda:0")
    deepstack_count = video_deepstack_count(donor, settings)
    if args.layerwise_rank is not None and (deepstack_count != 3 or "layerwise_projector" in settings):
        raise ValueError("layerwise fitting needs an untouched profile with exactly three native Omni taps")
    encode = bind_video_encoder(donor, processor, "cuda:0", deepstack_count=deepstack_count, frame_size=frame_size)
    pooled_width = donor.config.out_hidden_size
    if not args.resume:
        args.out.mkdir(mode=0o700)
    (args.out / "ready.json").write_text(json.dumps({"gpu": os.environ["CUDA_VISIBLE_DEVICES"], "native_vision_tensors": count}))
    options = {"frame_size": frame_size, "paired_order": args.paired_order}
    train, names = encode_cohort(args.font, True, encode, backplane.encode_video, **options)
    heldout, withheld = encode_cohort(args.eval_font, False, encode, backplane.encode_video, **options)
    print(json.dumps({"status": "features_ready", "frame_size": frame_size, "train_clips": len(train),
                      "validation_clips": len(heldout)}), flush=True)
    if names & withheld or test_names & (names | withheld) or {row.frames_sha256 for row in train} & {row.frames_sha256 for row in heldout}:
        raise ValueError("related visual examples overlap across training, validation and the frozen AV suite")
    clip_manifest = {split: [{"frames_sha256": item.frames_sha256, "kind": item.kind, "question": item.question,
                             "answer": item.answer} for item in rows] for split, rows in (("train", train), ("validation", heldout))}
    seed = 7501
    indices = sampled_updates(train, args.updates, seed, paired_order=args.paired_order)
    recipe = {"train": clip_manifest["train"], "validation": clip_manifest["validation"],
              "source_profile_sha256": sha(args.donor_profile), "original_profile_sha256": sha(args.original_profile),
              "code_sha256": sha(Path(__file__)), "venue_holdout_sha256": args.venue_holdout_sha256,
              "seed": seed, "lr": 3e-5, "feature_loss_scale": 15, "updates": args.updates, "update_indices": indices,
              "frame_size": frame_size, "paired_order": args.paired_order, "decode_budget": args.decode_budget,
              "feature_initializer": args.feature_initializer,
              "relative_ridge_penalty": 0.5,
              "video_feature_layout": settings.get("features", "pooler"), "native_deepstack_taps": deepstack_count}
    if args.layerwise_rank is not None:
        recipe.update(layerwise_rank=args.layerwise_rank, lr=5e-4, feature_loss_scale=0,
                      residual_layers=[0, 1, 2], base_projector_sha256=settings["projector_sha256"])
    recipe_path = args.out / "cohort.json"
    if args.resume and json.loads(recipe_path.read_text()) != recipe:
        raise ValueError("visual fit resume requires the pinned cohort, model profiles and schedule")
    if not args.resume:
        recipe_path.write_text(json.dumps(recipe, indent=2) + "\n")
    identity = sha(recipe_path)
    del donor, encode
    backplane.encode_video = None
    check_digest(settings["projector"], settings["projector_sha256"])
    tensors = load_file(settings["projector"], device="cuda:0")
    input_width = pooled_width * (1 + deepstack_count)
    old_width = tensors["weight"].shape[1]
    if deepstack_count and old_width == pooled_width:
        if args.layerwise_rank is not None:
            raise ValueError("the layerwise control needs the exact deployed input projector dimensions")
        # Keep exactly the pooled projector's initial outputs while exposing all taps to training.
        tensors["weight"] = F.pad(tensors["weight"], (0, input_width - old_width))
    projector = torch.nn.Linear(input_width, backplane.signature.hidden_width, device="cuda")
    projector.load_state_dict(tensors)
    layerwise = None
    trainable = projector
    if args.layerwise_rank is not None:
        torch.manual_seed(seed)
        projector.requires_grad_(False)
        layerwise = VideoResidualProjector(pooled_width, backplane.signature.hidden_width,
                                           args.layerwise_rank, device="cuda")
        trainable = layerwise
    reference_metrics = None
    opt = torch.optim.AdamW(trainable.parameters(), lr=recipe["lr"])
    start = 0
    if args.resume:
        state = torch.load(args.out / "state.pt", map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("visual fit state does not match the signed input cohort")
        trainable.load_state_dict(state["projector"])
        opt.load_state_dict(state["optimizer"])
        start = state["step"]
        initial = json.loads((args.out / "initial.json").read_text())
        if args.feature_initializer == "ridge":
            reference_metrics = json.loads((args.out / "reference.json").read_text())
    else:
        if args.feature_initializer == "ridge":
            reference_metrics = measure(backplane, projector, heldout, args.decode_budget)
            (args.out / "reference.json").write_text(json.dumps(reference_metrics, indent=2) + "\n")
            with torch.no_grad():
                source_rows = torch.cat([item.source for item in train]).to("cuda:0")
                target_rows = torch.cat([item.target for item in train]).to("cuda:0")
                weight, bias = fit_affine_ridge(source_rows, target_rows, relative_penalty=recipe["relative_ridge_penalty"])
                if not torch.isfinite(weight).all() or not torch.isfinite(bias).all():
                    raise RuntimeError("nonfinite matched-grid affine initializer")
                projector.weight.copy_(weight.T)
                projector.bias.copy_(bias)
            del source_rows, target_rows, weight, bias
            save_file({name: param.detach().cpu() for name, param in projector.state_dict().items()},
                      args.out / "ridge_initializer.safetensors")
        if layerwise is not None:
            with torch.inference_mode():
                sample = heldout[0]
                plain, _ = project_example(backplane, projector, sample, supervised=False)
                zero, _ = project_example(backplane, projector, sample, supervised=False, layerwise=layerwise)
                exact = torch.equal(backplane.prefill(plain).logits, backplane.prefill(zero).logits)
            (args.out / "zero-control.json").write_text(json.dumps({"last_logits_exact": exact,
                "frames_sha256": sample.frames_sha256, "positions": zero.visual_positions.numel()}) + "\n")
            if not exact:
                raise RuntimeError("zero layerwise projections changed the inherited image prefill")
        initial = measure(backplane, projector, heldout, args.decode_budget, layerwise=layerwise)
        (args.out / "initial.json").write_text(json.dumps(initial, indent=2) + "\n")
    backplane.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for step, index in enumerate(indices[start:], start=start + 1):
        backplane.model.train()
        opt.zero_grad(set_to_none=True)
        sample = train[index]
        packed, rows = project_example(backplane, projector, sample, supervised=True, layerwise=layerwise)
        with video_layer_residuals(backplane.model, packed):
            token_loss, feature_mse = losses(backplane, packed, rows, sample)
            (token_loss + recipe["feature_loss_scale"] * feature_mse).backward()
        grad = float(torch.nn.utils.clip_grad_norm_(trainable.parameters(), 1.0, error_if_nonfinite=True))
        opt.step()
        row = {"update": step, "kind": train[index].kind, "token_loss": float(token_loss.detach()),
               "feature_mse": float(feature_mse.detach()), "grad_norm": grad}
        if step % 8 == 0 or step == args.updates:
            temporary = args.out / "state.tmp"
            torch.save({"identity": identity, "step": step, "projector": trainable.state_dict(),
                        "optimizer": opt.state_dict()}, temporary)
            temporary.replace(args.out / "state.pt")
        with (args.out / "steps.jsonl").open("a") as log:
            log.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
    backplane.model.gradient_checkpointing_disable()
    final = measure(backplane, projector, heldout, args.decode_budget, layerwise=layerwise)
    artifact = args.out / ("layerwise_projector.safetensors" if layerwise is not None else "video_projector.safetensors")
    metadata = None
    if layerwise is not None:
        metadata = {"schema": SCHEMA, "rank": str(args.layerwise_rank), "frame_size": str(frame_size),
                    "projector_sha256": settings["projector_sha256"], "cohort_sha256": identity,
                    "donor_index_sha256": source["donor_safetensors"]["index_sha256"],
                    "vision_shards": json.dumps(settings["shards"], sort_keys=True),
                    "base_config_sha256": sha(reference["model"] / "config.json"),
                    "base_index_sha256": sha(reference["model"] / "model.safetensors.index.json")}
    temporary = artifact.with_suffix(".tmp")
    save_file({name: param.detach().cpu() for name, param in trainable.state_dict().items()}, temporary, metadata)
    temporary.replace(artifact)
    if layerwise is not None:
        settings.update(layerwise_projector=artifact.resolve(), layerwise_projector_sha256=sha(artifact))
        (args.out / "candidate-profile.json").write_text(json.dumps(source, indent=2, default=str) + "\n")
    scope = ("masked answer CE with frozen input projection and three trained visual residuals" if layerwise is not None
             else "masked answer CE plus frozen Qwen4 vision MSE; held-out synthetic sign and color controls")
    report = {"scope": scope, "artifact": artifact.name,
              "runtime": runtime, "cohort_sha256": sha(args.out / "cohort.json"), "source_profile_sha256": sha(args.donor_profile),
              "original_profile_sha256": sha(args.original_profile), "artifact_sha256": sha(artifact),
              "video_feature_layout": recipe["video_feature_layout"], "native_deepstack_taps": deepstack_count,
              "updates": args.updates, "reference": reference_metrics, "initial": initial, "final": final,
              "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved()}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original-profile", "donor-profile", "font", "eval-font", "venue-holdout", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("font", "eval-font", "venue-holdout"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--updates", type=int, default=32)
    parser.add_argument("--cuda-memory-limit-mib", type=int, required=True)
    parser.add_argument("--feature-initializer", choices=("profile", "ridge"), default="profile")
    parser.add_argument("--layerwise-rank", type=int, help="Fit three residual projections with the input projector frozen")
    parser.add_argument("--paired-order", action="store_true",
                        help="Reverse every sign clip with the same question and updated target order")
    parser.add_argument("--decode-budget", type=int, default=48)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 0 < args.updates <= 128:
        parser.error("choose between 1 and 128 updates for the frozen fit")
    if not 0 < args.decode_budget <= 256:
        parser.error("choose a decode budget from 1 to 256 tokens")
    if args.layerwise_rank is not None and (not 0 < args.layerwise_rank <= 256 or args.feature_initializer != "profile"):
        parser.error("layerwise fitting requires a rank from 1 to 256 and the original input projection")
    run(args)


if __name__ == "__main__":
    main()
