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
from training_suite.models.qwen4_video_residuals import NATIVE_BASE_SCHEMA, SCHEMA, VideoResidualProjector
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


def pack_example(backplane, sample, video, *, supervised):
    history = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": sample.question}]}]
    return pack_video_rows(backplane, backplane.geometry, backplane.formatter, history, video, sample.grid, 2,
                           frame_count=sample.frame_count, response=sample.answer if supervised else None)


def project_example(backplane, projector, sample, *, supervised, layerwise=None):
    if projector is None:
        rows = sample.target
        residual = layerwise(sample.source.to(next(layerwise.parameters()).device)) if layerwise is not None else None
    else:
        source = sample.source.to(projector.weight.device)
        rows = projector(source)
        residual = layerwise(source) if layerwise is not None else None
    video = rows if residual is None else LayerwiseVideoRows(rows, residual)
    return pack_example(backplane, sample, video, supervised=supervised), rows


def answer_logits(backplane, packed):
    labels = packed.labels[0, 1:]
    positions = (labels != -100).nonzero().flatten()
    logits = backplane.model(inputs_embeds=packed.inputs_embeds, ple_input_ids=packed.input_ids,
                             position_ids=packed.position_ids, logits_to_keep=positions, use_cache=False).logits[0]
    return logits.float(), labels[positions]


@torch.no_grad()
def answer_teachers(backplane, projector, layerwise, items, *, color_projector):
    """Use native sign answers and the requested frozen color teacher."""
    backplane.model.eval()
    targets = {}
    stats = {kind: {"clips": 0, "tokens": 0, "argmax_agrees": 0} for kind in ("sign", "color")}
    for sample in items:
        student, _ = project_example(backplane, projector, sample, supervised=True, layerwise=layerwise)
        teacher, _ = project_example(backplane, color_projector if sample.kind == "color" else None,
                                     sample, supervised=True)
        if not all(torch.equal(getattr(student, key), getattr(teacher, key))
                   for key in ("input_ids", "position_ids", "labels")):
            raise ValueError("video teacher and student must use identical native answer prefixes")
        logits, labels = answer_logits(backplane, teacher)
        logp = logits.log_softmax(-1)
        if not torch.isfinite(logp).all():
            raise ValueError("nonfinite answer distribution in the frozen video teacher")
        targets[sample.frames_sha256] = (labels.cpu(), logp.cpu())
        record = stats[sample.kind]
        record["clips"] += 1
        record["tokens"] += labels.numel()
        record["argmax_agrees"] += int((labels == logits.argmax(-1)).sum())
    return targets, stats


def answer_distribution_loss(logits, labels, teacher):
    teacher_labels, teacher_logp = (tensor.to(logits.device) for tensor in teacher)
    if not torch.equal(labels, teacher_labels) or logits.shape != teacher_logp.shape:
        raise ValueError("native answer positions or vocabulary changed")
    return F.kl_div(logits.log_softmax(-1), teacher_logp, log_target=True, reduction="batchmean")


def losses(backplane, packed, rows, sample, teacher=None):
    logits, labels = answer_logits(backplane, packed)
    decision = answer_distribution_loss(logits, labels, teacher) if teacher is not None else None
    return F.cross_entropy(logits, labels), F.mse_loss(rows, sample.target.to(rows.device)), decision


@torch.no_grad()
def measure(backplane, projector, items, decode_budget, *, layerwise=None, teachers=None):
    groups = {}
    backplane.model.eval()
    for kind in ("sign", "color"):
        cohort = [sample for sample in items if sample.kind == kind]
        values = []
        for sample in cohort:
            packed, rows = project_example(backplane, projector, sample, supervised=True, layerwise=layerwise)
            with video_layer_residuals(backplane.model, packed):
                teacher = teachers[sample.frames_sha256] if teachers is not None else None
                values.append(losses(backplane, packed, rows, sample, teacher))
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
        groups[kind] = {"clips": len(values), "token_loss": sum(float(token) for token, _, _ in values) / len(values),
                        "feature_mse": sum(float(feature) for _, feature, _ in values) / len(values),
                        "exact_decodes": sum(row["exact"] for row in decodes), "decodes": decodes}
        if teachers is not None:
            groups[kind]["answer_kl"] = sum(float(decision) for _, _, decision in values) / len(values)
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


def broadcast_residual_target(reference, observed, streams):
    if reference.shape != observed.shape or reference.ndim != 2 or reference.shape[-1] % streams:
        raise ValueError("native decoder states disagree on visual rows or streams")
    return (reference - observed).reshape(reference.shape[0], streams, -1).mean(1)


def fit_decoder_alignment(backplane, projector, layerwise, train, heldout, indices, args, identity, start):
    from probe_prism_layer_states import visual_states

    @torch.no_grad()
    def states(sample, layer):
        native = pack_example(backplane, sample, sample.target, supervised=False)
        candidate, _ = project_example(backplane, projector, sample, supervised=False, layerwise=layerwise)
        if not torch.equal(native.input_ids, candidate.input_ids) or not torch.equal(native.position_ids, candidate.position_ids):
            raise ValueError("decoder alignment requires identical native prompt and rotary positions")
        return tuple(visual_states(backplane, packed, layers=(layer,), stop_after_capture=True)[0]
                     for packed in (native, candidate))

    @torch.no_grad()
    def metric(pairs):
        return sum(float((native - student).square().mean() / native.square().mean())
                   for native, student in pairs) / len(pairs)

    backplane.model.eval()
    streams = backplane.model.config.hc_count
    control = pack_example(backplane, heldout[0], heldout[0].target, supervised=False)
    expected = visual_states(backplane, control)
    captured = visual_states(backplane, control, stop_after_capture=True)
    if not all(torch.equal(full, partial) for full, partial in zip(expected, captured, strict=True)):
        raise RuntimeError("early decoder capture changed the native states")
    (args.out / "decoder-capture-control.json").write_text(json.dumps({
        "exact_full_vs_partial": True, "clip_sha256": heldout[0].frames_sha256, "layers": len(expected),
    }) + "\n")
    # The runtime adds one residual to every hyper-connection stream.
    # Averaging the teacher delta across streams is the least-squares target for that operation.
    width = layerwise.tap_width
    device = projector.weight.device
    for layer in range(start, len(layerwise.taps)):
        torch.manual_seed(7501 + layer)
        tap = layerwise.taps[layer]
        gram = torch.zeros((width, width), device=device)
        cross = torch.zeros((width, backplane.signature.hidden_width), device=device)
        for index in indices:
            sample = train[index]
            native, student = states(sample, layer)
            features = sample.source[:, (layer + 1) * width:(layer + 2) * width].to(device)
            target = broadcast_residual_target(native, student, streams).to(device)
            gram.addmm_(features.T, features)
            cross.addmm_(features.T, target)
        evaluation = [item for item in heldout if item.kind == "sign"][:8]
        before = metric([states(sample, layer) for sample in evaluation])
        gram.diagonal().add_(gram.diagonal().mean() * 0.25)
        cholesky = torch.linalg.cholesky(gram)
        whitened = torch.linalg.solve_triangular(cholesky, cross, upper=False)
        rank = tap[0].out_features
        left, scale, right = torch.svd_lowrank(whitened, q=min(rank + 8, *whitened.shape), niter=5)
        down = torch.linalg.solve_triangular(cholesky.T, left[:, :rank], upper=True)
        with torch.no_grad():
            tap[0].weight.copy_(down.T)
            tap[1].weight.copy_(right[:, :rank] * scale[:rank])
        after = metric([states(sample, layer) for sample in evaluation])
        if not all(torch.isfinite(parameter).all() for parameter in tap.parameters()):
            raise RuntimeError("decoder-state regression produced a nonfinite projection")
        row = {"layer": layer, "training_clips": len(indices), "validation_clips": len(evaluation),
               "initial_relative_mse": before, "adapted_relative_mse": after}
        record = args.out / f"decoder-alignment-layer-{layer}.json"
        record.write_text(json.dumps(row, indent=2) + "\n")
        temporary = args.out / "state.tmp"
        torch.save({"identity": identity, "step": layer + 1, "projector": layerwise.state_dict()}, temporary)
        temporary.replace(args.out / "state.pt")
        print(json.dumps(row), flush=True)
    return [json.loads((args.out / f"decoder-alignment-layer-{layer}.json").read_text())
            for layer in range(len(layerwise.taps))]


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
                      residual_layers=[0, 1, 2])
        if args.original_input_residual:
            recipe["base_visual_rows"] = "qwen4_original"
        else:
            recipe["base_projector_sha256"] = settings["projector_sha256"]
    if args.decoder_alignment:
        recipe.update(objective="reduced_rank_native_decoder_state_regression", layerwise_ridge_relative_penalty=0.25,
                      capture_code_sha256=sha(Path(__file__).with_name("probe_prism_layer_states.py")))
        del recipe["lr"]
    if args.answer_distillation:
        recipe.update(objective="native_answer_distribution_distillation", answer_kl_weight=0.75,
                      answer_teachers={"sign": "qwen4_original", "color": (
                          "qwen4_original" if args.original_input_residual and not args.distill_omni_color
                          else "inherited_omni")}, lr=3e-4)
        if args.distill_omni_color:
            recipe["color_teacher_projector_sha256"] = settings["projector_sha256"]
    recipe_path = args.out / "cohort.json"
    if args.resume and json.loads(recipe_path.read_text()) != recipe:
        raise ValueError("visual fit resume requires the pinned cohort, model profiles and schedule")
    if not args.resume:
        recipe_path.write_text(json.dumps(recipe, indent=2) + "\n")
    identity = sha(recipe_path)
    del donor, encode
    backplane.encode_video = None
    omni_projector = None
    if not args.original_input_residual or args.distill_omni_color:
        check_digest(settings["projector"], settings["projector_sha256"])
        tensors = load_file(settings["projector"], device="cuda:0")
        input_width = pooled_width * (1 + deepstack_count)
        if deepstack_count and tensors["weight"].shape[1] == pooled_width:
            if args.layerwise_rank is not None:
                raise ValueError("the layerwise control needs the exact deployed input projector dimensions")
            # Keep exactly the pooled projector's initial outputs while exposing all taps to training.
            tensors["weight"] = F.pad(tensors["weight"], (0, input_width - pooled_width))
        omni_projector = torch.nn.Linear(input_width, backplane.signature.hidden_width, device="cuda")
        omni_projector.load_state_dict(tensors)
    projector = None if args.original_input_residual else omni_projector
    layerwise = None
    trainable = projector
    if args.layerwise_rank is not None:
        torch.manual_seed(seed)
        if projector is not None:
            projector.requires_grad_(False)
        layerwise = VideoResidualProjector(pooled_width, backplane.signature.hidden_width,
                                           args.layerwise_rank, device="cuda")
        trainable = layerwise
    reference_metrics = None
    teachers = None
    if args.answer_distillation:
        if omni_projector is not None:
            omni_projector.requires_grad_(False)
        teachers, train_stats = answer_teachers(backplane, projector, layerwise, [train[index] for index in indices],
                                              color_projector=omni_projector)
        validation_teachers, heldout_stats = answer_teachers(backplane, projector, layerwise, heldout,
                                                           color_projector=omni_projector)
        teachers.update(validation_teachers)
        (args.out / "answer-teachers.json").write_text(json.dumps({"train": train_stats, "validation": heldout_stats},
                                                                  indent=2) + "\n")
        print(json.dumps({"status": "answer_distributions_ready", "train": train_stats, "validation": heldout_stats}),
              flush=True)
    opt = torch.optim.AdamW(trainable.parameters(), lr=recipe["lr"]) if not args.decoder_alignment else None
    start = 0
    if args.resume:
        state = torch.load(args.out / "state.pt", map_location="cpu", weights_only=True)
        if state["identity"] != identity:
            raise ValueError("visual fit state does not match the signed input cohort")
        trainable.load_state_dict(state["projector"])
        if opt is not None:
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
                raise RuntimeError("zero layerwise projections changed the baseline video prefill")
        initial = measure(backplane, projector, heldout, args.decode_budget, layerwise=layerwise, teachers=teachers)
        (args.out / "initial.json").write_text(json.dumps(initial, indent=2) + "\n")
    decoder_alignment = None
    if args.decoder_alignment:
        decoder_alignment = fit_decoder_alignment(backplane, projector, layerwise, train, heldout, indices,
                                                   args, identity, start)
    else:
        backplane.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for step, index in enumerate(indices[start:] if opt is not None else (), start=start + 1):
        backplane.model.train()
        opt.zero_grad(set_to_none=True)
        sample = train[index]
        packed, rows = project_example(backplane, projector, sample, supervised=True, layerwise=layerwise)
        with video_layer_residuals(backplane.model, packed):
            teacher = teachers[sample.frames_sha256] if teachers is not None else None
            token_loss, feature_mse, decision = losses(backplane, packed, rows, sample, teacher)
            loss = token_loss + recipe["feature_loss_scale"] * feature_mse
            if decision is not None:
                loss = loss + recipe["answer_kl_weight"] * decision
            loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(trainable.parameters(), 1.0, error_if_nonfinite=True))
        opt.step()
        row = {"update": step, "kind": train[index].kind, "token_loss": float(token_loss.detach()),
               "feature_mse": float(feature_mse.detach()), "grad_norm": grad}
        if decision is not None:
            row["answer_kl"] = float(decision.detach())
        if step % 8 == 0 or step == args.updates:
            temporary = args.out / "state.tmp"
            torch.save({"identity": identity, "step": step, "projector": trainable.state_dict(),
                        "optimizer": opt.state_dict()}, temporary)
            temporary.replace(args.out / "state.pt")
        with (args.out / "steps.jsonl").open("a") as log:
            log.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)
    if opt is not None:
        backplane.model.gradient_checkpointing_disable()
    final = measure(backplane, projector, heldout, args.decode_budget, layerwise=layerwise, teachers=teachers)
    artifact = args.out / ("layerwise_projector.safetensors" if layerwise is not None else "video_projector.safetensors")
    metadata = None
    if layerwise is not None:
        metadata = {"schema": NATIVE_BASE_SCHEMA if args.original_input_residual else SCHEMA,
                    "rank": str(args.layerwise_rank), "frame_size": str(frame_size), "cohort_sha256": identity,
                    "donor_index_sha256": source["donor_safetensors"]["index_sha256"],
                    "vision_shards": json.dumps(settings["shards"], sort_keys=True),
                    "base_config_sha256": sha(reference["model"] / "config.json"),
                    "base_index_sha256": sha(reference["model"] / "model.safetensors.index.json")}
        if args.original_input_residual:
            metadata.update(processor_sha256=settings["processor_sha256"],
                            preprocessor_sha256=settings["preprocessor_sha256"])
        else:
            metadata["projector_sha256"] = settings["projector_sha256"]
    temporary = artifact.with_suffix(".tmp")
    save_file({name: param.detach().cpu() for name, param in trainable.state_dict().items()}, temporary, metadata)
    temporary.replace(artifact)
    if layerwise is not None:
        if args.original_input_residual:
            settings.update(source="qwen4_with_omni_residuals")
            del settings["projector"], settings["projector_sha256"]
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
    if decoder_alignment is not None:
        report.update(scope="sequential reduced-rank regression to original Qwen4 visual decoder states",
                      decoder_alignment=decoder_alignment, updates=0, source_clips_per_layer=len(indices))
    if teachers is not None:
        report.update(scope="answer CE plus matched sign and color answer distributions",
                      answer_teachers=recipe["answer_teachers"], answer_kl_weight=recipe["answer_kl_weight"],
                      answer_teacher_receipt_sha256=sha(args.out / "answer-teachers.json"))
    if args.original_input_residual:
        report["base_visual_rows"] = recipe["base_visual_rows"]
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
    parser.add_argument("--original-input-residual", action="store_true",
                        help="Use original Qwen4 video rows as the base for the three Omni residuals")
    objective = parser.add_mutually_exclusive_group()
    objective.add_argument("--decoder-alignment", action="store_true",
                           help="Fit broadcast residuals to original Qwen4 decoder states at matched visual positions")
    objective.add_argument("--answer-distillation", action="store_true",
                           help="Distill native sign answers and preserve inherited color answer distributions")
    parser.add_argument("--distill-omni-color", action="store_true",
                        help="Use the inherited Omni color teacher in the original-row residual fit")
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
    if (args.decoder_alignment or args.answer_distillation) and args.layerwise_rank is None:
        parser.error("decoder alignment and answer distillation require --layerwise-rank")
    if args.original_input_residual and (args.layerwise_rank is None or args.decoder_alignment):
        parser.error("original-row transfer requires a supervised residual fit")
    if args.distill_omni_color and not (args.original_input_residual and args.answer_distillation):
        parser.error("the Omni color teacher switch requires original-row answer distillation")
    run(args)


if __name__ == "__main__":
    main()
