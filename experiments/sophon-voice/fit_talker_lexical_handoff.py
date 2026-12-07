"""Fit a local Talker output update on verified native handoff targets."""

import argparse
import importlib
import os
from pathlib import Path
from random import Random
import sys

from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json
from fit_shared_talker import Projection, native_hidden, verify_capture_model
from stream_talker_lexical_handoff import LEXICAL_TOKENS
from training_suite.training.sophon_voice.audit import _verified_sources


def training_rows(args, spec, compiler, model, tokenizer):
    replay = read_pinned(args.source / "render/manifest.json", args.replay_sha256)
    if replay["lexical_tokens"] != LEXICAL_TOKENS:
        raise ValueError("the fitted and runtime lexical scope must match")
    scores = read_pinned(args.source / "handoff-scores.json", args.scores_sha256)
    captured = read_pinned(args.source / "capture/summary.json", replay["capture_sha256"])
    by_case = {row["id"]: row for row in scores["cases"]}
    by_capture = {row["id"]: row for row in captured["rows"]}
    tail = model.fm.U[:, model.fm.K:].detach().float()
    groups = {"train": [], "dev": []}
    for case in replay["rows"]:
        if case["split"] not in groups or not case["mapped"]:
            continue
        key = case["id"]
        label = by_case[key]
        if label["split"] != case["split"] or not label["mapped"]:
            raise ValueError("fit needs the same selection in the original native renderer")
        if not label["arms"]["output-head-clock"]["both_first"]:
            continue
        cue = by_capture[case["breath"]]
        source = args.source / "capture" / f"{cue['id']}.safetensors"
        target = args.source / "render" / case["target_file"]
        if digest(source) != cue["latent_sha256"] or digest(target) != case["target_sha256"]:
            raise ValueError(f"native frame source or target changed for {key}")
        inputs = load_file(source, device="cuda")
        aligned = load_file(target, device="cuda")
        stock = inputs["frames"].float()
        mask = aligned["mask"]
        clock = cue["text_alignment"]
        if (mask.shape != (len(stock),) or not mask.any()
                or not torch.equal(stock[~mask], aligned["output_head"][~mask])):
            raise ValueError(f"target edited frames outside the assigned handoff for {key}")
        hidden, _ = native_hidden(stock, clock, clock["pre_step_cursors"], spec, compiler,
                                  model, tokenizer, text_memory=inputs["text_memory"],
                                  condition=inputs.get("text_condition"))
        residual = (aligned["output_head"][mask] - stock[mask]) @ tail
        groups[case["split"]].append((key, hidden[mask].contiguous(), residual.contiguous()))
    if min(map(len, groups.values())) < 3:
        raise ValueError("the handoff fit needs separate admitted training and development data")
    return groups, tail


@torch.no_grad()
def validate(projection, groups):
    results = {}
    for key, hidden, target in groups:
        response = projection(hidden) if projection is not None else torch.zeros_like(target)
        results[key] = float(F.mse_loss(response, target))
    return results


def fit(args, groups, tail, contract):
    _, sample, target = groups["train"][0]
    projection = Projection(sample.shape[-1], target.shape[-1], args.rank).cuda()
    optimizer = torch.optim.AdamW(projection.parameters(), lr=args.rate)
    baseline = validate(None, groups["dev"])
    best, epochs = None, []
    for epoch in range(args.epochs):
        rows = list(groups["train"])
        Random(args.seed + epoch).shuffle(rows)
        for _, hidden, desired in rows:
            optimizer.zero_grad(set_to_none=True)
            prediction = projection(hidden)
            loss = F.mse_loss(prediction, desired) + .02 * prediction.square().mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(projection.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        score = validate(projection, groups["dev"])
        metric = sum(score.values()) / len(score)
        epochs.append({"epoch": epoch + 1, "mean_development_mse": metric, "by_case": score})
        if best is None or metric < best[0]:
            with torch.no_grad():
                best = (metric, epoch + 1, {"down": projection.down.weight.detach().cpu().clone(),
                                           "up": (tail @ projection.up.weight).cpu().contiguous()})
        print("epoch", epoch + 1, "development_mse", metric, flush=True)
    if best[0] >= sum(baseline.values()) / len(baseline):
        raise RuntimeError("the shared output update did not improve the frozen-frame validation target")
    if not all(torch.isfinite(weight).all() and torch.count_nonzero(weight) for weight in best[2].values()):
        raise RuntimeError("the exported handoff weights are empty or nonfinite")
    path = args.out / "handoff.safetensors"
    save_file(best[2], path)
    write_json(args.out / "summary.json", {**contract, "zero_development_mse_by_case": baseline,
                                             "epochs": epochs, "selected_epoch": best[1],
                                             "adapter_sha256": digest(path),
                                             "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2})


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise RuntimeError("the lexical handoff fit needs the exact broker GPU")
    capacity = torch.cuda.get_device_properties(0).total_memory
    if not 0 < args.memory_mib * 1024**2 <= capacity:
        raise ValueError("invalid fit memory cap")
    torch.cuda.set_per_process_memory_fraction(args.memory_mib * 1024**2 / capacity)
    torch.manual_seed(args.seed)
    audit = read_pinned(args.audit, args.audit_sha256)
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("the lexical fit uses a different native release")
    verify_capture_model(args.model, audit, None)
    os.environ.update(SOPHON_MODEL_DIR=str(args.model.resolve()), HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    spec = importlib.import_module("talker220_model")
    compiler = importlib.import_module("talker220_engine")
    args.out.mkdir(mode=0o700)
    model, tokenizer = spec.load(str(args.model), "cuda")
    model.eval().requires_grad_(False)
    (args.out / "ready").touch()
    groups, tail = training_rows(args, spec, compiler, model, tokenizer)
    del model
    torch.cuda.empty_cache()
    contract = {"scope": "Teacher-forced low rank update in the output-head coordinates retained by native flow.",
                "audit_sha256": args.audit_sha256, "replay_sha256": args.replay_sha256,
                "scores_sha256": args.scores_sha256, "voice_sha256": audit["conditioning"]["sha256"],
                "base_talker_sha256": audit["assets"]["talker220/model.safetensors"]["sha256"],
                "lexical_tokens": LEXICAL_TOKENS,
                "training_cases": [item[0] for item in groups["train"]],
                "development_cases": [item[0] for item in groups["dev"]],
                "seed": args.seed, "rank": args.rank, "rate": args.rate}
    write_json(args.out / "contract.json", contract)
    fit(args, groups, tail, contract)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "audit", "upstream", "model", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("audit", "replay", "scores"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--rate", type=float, default=.001)
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()
    if not 1 <= args.epochs <= 12 or not 1 <= args.rank <= 64 or not 0 < args.rate <= .01:
        parser.error("invalid handoff training budget")
    run(args)
