"""Measure the first public reply/tool decision of a sealed acoustic preference fit."""

import argparse
from dataclasses import replace
import json
from math import isfinite
import os
from pathlib import Path

from fit_ornith_intent_preferences import ARMS, write_json
from fit_prism_intent_preferences import plan
from fit_prism_receipt_adapter import answer_logits
from prism_spoken_intent_fit_data import acoustic_targets
from tool_horizon_recording import file_sha
from training_suite.models.qwen4_tool_adapter import load_attention_adapter


def frozen_validation(args):
    recipe_path = args.fit / "recipe.json"
    recipe = json.loads(recipe_path.read_text())
    for name in ("allocator_mib", "epochs", "seed", "learning_rate", "preference_weight"):
        setattr(args, name, recipe[name])
    args.beta = recipe["beta"]["dpo-ln"]
    args.branch_weight = recipe.get("branch_weight")
    args.public_sequence_weight = recipe.get("public_sequence_weight")
    rebuilt, targets, _, pairs = plan(args)
    if rebuilt != recipe:
        raise ValueError("the matched acoustic fit cannot be reproduced from its pinned inputs")
    held = [pair for pair in pairs if pair["split"] == "validation"]
    ids = [row["id"] for pair in held for row in targets[pair["id"]]]
    if not held or ids != recipe["validation"]:
        raise ValueError("the audio audit must cover the complete registered optimizer validation split")
    return file_sha(recipe_path), held, targets, recipe


def first_public_position(chosen, rejected, *, tool_token, preferred_intent):
    """Use the shared prefix and exactly one public supervised label."""
    import torch

    start = chosen.labels[0].ne(-100).nonzero(as_tuple=True)[0][0].item()
    alternate_start = rejected.labels[0].ne(-100).nonzero(as_tuple=True)[0][0].item()
    if (start <= 0 or start != alternate_start
            or not torch.equal(chosen.input_ids[:, :start], rejected.input_ids[:, :start])
            or not torch.equal(chosen.inputs_embeds[:, :start], rejected.inputs_embeds[:, :start])):
        raise ValueError("the two options must have identical pre-decision acoustic context")
    gold, alternate = (sample.labels[0, start].item() for sample in (chosen, rejected))
    if gold == alternate or (gold == tool_token, alternate == tool_token) != (
            preferred_intent == "action", preferred_intent == "non_action"):
        raise ValueError("the first public token does not distinguish the registered reply and action")
    sample = replace(chosen, input_ids=chosen.input_ids[:, :start + 1],
                     labels=chosen.labels[:, :start + 1], inputs_embeds=chosen.inputs_embeds[:, :start + 1])
    return sample, gold, alternate


def audit(args):
    import torch
    from training_suite.sophon_acoustic_session import INPUT_FRAME_BYTES
    from training_suite.sophon_native_server import (
        _DEFAULT_INPUT_FRAMES, _load_backplane, configure_scoped_cuda, load_native_acoustic_embedder, read_profile,
    )

    if not args.gpu.startswith("GPU-") or os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu:
        raise ValueError("the audit requires exactly its reserved CUDA GPU")
    recipe_sha, held, targets, recipe = frozen_validation(args)
    branch_fit = "branch_weight" in recipe
    checkpoints = ("public-branch",) if branch_fit else ARMS
    comparison = None
    if not branch_fit:
        comparison = json.loads((args.fit / "comparison.json").read_text())
        if comparison["recipe_sha256"] != recipe_sha or set(comparison["arms"]) != set(checkpoints):
            raise ValueError("the completed fit comparison and recipe do not match")
    arms = {"parent": None}
    for arm in checkpoints:
        directory = args.fit / arm
        summary_path = directory / "summary.json"
        summary = json.loads(summary_path.read_text())
        artifact = directory / "attention.safetensors"
        digest = file_sha(artifact)
        if (summary["recipe_sha256"] != recipe_sha or summary["adapter_sha256"] != digest or summary["arm"] != arm
                or (comparison and file_sha(summary_path) != comparison["arms"][arm]["summary_sha256"])):
            raise ValueError(f"unverified attention checkpoint for {arm}")
        arms[arm] = (artifact, digest)

    configure_scoped_cuda(args.memory_mib)
    profile = read_profile(args.profile)
    backplane, runtime = _load_backplane(profile, None)
    embed, donor = load_native_acoustic_embedder(profile, backplane.signature.hidden_width)
    max_samples = profile.get("max_input_frames", _DEFAULT_INPUT_FRAMES) * INPUT_FRAME_BYTES // 2
    acoustic = acoustic_targets(backplane, embed, args.audio, held, targets, max_samples)
    del embed
    tool_token, = backplane.tokenizer.tokenize_segment("<tool_call>", allow_special=True)
    prepared = []
    for pair in held:
        ids = [row["id"] for row in targets[pair["id"]]]
        branch = first_public_position(*(acoustic[identity] for identity in ids),
                                       tool_token=tool_token, preferred_intent=pair["preferred_intent"])
        prepared.append((pair["id"], pair["preferred_intent"], *branch))
    write_json(args.ready_file, {"recipe_sha256": recipe_sha, "gpu_uuid": args.gpu, "pairs": len(held)})

    rows = []
    for arm, checkpoint in arms.items():
        if checkpoint:
            artifact, digest = checkpoint
            load_attention_adapter(backplane.model, profile["model"], artifact, digest,
                                   replace_targets=runtime["native_attention_adapter_targets"])
        with torch.inference_mode():
            for identity, intent, sample, gold, alternate in prepared:
                logits, labels = answer_logits(backplane, sample)
                if labels.tolist() != [gold]:
                    raise ValueError("the readout must score only the first public label")
                scores = logits[0]
                margin = (scores[gold] - scores[alternate]).item()
                if not isfinite(margin):
                    raise ValueError(f"nonfinite branch margin for {identity} in {arm}")
                rows.append({"id": identity, "intent": intent, "arm": arm, "preferred_token": gold,
                             "alternate_token": alternate, "preferred_minus_alternate_logit": margin,
                             "top_token": scores.argmax().item(),
                             "tool_rank": 1 + (scores > scores[tool_token]).sum().item(),
                             "tool_probability": scores.log_softmax(dim=0)[tool_token].exp().item()})
                print(json.dumps({"phase": "branch_readout", "done": len(rows), "total": len(held) * len(arms)}),
                      flush=True)
    write_json(args.out, {"scope": "Teacher-forced first public token after the registered reasoning boundary",
                          "recipe_sha256": recipe_sha, "gpu_uuid": args.gpu, "tool_token": tool_token,
                          "parent_adapter_sha256": runtime["native_attention_adapter_sha256"],
                          "candidate_adapter_sha256": {arm: arms[arm][1] for arm in checkpoints},
                          "acoustic_encoder": donor, "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
                          "held_cases": len(held), "rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("profile", "packed", "audio", "caller-screen", "fit", "ready-file", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    audit(parser.parse_args())
