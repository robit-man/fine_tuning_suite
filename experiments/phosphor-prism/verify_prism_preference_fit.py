"""Audit a Prism intent-fit checkpoint and any finished adapter export on CPU."""

import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
from statistics import mean

from safetensors import safe_open
import torch


ARMS = ("sft", "dpo", "dpo-ln")


def finite_nonnegative(value):
    return type(value) in (int, float) and isfinite(value) and value >= 0


def audit_updates(arm, records, batches, training_ids, log):
    if not 0 < len(records) <= len(batches):
        raise ValueError("checkpoint does not cover a nonempty prefix of the scheduled updates")
    preference_examples = 0
    for index, (record, batch) in enumerate(zip(records, batches), 1):
        nll, preference = record["nll"], record["preference_loss"]
        if (record["step"] != index or len(set(batch)) != len(batch) or nll.keys() != set(batch)
                or not all(map(finite_nonnegative, (*nll.values(), record["gradient_norm"])))):
            raise ValueError(f"losses do not match scheduled update {index}")
        if arm == "sft":
            if preference:
                raise ValueError(f"supervised update {index} contains preference losses")
            continue
        if preference.keys() != nll.keys() or any(
            not finite_nonnegative(value) if name in training_ids else value is not None
            for name, value in preference.items()
        ):
            raise ValueError(f"preference losses do not match update {index}")
        preference_examples += sum(name in training_ids for name in batch)

    logged = []
    with log.open("rb") as stream:
        for line in stream:
            if line.startswith(b'{"arm": ') and line.endswith(b"\n"):
                row = json.loads(line)
                if row.pop("arm") == arm and row["step"] <= len(records):
                    logged.append(row)
    if logged != records:
        raise ValueError("checkpoint records differ from the logged optimizer updates")
    return preference_examples


def audit_optimizer(checkpoint, runtime, updates, learning_rate):
    optimizer, tensors = checkpoint["optimizer"], checkpoint["tensors"]
    groups, state = optimizer["param_groups"], optimizer["state"]
    targets = {f"{layer}.{side}" for layer in runtime["native_attention_adapter_targets"] for side in ("up", "down")}
    if not targets or tensors.keys() != targets or len(groups) != 1 or groups[0]["lr"] != learning_rate:
        raise ValueError("optimizer parameters differ from the admitted adapter targets or learning rate")
    param_ids = groups[0]["params"]
    if len(param_ids) != len(tensors) or len(set(param_ids)) != len(param_ids) or state.keys() != set(param_ids):
        raise ValueError("checkpoint has incomplete optimizer slots")
    for param_id, tensor in zip(param_ids, tensors.values(), strict=True):
        slot = state[param_id]
        if (slot["step"].shape != () or slot["step"].item() != updates or not torch.isfinite(tensor).all()
                or any(slot[key].shape != tensor.shape or not torch.isfinite(slot[key]).all()
                       for key in ("exp_avg", "exp_avg_sq")) or (slot["exp_avg_sq"] < 0).any()):
            raise ValueError("optimizer step, moments, or saved adapter parameter are invalid")
    for key in ("rng_cpu", "rng_cuda"):
        rng = checkpoint[key]
        if rng.dtype != torch.uint8 or rng.ndim != 1 or rng.numel() == 0:
            raise ValueError(f"checkpoint lacks valid {key} state")


def audit_export(directory, checkpoint, recipe, reference, validation_pairs):
    summary_bytes = (directory / "summary.json").read_bytes()
    summary = json.loads(summary_bytes)
    artifact_path = directory / "attention.safetensors"
    digest = sha256(artifact_path.read_bytes()).hexdigest()
    if (any(summary[key] != checkpoint[key] for key in ("recipe_sha256", "arm", "gpu"))
            or summary["updates"] != len(recipe["updates"]) or summary["adapter_sha256"] != digest):
        raise ValueError("summary and artifact differ from the final optimizer checkpoint")
    with safe_open(artifact_path, framework="pt", device="cpu") as artifact:
        metadata = artifact.metadata()
        tensors = checkpoint["tensors"]
        if (metadata["recipe_sha256"] != checkpoint["recipe_sha256"] or metadata["preference_arm"] != checkpoint["arm"]
                or set(artifact.keys()) != tensors.keys()):
            raise ValueError("exported adapter identity differs from the final optimizer checkpoint")
        for name, tensor in tensors.items():
            exported = artifact.get_tensor(name)
            if exported.dtype != tensor.dtype or not torch.equal(exported, tensor):
                raise ValueError(f"exported tensor differs from the final optimizer checkpoint: {name}")

    before, after = summary["validation_loss_before"], summary["validation_loss_after"]
    validation = set(recipe["validation"])
    if (before != {name: reference[name] for name in validation} or after.keys() != validation
            or not all(map(finite_nonnegative, after.values()))):
        raise ValueError("validation scores do not cover the exact frozen continuation set")

    def score(losses, ids):
        margins = [losses[f"{name}/rejected"] - losses[name] for name in ids]
        return {"pairs": len(ids), "chosen_scored_higher": sum(value > 0 for value in margins),
                "ties": margins.count(0), "mean_chosen_advantage_per_token": mean(margins)}

    by_intent = {}
    for name, intent in validation_pairs.items():
        by_intent.setdefault(intent, []).append(name)
    return {"adapter_sha256": digest, "summary_sha256": sha256(summary_bytes).hexdigest(),
            "heldout_typed": {"parent": score(before, validation_pairs), "adapter": score(after, validation_pairs),
                              "by_intent": {intent: {"parent": score(before, ids), "adapter": score(after, ids)}
                                            for intent, ids in sorted(by_intent.items())}}}


def audit(fit, packed, admission, arm, checkpoint_path, require_export):
    recipe_bytes = (fit / "recipe.json").read_bytes()
    manifest_bytes = (packed / "manifest.json").read_bytes()
    target_bytes = (packed / "preference-targets.jsonl").read_bytes()
    ready_bytes = (admission / "ready.json").read_bytes()
    reference_bytes = (fit / "reference.json").read_bytes()
    recipe, manifest, ready, reference = map(json.loads, (recipe_bytes, manifest_bytes, ready_bytes, reference_bytes))
    recipe_hash = sha256(recipe_bytes).hexdigest()
    gpu = ready["gpu_uuid"]
    runtime = ready["runtime"]
    if (not gpu.startswith("GPU-") or reference["gpu_uuid"] != gpu
            or ready["recipe_sha256"] != recipe_hash or reference["recipe_sha256"] != recipe_hash
            or recipe["manifest_sha256"] != sha256(manifest_bytes).hexdigest()
            or recipe["targets_sha256"] != sha256(target_bytes).hexdigest()
            or manifest["packed_sha256"] != recipe["targets_sha256"]
            or manifest["native_thinking"] != {"enable_thinking": True, "reasoning_effort": "low"}
            or runtime["native_reasoning_effort"] != "low"):
        raise ValueError("fit readiness, reference, and targets do not share the frozen native recipe")

    targets = [json.loads(line) for line in target_bytes.splitlines()]
    training = {row["id"] for row in targets if row["split"] == "train"}
    validation = {row["id"]: row["preferred_intent"] for row in targets if row["split"] == "validation"}
    reference = reference["nll"]
    expected_reference = {name + suffix for name in training | validation.keys() for suffix in ("", "/rejected")}
    expected_heldout = {name + suffix for name in validation for suffix in ("", "/rejected")}
    scheduled = Counter(name for batch in recipe["updates"] for name in batch)
    rehearsal = scheduled.keys() - training
    rehearsal_uses = sum(scheduled[name] for name in rehearsal)
    if (not validation or len(targets) != len(training) + len(validation) or training & validation.keys()
            or Counter(row["split"] for row in targets) != manifest["pairs_by_split"]
            or reference.keys() != expected_reference or not all(map(finite_nonnegative, reference.values()))
            or set(recipe["validation"]) != expected_heldout or len(recipe["validation"]) != len(expected_heldout)
            or any(scheduled[name] != recipe["epochs"] for name in training) or scheduled.keys() & expected_heldout
            or rehearsal_uses != 2 * len(recipe["updates"])
            or len(rehearsal) != min(rehearsal_uses, recipe["typed_rehearsal_items"])
            or any(not name.startswith("rehearsal/") for name in rehearsal)):
        raise ValueError("scheduled targets, held-out inventory, or parent scores differ from the packed split")

    directory = fit / arm
    checkpoint_bytes = (checkpoint_path or directory / "optimizer.pt").read_bytes()
    checkpoint = torch.load(BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
    if (checkpoint["recipe_sha256"], checkpoint["gpu"], checkpoint["arm"]) != (recipe_hash, gpu, arm):
        raise ValueError("checkpoint differs from the admitted arm, GPU, or recipe")
    records = checkpoint["records"]
    preference_examples = audit_updates(arm, records, recipe["updates"], training, admission / "broker.log")
    audit_optimizer(checkpoint, runtime, len(records), recipe["learning_rate"])
    complete = len(records) == len(recipe["updates"])
    exported = complete and (directory / "summary.json").is_file()
    if require_export and not exported:
        raise ValueError("completed export and held-out scores are required")
    return {"arm": arm, "gpu_uuid": gpu, "recipe_sha256": recipe_hash, "targets_sha256": recipe["targets_sha256"],
            "ready_sha256": sha256(ready_bytes).hexdigest(), "reference_sha256": sha256(reference_bytes).hexdigest(),
            "checkpoint_sha256": sha256(checkpoint_bytes).hexdigest(), "updates": len(records),
            "scheduled_updates": len(recipe["updates"]), "preference_examples_in_updates": preference_examples,
            "scheduled_distinct_rehearsal_targets": len(rehearsal), "available_rehearsal_targets": recipe["typed_rehearsal_items"],
            "adapter_tensors": len(checkpoint["tensors"]), "export_verified": exported,
            **(audit_export(directory, checkpoint, recipe, reference, validation) if exported else {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path)
    parser.add_argument("packed", type=Path)
    parser.add_argument("admission", type=Path)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Frozen optimizer checkpoint from the same arm")
    parser.add_argument("--require-export", action="store_true")
    args = parser.parse_args()
    result = audit(args.fit, args.packed, args.admission, args.arm, args.checkpoint, args.require_export)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
