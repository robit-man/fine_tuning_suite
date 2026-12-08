"""Fit a native Ornith development adapter on literal argument and receipt targets."""

import argparse
from collections import Counter, defaultdict
from fcntl import LOCK_EX, LOCK_NB, flock
import json
from pathlib import Path
from random import Random

from fit_ornith_speech_acts import read_rows, train
from tool_horizon_recording import file_sha


def frozen_rows(path, expected_sha):
    if file_sha(path) != expected_sha:
        raise ValueError("the native argument targets changed")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    groups = {}
    variants = defaultdict(set)
    for row in rows:
        name, stage, group, split = (row[key] for key in ("id", "target", "group_id", "split"))
        variant = name.rsplit("-", 1)[-1]
        if (split not in {"train", "validation"} or groups.setdefault(group, split) != split
                or variant not in {"direct", "corrected", "quoted"} or stage in variants[(group, variant)]
                or not 0 < row["assistant_target_start"] < len(row["input_ids"])):
            raise ValueError(f"invalid or overlapping native argument target: {name}/{stage}")
        variants[(group, variant)].add(stage)
        row["id"] = f"{name}/{stage}"
    for group in groups:
        direct = variants[(group, "direct")]
        if (direct not in ({"first", "close"}, {"first", "action", "close"})
                or variants[(group, "corrected")] != direct or variants[(group, "quoted")] != {"conversation"}):
            raise ValueError(f"the grouped native argument targets are incomplete: {group}")
    return rows


def schedule(rows, rehearsal, epochs, seed):
    train_groups = defaultdict(list)
    evaluation = []
    for row in rows:
        if row["split"] == "train":
            train_groups[row["group_id"]].append(row)
        else:
            evaluation.append(row)
    if not train_groups or not evaluation or not rehearsal or any(row["split"] != "train" for row in rehearsal):
        raise ValueError("the literal-argument fit needs disjoint training, validation, and typed rehearsal")
    random = Random(seed)
    typed = random.sample(rehearsal, len(rehearsal))
    updates = []
    for _ in range(epochs):
        for group in random.sample(sorted(train_groups), len(train_groups)):
            offset = 2 * len(updates)
            updates.append([*train_groups[group], typed[offset % len(typed)], typed[(offset + 1) % len(typed)]])
    return updates, evaluation


def balanced_variant_weights(updates):
    """Give the three speech acts equal weight within each literal-argument group."""
    weights = []
    for batch in updates:
        # The last two targets are the independently scheduled typed rehearsal.
        literal = batch[:-2]
        variants = [row["id"].split("/", 1)[0].rsplit("-", 1)[-1] for row in literal]
        counts = Counter(variants)
        if set(counts) != {"direct", "corrected", "quoted"}:
            raise ValueError("balanced variant loss requires all three speech acts")
        mass = len(literal) / len(counts)
        weights.append([*(mass / counts[variant] for variant in variants), 1.0, 1.0])
    return weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("packed", "rehearsal", "snapshot", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("packed-sha256", "rehearsal-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=831017)
    parser.add_argument("--allocator-mib", type=int, default=46_000)
    parser.add_argument("--target-logits-only", action="store_true",
                        help="Project only native positions that predict unmasked assistant targets")
    parser.add_argument("--balance-variants", action="store_true",
                        help="Give direct, corrected and quoted speech equal literal-argument loss weight")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or not 0 < args.learning_rate < 1 or args.allocator_mib < 1:
        parser.error("epochs, learning rate, and allocator memory must be positive")
    targets = frozen_rows(args.packed, args.packed_sha256)
    rehearsal = read_rows(args.rehearsal, args.rehearsal_sha256)
    updates, evaluation = schedule(targets, rehearsal, args.epochs, args.seed)
    weights = balanced_variant_weights(updates) if args.balance_variants else None
    recipe = {"packed_sha256": args.packed_sha256, "rehearsal_sha256": args.rehearsal_sha256,
              "model_snapshot": str(args.snapshot.resolve(strict=True)),
              "chat_template_sha256": file_sha(args.snapshot / "chat_template.jinja"),
              "tokenizer_sha256": file_sha(args.snapshot / "tokenizer.json"),
              "implementation_sha256": {name: file_sha(Path(__file__).with_name(name)) for name in (
                  Path(__file__).name, "fit_ornith_speech_acts.py", "probe_ornith_lora.py")},
              "epochs": args.epochs, "seed": args.seed, "learning_rate": args.learning_rate,
              "allocator_mib": args.allocator_mib, "updates": [[row["id"] for row in batch] for batch in updates],
              "validation": [row["id"] for row in evaluation]}
    if args.target_logits_only:
        recipe["loss_projection"] = "assistant_targets_only"
    if weights is not None:
        recipe["loss_weights"] = weights
    args.out.mkdir(mode=0o700, exist_ok=True)
    with (args.out / "fit.lock").open("a") as lock:
        flock(lock, LOCK_EX | LOCK_NB)
        path = args.out / "recipe.json"
        if path.is_file() and json.loads(path.read_text()) != recipe:
            raise ValueError("the staged training recipe changed")
        if not args.plan_only and (args.out / "optimizer.pt").exists() != args.resume:
            raise ValueError("resume requires the original recipe and its optimizer checkpoint")
        path.write_text(json.dumps(recipe, indent=2) + "\n")
        if not args.plan_only:
            train(args, updates, evaluation, target_logits_only=args.target_logits_only, loss_weights=weights)
    print(json.dumps({"updates": len(updates), "validation_targets": len(evaluation), "plan_only": args.plan_only}))


if __name__ == "__main__":
    main()
