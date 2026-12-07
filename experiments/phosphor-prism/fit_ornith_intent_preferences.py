"""Compare supervised, DPO, and length-normalized DPO Ornith development fits."""

import argparse
from collections import Counter
import fcntl
import json
from math import isfinite
from pathlib import Path
from statistics import mean, median

from fit_ornith_speech_acts import assistant_target_loss, read_rows, schedule, train
from prepare_ornith_speech_acts import hash_file as file_sha


OUTPUTS = ("chosen", "rejected")
ARMS = ("sft", "dpo", "dpo-ln")


def write_json(path, record):
    staged = path.with_suffix(".tmp")
    staged.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    staged.replace(path)


def packed_target(row, side):
    identity = row["id"] if side == "chosen" else f"{row['id']}/rejected"
    return {"id": identity, "group": row["group"], "split": row["split"],
            "kind": row["expected_intent"], "input_ids": row[f"{side}_input_ids"],
            "assistant_target_start": row["assistant_target_start"]}


def count_tokens(row):
    return len(row["input_ids"]) - row["assistant_target_start"]


def plan(args):
    manifest_path = args.packed / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if args.snapshot.resolve() != Path(manifest["snapshot"]).resolve():
        raise ValueError("model and preference tokenizer snapshots must match")
    source = args.packed / "preference-targets.jsonl"
    pairs = read_rows(source, manifest["packed_sha256"])
    if dict(Counter(row["split"] for row in pairs)) != manifest["pairs_by_split"]:
        raise ValueError("the preference split differs from the packed manifest")
    targets = {row["id"]: tuple(packed_target(row, side) for side in OUTPUTS) for row in pairs}
    for chosen, rejected in targets.values():
        start = chosen["assistant_target_start"]
        if (not 0 < start < min(len(chosen["input_ids"]), len(rejected["input_ids"]))
                or chosen["input_ids"][:start] != rejected["input_ids"][:start]
                or chosen["input_ids"] == rejected["input_ids"]):
            raise ValueError(f"preference continuations must diverge after the same prompt: {chosen['id']}")
    rehearsal = read_rows(args.rehearsal, args.rehearsal_sha256)
    all_ids = {target["id"] for pair in targets.values() for target in pair}
    if len(all_ids) != len(targets) * len(OUTPUTS) or all_ids.intersection(row["id"] for row in rehearsal):
        raise ValueError("preferred, rejected, and rehearsal target IDs must be distinct")
    updates, held_out = schedule([chosen for chosen, _ in targets.values()], rehearsal, args.epochs, args.seed)
    validation = [target for chosen in held_out for target in targets[chosen["id"]]]
    train_lengths = [count_tokens(target) for pair in targets.values() for target in pair if target["split"] == "train"]
    recipe = {
        "model_snapshot": str(args.snapshot.resolve()), "packed_manifest_sha256": file_sha(manifest_path),
        "packed_sha256": manifest["packed_sha256"], "rehearsal_sha256": args.rehearsal_sha256,
        "source_sha256": {name: file_sha(Path(__file__).with_name(name)) for name in (
            Path(__file__).name, "fit_ornith_speech_acts.py", "probe_ornith_lora.py")},
        "seed": args.seed, "epochs": args.epochs, "allocator_mib": args.allocator_mib,
        "learning_rate": args.learning_rate, "preference_weight": args.preference_weight,
        "beta": {"dpo": args.beta / median(train_lengths), "dpo-ln": args.beta},
        "training_completion_token_budget": {
            "chosen_and_rehearsal": sum(count_tokens(row) for batch in updates for row in batch),
            "rejected_for_preference": sum(count_tokens(targets[row["id"]][1])
                                          for batch in updates for row in batch if row["id"] in targets),
        },
        "updates": [[row["id"] for row in batch] for batch in updates],
        "validation": [row["id"] for row in validation],
    }
    return recipe, targets, updates, validation


def preference_backward(targets, reference, beta, weight, *, normalize):
    import torch
    from torch.nn.functional import softplus

    def backward(row, loss, scale):
        if row["id"] not in targets:
            value = loss(row)
            (value * scale).backward()
            return value.item(), None

        chosen, rejected = targets[row["id"]]
        chosen_scale = 1 if normalize else count_tokens(chosen)
        rejected_scale = 1 if normalize else count_tokens(rejected)
        # Cache the scalar derivative, then free each answer's graph before the
        # next backward pass. Subtract the frozen reference in mean-NLL space.
        with torch.no_grad():
            offset = beta * ((reference[chosen["id"]] - loss(chosen)) * chosen_scale
                             - (reference[rejected["id"]] - loss(rejected)) * rejected_scale)
            factor = scale * weight * beta * torch.sigmoid(-offset)
            pair_loss = softplus(-offset).item()
        chosen_loss = loss(chosen)
        (chosen_loss * (scale + factor * chosen_scale)).backward()
        (loss(rejected) * (-factor * rejected_scale)).backward()
        return chosen_loss.item(), pair_loss

    return backward


def read_reference(path, recipe_sha, targets):
    report = json.loads(path.read_text())
    values = report["nll"]
    expected = {row["id"] for pair in targets.values() for row in pair}
    if (report["recipe_sha256"] != recipe_sha or set(values) != expected
            or any(not isinstance(value, (float, int)) or not isfinite(value) for value in values.values())):
        raise ValueError("reference scores do not match the finite target inventory")
    return values


def score_reference(args, recipe_sha, targets):
    import torch
    from probe_ornith_lora import load_trainable

    gpu, _, model, _, _ = load_trainable(args.snapshot, allocator_mib=args.allocator_mib)
    model.eval()
    destination = args.out / "reference.json"

    def score(row):
        ids = torch.tensor([row["input_ids"]], dtype=torch.long, device="cuda")
        value = assistant_target_loss(model, ids, row["assistant_target_start"], target_logits_only=True).item()
        if not isfinite(value):
            raise ValueError(f"nonfinite reference score: {row['id']}")
        return value

    with torch.inference_mode(), model.disable_adapter():
        sample, _ = next(iter(targets.values()))
        first_score = score(sample)
        if destination.is_file():
            reference = read_reference(destination, recipe_sha, targets)
            if abs(first_score - reference[sample["id"]]) > 1e-5:
                raise ValueError("cached reference score differs on the admitted GPU")
        if args.ready_file:
            write_json(args.ready_file, {"gpu_uuid": gpu, "recipe_sha256": recipe_sha})
        if destination.is_file():
            return
        reference = {sample["id"]: first_score}
        for pair in targets.values():
            for row in pair:
                if row["id"] not in reference:
                    reference[row["id"]] = score(row)
        write_json(destination, {"recipe_sha256": recipe_sha, "gpu_uuid": gpu, "nll": reference})


def summarize(args, targets, recipe_sha):
    rows = [pair for pair in targets.values() if pair[0]["split"] == "validation"]
    arms = {}
    for arm in ARMS:
        path = args.out / arm / "summary.json"
        report = json.loads(path.read_text())

        def metrics(field, intent):
            matching = [pair for pair in rows if pair[0]["kind"] == intent]
            nll = report[field]
            margins = [nll[rejected["id"]] - nll[chosen["id"]] for chosen, rejected in matching]
            return {"pairs": len(margins), "chosen_preferred": sum(value > 0 for value in margins),
                    "mean_chosen_advantage_per_token": mean(margins)}

        arms[arm] = {"summary_sha256": file_sha(path), "updates": report["updates"],
                     "before": {intent: metrics("validation_loss_before", intent) for intent in ("action", "non_action")},
                     "after": {intent: metrics("validation_loss_after", intent) for intent in ("action", "non_action")}}
    write_json(args.out / "comparison.json", {"recipe_sha256": recipe_sha, "arms": arms,
               "scope": "teacher-forced intent development. Spoken behavior requires fresh deployed-client replay."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "reference", "summarize", *ARMS))
    for name in ("packed", "rehearsal", "snapshot", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--rehearsal-sha256", required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=831017)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--beta", type=float, default=0.3)
    parser.add_argument("--preference-weight", type=float, default=0.5)
    parser.add_argument("--allocator-mib", type=int, default=22_000)
    parser.add_argument("--ready-file", type=Path)
    args = parser.parse_args()
    if (args.epochs < 1 or args.allocator_mib < 1 or not 0 < args.learning_rate < 1
            or not all(isfinite(value) and value > 0 for value in (args.beta, args.preference_weight))):
        parser.error("fit settings must be finite and positive")
    recipe, targets, updates, validation = plan(args)
    args.out.mkdir(mode=0o700, exist_ok=True)
    with (args.out / "scope-fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        pinned = args.out / "recipe.json"
        if pinned.is_file():
            if json.loads(pinned.read_text()) != recipe:
                raise ValueError("the output directory already pins a different fit recipe")
        else:
            write_json(pinned, recipe)
        recipe_sha = file_sha(pinned)
        if args.mode == "reference":
            score_reference(args, recipe_sha, targets)
        elif args.mode == "summarize":
            summarize(args, targets, recipe_sha)
        elif args.mode in ARMS:
            reference = read_reference(args.out / "reference.json", recipe_sha, targets)
            args.out /= args.mode
            args.out.mkdir(mode=0o700, exist_ok=True)
            args.resume = (args.out / "optimizer.pt").is_file()
            backward = None
            if args.mode != "sft":
                backward = preference_backward(targets, reference, recipe["beta"][args.mode], args.preference_weight,
                                               normalize=args.mode == "dpo-ln")
            train(args, updates, validation, target_logits_only=True, backward_target=backward)


if __name__ == "__main__":
    main()
