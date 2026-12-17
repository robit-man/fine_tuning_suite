"""Fit an Ornith adapter on paired speech acts with typed tool rehearsal."""

from __future__ import annotations

import argparse
from collections import defaultdict
import fcntl
import json
import random
from pathlib import Path

from prepare_ornith_speech_acts import hash_file


def read_rows(path, digest):
    if hash_file(path) != digest:
        raise ValueError(f"packed input digest changed: {path.name}")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"duplicate target in {path.name}")
    return rows


def schedule(rows, rehearsal, epochs, seed):
    grouped = {"train": defaultdict(dict), "validation": defaultdict(dict)}
    partitions = {}
    for row in rows:
        if partitions.setdefault(row["group"], row["split"]) != row["split"]:
            raise ValueError(f"speech-act group crosses partitions: {row['group']}")
        pair = grouped[row["split"]][row["group"]]
        if row["kind"] in pair:
            raise ValueError(f"duplicate speech act in {row['group']}")
        pair[row["kind"]] = row
    for split, pairs in grouped.items():
        if not pairs or any(set(pair) != {"action", "non_action"} for pair in pairs.values()):
            raise ValueError(f"expected complete speech-act pairs in {split}")
    rehearsal = [row for row in rehearsal if row["split"] == "train"]
    if not rehearsal:
        raise ValueError("expected typed tool rehearsal")
    rng = random.Random(seed)
    rehearsal = rng.sample(rehearsal, len(rehearsal))
    updates = []
    for _ in range(epochs):
        groups = rng.sample(sorted(grouped["train"]), len(grouped["train"]))
        for group in groups:
            pair = grouped["train"][group]
            offset = 2 * len(updates)
            updates.append([pair["action"], pair["non_action"],
                            rehearsal[offset % len(rehearsal)], rehearsal[(offset + 1) % len(rehearsal)]])
    return updates, [row for pair in grouped["validation"].values() for row in pair.values()]


def assistant_target_loss(model, ids, target_start, *, target_logits_only=False):
    if target_logits_only:
        import torch
        from torch.nn.functional import cross_entropy

        # The final user token predicts the first assistant token. The full input
        # is still passed through the native trunk, so attention keeps its context.
        positions = torch.arange(target_start - 1, ids.shape[1] - 1, device=ids.device)
        logits = model(input_ids=ids, logits_to_keep=positions, use_cache=False).logits
        return cross_entropy(logits.float().flatten(0, 1), ids[:, target_start:].flatten())
    labels = ids.clone()
    labels[:, :target_start] = -100
    return model(input_ids=ids, labels=labels, use_cache=False).loss


def train(args, updates, validation, *, target_logits_only=False, loss_weights=None, backward_target=None, assess=None):
    import torch
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from probe_ornith_lora import load_trainable

    gpu, tokenizer, model, targets, trainable = load_trainable(
        args.snapshot, allocator_mib=args.allocator_mib, host_frozen_layers=getattr(args, "host_frozen_layers", 0))
    initial_adapter = getattr(args, "initial_adapter", None)
    if initial_adapter is not None:
        from safetensors.torch import load_file

        if hash_file(initial_adapter) != args.initial_adapter_sha256:
            raise ValueError("The verified all-resident Ornith adapter initialization changed")
        initial = load_file(initial_adapter)
        set_peft_model_state_dict(model, initial)
        actual = get_peft_model_state_dict(model)
        if actual.keys() != initial.keys() or any(not torch.equal(value, actual[name].detach().cpu()) for name, value in initial.items()):
            raise ValueError("The native adapter failed to restore its original initialization")
    optimizer = torch.optim.AdamW(trainable.values(), lr=args.learning_rate)
    model.eval()
    checkpoint = args.out / "optimizer.pt"
    (args.out / "resident").touch()

    def loss(row):
        ids = torch.tensor([row["input_ids"]], dtype=torch.long, device="cuda")
        return assistant_target_loss(model, ids, row["assistant_target_start"], target_logits_only=target_logits_only)

    def evaluate(label):
        with torch.inference_mode():
            scores = {}
            for row in validation:
                scores[row["id"]] = loss(row).item()
                if getattr(args, "report_validation", False):
                    print(json.dumps({"phase": "validation", "label": label, "done": len(scores), "total": len(validation)}), flush=True)
            return scores

    def save_state(step, initial, records):
        temporary = checkpoint.with_suffix(".tmp")
        torch.save({"step": step, "initial": initial, "records": records,
                    "adapter": get_peft_model_state_dict(model), "optimizer": optimizer.state_dict(),
                    "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()}, temporary)
        temporary.replace(checkpoint)

    if args.resume:
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        set_peft_model_state_dict(model, data["adapter"])
        optimizer.load_state_dict(data["optimizer"])
        torch.set_rng_state(data["cpu_rng"])
        torch.cuda.set_rng_state(data["cuda_rng"])
        completed, initial, records = data["step"], data["initial"], data["records"]
    else:
        completed, initial, records = 0, evaluate("reference"), []
        if assess is not None:
            assess(model, tokenizer, "reference")
        save_state(completed, initial, records)
    for step, batch in enumerate(updates[completed:], start=completed + 1):
        optimizer.zero_grad()
        losses = {}
        preference_losses = {}
        weights = loss_weights[step - 1] if loss_weights is not None else None
        normalizer = sum(weights) if weights is not None else len(batch)
        for index, row in enumerate(batch):
            if backward_target is None:
                value = loss(row)
                weighted = value if weights is None else value * weights[index]
                (weighted / normalizer).backward()
                losses[row["id"]] = value.item()
            else:
                scale = (1 if weights is None else weights[index]) / normalizer
                chosen_loss, preference_loss = backward_target(row, loss, scale)
                losses[row["id"]] = chosen_loss
                if preference_loss is not None:
                    preference_losses[row["id"]] = preference_loss
        norm = torch.nn.utils.clip_grad_norm_(list(trainable.values()), 1.0, error_if_nonfinite=True).item()
        optimizer.step()
        record = {"update": step, "loss_by_target": losses, "gradient_norm": norm}
        if preference_losses:
            record["preference_loss_by_target"] = preference_losses
        records.append(record)
        save_state(step, initial, records)
        print(json.dumps(record), flush=True)
    model.save_pretrained(args.out / "adapter")
    if assess is not None:
        assess(model, tokenizer, "candidate")
    report = {"gpu_uuid": gpu, "updated_modules": targets, "updates": len(records),
              "validation_loss_before": initial, "validation_loss_after": evaluate("candidate"),
              "peak_cuda_reserved_bytes": torch.cuda.max_memory_reserved(),
              "scope": "teacher-forced validation; deployment behavior requires the production speech and tool suite"}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packed", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=831017)
    parser.add_argument("--allocator-mib", type=int, default=30_000)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1 or not 0 < args.learning_rate < 1 or args.allocator_mib < 1:
        parser.error("epochs, learning rate, and allocator memory must be positive")
    manifest_path = args.packed / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if args.snapshot.resolve() != Path(manifest["tokenizer_snapshot"]).resolve():
        raise ValueError("training snapshot must match the tokenizer snapshot")
    contrasts = read_rows(args.packed / "contrast-targets.jsonl", manifest["contrasts"]["sha256"])
    rehearsal = read_rows(args.packed / "rehearsal-targets.jsonl", manifest["rehearsal"]["sha256"])
    updates, validation = schedule(contrasts, rehearsal, args.epochs, args.seed)
    recipe = {"packed_manifest_sha256": hash_file(manifest_path), "runner_sha256": hash_file(Path(__file__)),
              "loader_sha256": hash_file(Path(__file__).with_name("probe_ornith_lora.py")),
              "allocator_mib": args.allocator_mib,
              "epochs": args.epochs,
              "learning_rate": args.learning_rate, "seed": args.seed,
              "updates": [[row["id"] for row in batch] for batch in updates],
              "validation": [row["id"] for row in validation]}
    args.out.mkdir(mode=0o700, exist_ok=True)
    with (args.out / "fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        path = args.out / "recipe.json"
        if path.exists() and json.loads(path.read_text()) != recipe:
            raise ValueError("output directory already pins a different fit recipe")
        if (args.out / "optimizer.pt").exists() != args.resume and not args.plan_only:
            raise ValueError("use --resume exactly when the output contains a checkpoint")
        path.write_text(json.dumps(recipe, indent=2) + "\n")
        if not args.plan_only:
            train(args, updates, validation)


if __name__ == "__main__":
    main()
