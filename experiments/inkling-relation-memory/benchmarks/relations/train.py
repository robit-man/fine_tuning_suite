#!/usr/bin/env python3
"""Run the pre-registered Inkling relation-memory and gate comparisons."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import random
from pathlib import Path
import statistics
import time

import torch
from torch.nn import functional as F

from backbone import Inkling, coda_lora, conditioned_gates
from data import MAX_HOPS, collate, splits
from memory import RelationMemory

ARMS = ("stock", "memory", "final-only", "lora", "gates")


def selected_parameters(model):
    return {name: value for name, value in model.named_parameters() if value.requires_grad}


def to_device(batch, device):
    return {key: val.to(device, non_blocking=True) if isinstance(val, torch.Tensor) else val
            for key, val in batch.items()}


def make_batches(model, items, size):
    return [collate(items[i:i + size], model.tokenizer, model.device) for i in range(0, len(items), size)]


def produce_cache(model, datasets, batch_size, names, output):
    cache = {}
    for name in names:
        cached = []
        started = time.monotonic()
        for batch in make_batches(model, datasets[name], batch_size):
            cached.append((to_device(batch, "cpu"), model.capture(batch).to("cpu")))
        cache[name] = cached
        if name in ("train", "development"):
            torch.save(cached, output / f"{name}-precoda.pt")
        print(json.dumps({"captured": name, "items": len(datasets[name]),
                           "seconds": round(time.monotonic() - started, 2)}), flush=True)
    return cache


def evaluate(model, arm, paths, output, *, memory=None, depth=3, mode="serial"):
    predictions = []
    with torch.no_grad(), model.depth(depth):
        for label, batches in paths.items():
            for batch, frozen in batches:
                batch = to_device(batch, model.device)
                start = time.perf_counter()
                details = {}
                if arm == "gates" or frozen is None:
                    logits = model(batch)
                elif memory is None:
                    logits = model.coda(frozen.to(model.device), batch)
                else:
                    boundary = frozen.to(model.device)
                    result = memory(boundary.hidden, batch, mode)
                    logits = model.coda(boundary, batch, result["residual"])
                    details = {
                        "memory_answer": result["prediction"].argmax(dim=-1).tolist(),
                        "budget": (result["budget"].argmax(dim=-1) + 1).tolist(),
                        "start": result["start"].argmax(dim=-1).tolist(),
                    }
                result_ids = logits.argmax(dim=-1).tolist()
                elapsed = (time.perf_counter() - start) * 1000
                for i, (item, chosen) in enumerate(zip(batch["items"], result_ids)):
                    row = {"arm": arm, "depth": depth, "mode": mode, "split": label, "id": item.ident,
                           "hops": item.hops, "pair": item.pair_group, "answer": chosen,
                           "expected": item.answer, "correct": chosen == item.answer,
                           "ms_per_case": elapsed / len(result_ids)}
                    row.update({key: values[i] for key, values in details.items()})
                    predictions.append(row)
    if output is not None:
        with output.open("a", encoding="utf-8") as stream:
            for row in predictions:
                stream.write(json.dumps(row) + "\n")
    return predictions


def summarize(rows):
    result = {}
    for split in sorted({row["split"] for row in rows}):
        trials = [row for row in rows if row["split"] == split]
        long = [row for row in trials if row["hops"] >= 8]
        paired = Counter(row["pair"] for row in trials if row["pair"] and row["correct"])
        result[split] = {
            "correct": sum(row["correct"] for row in trials), "n": len(trials),
            "long_correct": sum(row["correct"] for row in long), "long_n": len(long),
            "hop_accuracy": {hop: [sum(row["correct"] for row in trials if row["hops"] == hop),
                                   sum(row["hops"] == hop for row in trials)] for hop in range(1, MAX_HOPS + 1)},
            "both_counterfactuals_correct": sum(n == 2 for n in paired.values()),
            "median_coda_and_module_ms": statistics.median(row["ms_per_case"] for row in trials),
        }
        if "memory_answer" in trials[0]:
            result[split].update(memory_correct=sum(row["memory_answer"] == row["expected"] for row in trials),
                                 hop_budget_correct=sum(row["budget"] == row["hops"] for row in trials))
    return result


def fit_small_memory(model, memory, cached, epochs, seed):
    """Warm the learned transition operator using real cached pre-coda states."""
    optim = torch.optim.AdamW(memory.parameters(), lr=0.003)
    rng = random.Random(seed)
    for epoch in range(epochs):
        train = list(cached)
        rng.shuffle(train)
        losses = []
        for batch, boundary in train:
            batch = to_device(batch, model.device)
            opt_result = memory(boundary.hidden.to(model.device), batch, "train",
                                teacher_fraction=max(0.0, 0.6 * (1 - (epoch + 1) / max(1, epochs - 1))))
            loss = memory.auxiliary(opt_result, batch)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            losses.append(loss.detach())
        if epoch == 0 or (epoch + 1) % 5 == 0 or epoch + 1 == epochs:
            print(json.dumps({"stage": "hop-supervision", "epoch": epoch + 1,
                              "loss": torch.stack(losses).mean().item()}), flush=True)


def fit(model, arm, source, adapters, memory, args, output):
    params = selected_parameters(adapters)
    if memory is not None:
        write = params.pop("write.weight")
        groups = [{"params": params.values()}, {"params": [write], "lr": args.write_lr}]
    else:
        groups = [{"params": params.values()}]
    optim = torch.optim.AdamW(groups, lr=args.learning_rate)
    rng = random.Random(args.seed)
    best_score = -1
    best_path = output / f"{arm}.pt"
    gate_depths = (2, 3, 4, 5)
    for epoch in range(args.epochs):
        if arm == "gates":
            model.model.train()
        train_batches = list(source["train"])
        rng.shuffle(train_batches)
        started = time.monotonic()
        values = []
        for batch_index, (batch, boundary) in enumerate(train_batches):
            batch = to_device(batch, model.device)
            optim.zero_grad(set_to_none=True)
            if arm == "gates":
                depth = gate_depths[(epoch + batch_index) % len(gate_depths)]
                with model.depth(depth):
                    logits = model(batch)
                    loss = F.cross_entropy(logits, batch["targets"])
                    loss.backward()
            else:
                boundary = boundary.to(model.device)
                if memory is not None:
                    result = memory(boundary.hidden, batch, "train")
                    logits = model.coda(boundary, batch, result["residual"])
                else:
                    logits = model.coda(boundary, batch)
                loss = F.cross_entropy(logits, batch["targets"])
                if arm == "memory":
                    loss = loss + 0.3 * memory.auxiliary(result, batch)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(selected_parameters(adapters).values(), 1.0)
            optim.step()
            values.append(loss.detach())
            if (batch_index + 1) % 12 == 0:
                print(json.dumps({"training": arm, "epoch": epoch + 1, "batch": batch_index + 1,
                                  "loss": round(loss.detach().item(), 4),
                                  "seconds": round(time.monotonic() - started, 2),
                                  "cuda_peak_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1)}), flush=True)
        dev_paths = {"development": source["development"]}
        if arm == "gates":
            model.model.eval()
            dev = [row for depth in gate_depths for row in evaluate(model, arm, dev_paths, None, depth=depth)]
        else:
            dev = evaluate(model, arm, dev_paths, None, memory=memory)
        correct = sum(row["correct"] for row in dev)
        print(json.dumps({"training": arm, "epoch": epoch + 1, "loss": torch.stack(values).mean().item(),
                          "dev_correct": correct, "dev_n": len(dev), "seconds": time.monotonic() - started}), flush=True)
        if correct > best_score:
            best_score = correct
            torch.save({name: value.detach().cpu() for name, value in selected_parameters(adapters).items()}, best_path)
    weights = torch.load(best_path, map_location=model.device, weights_only=True)
    with torch.no_grad():
        for name, param in selected_parameters(adapters).items():
            param.copy_(weights[name])
    if memory is not None:
        torch.save({name: value.detach().cpu() for name, value in memory.state_dict().items()}, best_path)


def smoke(model):
    sample = next(iter(splits(12, [1843]).values()))[:2]
    batch = collate(sample, model.tokenizer, model.device)
    capture = model.capture(batch)
    with torch.no_grad():
        base = model(batch)
        coda = model.coda(capture, batch)
    max_diff = (base - coda).abs().max().item()
    if not torch.allclose(base, coda, rtol=0.02, atol=0.12) or not torch.equal(base.argmax(dim=-1), coda.argmax(dim=-1)):
        raise RuntimeError(f"coda replay does not match normal Inkling output, max delta={max_diff}")
    memory = RelationMemory(model.width).to(model.device)
    relay = memory(capture.hidden, batch, "train")
    score = F.cross_entropy(model.coda(capture, batch, relay["residual"]), batch["targets"])
    score.backward()
    norm = memory.write.weight.grad.norm().item()
    if not norm > 0:
        raise RuntimeError("coda loss did not reach the learned projection")
    print(json.dumps({"checkpoint_coda_max_delta": max_diff, "memory_write_gradient_norm": norm,
                      "shape": list(capture.hidden.shape), "cuda_reserved_mib": int(torch.cuda.memory_reserved() / 2**20),
                      "base_predictions": base.argmax(dim=-1).tolist()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", choices=ARMS, action="append")
    parser.add_argument("--count", type=int, default=768)
    parser.add_argument("--batch-size", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--memory-warm-epochs", type=int, default=18)
    parser.add_argument("--rank", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=0.002)
    parser.add_argument("--write-lr", type=float, default=0.04)
    parser.add_argument("--write-init-rms", type=float, default=2.5)
    parser.add_argument("--gate-batch-size", type=int, default=2)
    parser.add_argument("--cuda-budget-mib", type=int, default=59500)
    parser.add_argument("--training-format", choices=("mixed", "terse"), default="mixed")
    parser.add_argument("--seed", type=int, default=8719)
    parser.add_argument("--holdouts", type=int, nargs="+", default=(1843, 2687, 4793))
    parser.add_argument("--experts", default="grouped_mm")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--reuse-cache", action="store_true")
    parser.add_argument("--initial-memory", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(6)
    torch.manual_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.cuda.set_per_process_memory_fraction(
        min(1, args.cuda_budget_mib * 2**20 / torch.cuda.get_device_properties(0).total_memory))
    args.output.mkdir(parents=True, exist_ok=True)
    load_started = time.monotonic()
    model = Inkling(args.checkpoint, experts=args.experts)
    print(json.dumps({"loaded": str(args.checkpoint), "seconds": time.monotonic() - load_started,
                      "cuda_name": torch.cuda.get_device_name(0),
                      "cuda_allocated_mib": round(torch.cuda.memory_allocated() / 2**20, 1)}), flush=True)
    smoke(model)
    if args.smoke:
        return
    data = splits(args.count, args.holdouts, training_format=args.training_format)
    plan = {name: hashlib.sha256("\n".join(item.prompt for item in items).encode()).hexdigest()
            for name, items in data.items()}
    (args.output / "split-digests.json").write_text(json.dumps(plan, indent=2) + "\n")
    arms = args.arm or ARMS
    test_names = [name for name in data if name not in ("train", "development")]
    non_gate_arms = set(arms) - {"gates"}
    frozen = {}
    if non_gate_arms:
        cache_names = [*test_names]
        if args.reuse_cache:
            for name in ("train", "development"):
                frozen[name] = torch.load(args.output / f"{name}-precoda.pt", weights_only=False)
                if sum(len(batch["items"]) for batch, _ in frozen[name]) != len(data[name]):
                    raise ValueError(f"cached split size does not match the {name} configuration")
        elif non_gate_arms - {"stock"}:
            cache_names.extend(("train", "development"))
        frozen.update(produce_cache(model, data, args.batch_size, cache_names, args.output))
    for arm in arms:
        torch.manual_seed(args.seed)
        memory = None
        context = nullcontext(None)
        source = frozen
        if arm in ("memory", "final-only"):
            memory = RelationMemory(model.width).to(model.device)
            context = nullcontext(memory)
        elif arm == "lora":
            context = coda_lora(model, args.rank)
        elif arm == "gates":
            context = conditioned_gates(model, args.rank)
            source = {name: [(batch, None) for batch in make_batches(
                model, items, args.gate_batch_size if name == "train" else args.batch_size)]
                for name, items in data.items()}
            tests = {name: source[name] for name in test_names}
            gate_control = args.output / "gate-stock-trials.jsonl"
            if gate_control.exists():
                raise FileExistsError(gate_control)
            controls = {str(depth): summarize(evaluate(model, "stock", tests, gate_control, depth=depth))
                        for depth in (2, 3, 4, 5)}
            (args.output / "gate-stock-summary.json").write_text(json.dumps(controls, indent=2) + "\n")
            # With frozen experts, activation checkpointing is needed only for
            # gradient propagation through all conditioned recurrent visits.
            model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        with context as adapters:
            if arm == "memory":
                if args.initial_memory is not None:
                    memory.load_state_dict(torch.load(args.initial_memory, weights_only=True, map_location=model.device))
                else:
                    fit_small_memory(model, memory, source["train"], args.memory_warm_epochs, args.seed)
                    torch.save(memory.state_dict(), args.output / "memory-warm.pt")
                memory.requires_grad_(False)
                memory.write.requires_grad_(True)
            if memory is not None and args.write_init_rms:
                with torch.no_grad():
                    letter_rows = model.model.lm_head.weight.index_select(0, model.label_ids).float()
                    memory.write.weight.copy_(F.normalize(letter_rows, dim=-1).t()
                                              * model.width**0.5 * args.write_init_rms)
            if arm != "stock":
                fit(model, arm, source, adapters, memory, args, args.output)
            tests = {name: source[name] for name in test_names}
            destination = args.output / f"{arm}-trials.jsonl"
            if destination.exists():
                raise FileExistsError(destination)
            depths = (2, 3, 4, 5) if arm == "gates" else (3,)
            modes = ("serial", "jump") if memory is not None else ("serial",)
            summary = {}
            for depth in depths:
                for mode in modes:
                    rows = evaluate(model, arm, tests, destination, memory=memory, depth=depth, mode=mode)
                    summary[f"{depth}-{mode}"] = summarize(rows)
            (args.output / f"{arm}-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(json.dumps({"arm": arm, "published_summary": str(args.output / f"{arm}-summary.json"),
                              "original": summary[f"{depths[0]}-{modes[0]}"]["original42"]}), flush=True)


if __name__ == "__main__":
    main()
