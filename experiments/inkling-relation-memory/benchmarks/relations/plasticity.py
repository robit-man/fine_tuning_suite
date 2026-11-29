"""Fit verified relation corrections, validate a candidate, and reload it for a held-out trial."""

from __future__ import annotations

import argparse
from collections import defaultdict
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
import time

import torch
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from data import LABELS, generated
from learned_reader import (
    HIDDEN,
    SpanReader,
    cache_states,
    cases,
    fit_epoch,
    load_batch,
    prepare,
    render,
)
from memory import RelationMemory
from native import Native


def partition():
    groups = (
        ("feedback", 49784, 96, "unseen"),
        ("promotion-new", 340183, 32, "unseen"),
        ("promotion-retention", 187142, 32, "seen"),
        ("fresh-new", 593323, 72, "unseen"),
        ("fresh-retention", 81721, 72, "seen"),
    )
    items = []
    for name, seed, count, wording in groups:
        wording_rng = random.Random(seed + 1)
        items.extend(
            render(case, wording_rng, name, i % 2 == 0, i % 8, wording)
            for i, case in enumerate(generated(seed, count))
        )
    assert len({item.prompt for item in items}) == len(items)
    return items


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@contextmanager
def update_lock(root):
    with (root / "update.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def publish(root, reader, memory, metrics, parent):
    snapshots = root / "snapshots"
    snapshots.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="pending-", dir=root) as temporary:
        pending = Path(temporary)
        assets = {}
        for name, model in (("reader", reader), ("memory", memory)):
            path = pending / f"{name}.safetensors"
            save_file(
                {
                    k: v.detach().cpu().contiguous()
                    for k, v in model.state_dict().items()
                },
                str(path),
            )
            assets[path.name] = sha256(path)
            with path.open("rb") as data:
                os.fsync(data.fileno())
        identity = hashlib.sha256(
            json.dumps(assets, sort_keys=True).encode()
        ).hexdigest()
        record = {
            "snapshot": identity,
            "assets": assets,
            "promotion": metrics,
            "parent": parent,
        }
        journal = json.dumps(record, indent=2) + "\n"
        manifest = pending / "snapshot.json"
        manifest.write_text(journal)
        with manifest.open("rb") as data:
            os.fsync(data.fileno())
        sync_directory(pending)
        target = snapshots / identity
        if target.exists():
            journal = (target / "snapshot.json").read_text()
            record = json.loads(journal)
        else:
            pending.rename(target)
        sync_directory(snapshots)
        with tempfile.NamedTemporaryFile(
            mode="w", dir=root, prefix="current-", delete=False
        ) as stream:
            pointer = Path(stream.name)
            stream.write(journal)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(pointer, root / "current.json")
        sync_directory(root)
    return record


def sync_directory(path):
    handle = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(handle)
    finally:
        os.close(handle)


def load_snapshot(root):
    pointer = json.loads((root / "current.json").read_text())
    identity = pointer["snapshot"]
    if len(identity) != 64 or any(ch not in "0123456789abcdef" for ch in identity):
        raise ValueError("invalid snapshot identity")
    snapshot = root / "snapshots" / identity
    if pointer != json.loads((snapshot / "snapshot.json").read_text()):
        raise ValueError("snapshot manifest does not match published pointer")
    if set(pointer["assets"]) != {"reader.safetensors", "memory.safetensors"}:
        raise ValueError("unexpected snapshot files")
    if (
        hashlib.sha256(
            json.dumps(pointer["assets"], sort_keys=True).encode()
        ).hexdigest()
        != identity
    ):
        raise ValueError("snapshot identity does not match its manifest")
    for name, expected in pointer["assets"].items():
        if sha256(snapshot / name) != expected:
            raise ValueError(f"snapshot does not match digest for {name}")
    return snapshot / "reader.safetensors", snapshot / "memory.safetensors"


def models(reader_path, memory_path, device):
    reader, memory = SpanReader(), RelationMemory(HIDDEN)
    reader.load_state_dict(load_file(reader_path))
    memory.load_state_dict(load_file(memory_path))
    memory.write.requires_grad_(False)
    return reader.to(device), memory.to(device)


@torch.no_grad()
def gate(reader, memory, records, data, indices, device):
    counts = defaultdict(lambda: {"correct": 0, "n": 0})
    for index in indices:
        hidden, _, _, _, sample = load_batch(records, [index], data, device)
        value = memory(hidden, reader.locate(hidden))
        row = counts[sample[0].split]
        row["correct"] += int(value["prediction"].argmax()) == sample[0].answer
        row["n"] += 1
    return dict(counts)


def adapt(args, runtime, labels, tokenizer, data):
    with update_lock(args.output):
        pointer = args.output / "current.json"
        if pointer.exists():
            base = load_snapshot(args.output)
            parent = json.loads(pointer.read_text())["snapshot"]
        else:
            base = (args.reader, args.memory)
            parent = {"reader": sha256(args.reader), "memory": sha256(args.memory)}
        reader, memory = models(*base, args.device)
        corrections = [item for item in data if item.split == "feedback"]
        validations = [item for item in data if item.split.startswith("promotion-")]
        # The retention gate and fresh retention test are disjoint from replay.
        replay = cases(576)[:576:12]
        examples = corrections + replay + validations
        with tempfile.TemporaryDirectory(
            prefix="activations-", dir=args.output
        ) as temporary:
            records = Path(temporary)
            cache_states(runtime, tokenizer, labels, examples, records)
            generator = random.Random(5480)
            indices = list(range(len(corrections) + len(replay)))
            gates = list(range(len(indices), len(examples)))
            baseline = gate(reader, memory, records, examples, gates, args.device)
            optim = torch.optim.AdamW(
                [
                    *reader.parameters(),
                    *filter(lambda p: p.requires_grad, memory.parameters()),
                ],
                lr=0.00045,
            )
            strongest = baseline["promotion-new"]["correct"]
            candidate = None
            for epoch in range(args.epochs):
                generator.shuffle(indices)
                losses = fit_epoch(
                    reader, memory, optim, indices, records, examples, args.device
                )
                current = gate(reader, memory, records, examples, gates, args.device)
                print(
                    json.dumps(
                        {
                            "update": epoch + 1,
                            "loss": sum(losses) / len(losses),
                            "baseline": baseline,
                            "candidate": current,
                        }
                    ),
                    flush=True,
                )
                if (
                    current["promotion-new"]["correct"] > strongest
                    and current["promotion-retention"]["correct"]
                    >= baseline["promotion-retention"]["correct"] - 1
                ):
                    strongest = current["promotion-new"]["correct"]
                    best = [
                        {
                            k: v.detach().cpu().clone()
                            for k, v in model.state_dict().items()
                        }
                        for model in (reader, memory)
                    ]
                    candidate = best, current
        if candidate is None:
            print(json.dumps({"published": False, "baseline": baseline}), flush=True)
            return 1
        (reader_weights, memory_weights), current = candidate
        reader.load_state_dict(reader_weights)
        memory.load_state_dict(memory_weights)
        record = publish(
            args.output,
            reader,
            memory,
            {"baseline": baseline, "candidate": current},
            parent,
        )
        print(json.dumps({"published": True, **record}), flush=True)
    return 0


def evaluate(args, runtime, labels, tokenizer, data):
    baseline = models(args.reader, args.memory, args.device)
    restored = models(*load_snapshot(args.output), args.device)
    results = defaultdict(lambda: {"correct": 0, "exact_spans": 0, "n": 0})
    with (args.output / "restarted-trials.jsonl").open("x") as stream, torch.no_grad():
        for case in (
            c
            for c in data
            if c.split.startswith("fresh-")
            and (args.limit is None or int(c.ident.rsplit("-", 1)[-1]) < args.limit)
        ):
            ids, oracle = prepare(case, tokenizer)
            for arm, (reader, memory) in (("base", baseline), ("restored", restored)):
                diagnostics = {}

                def apply(hidden):
                    hidden = hidden.to(args.device)
                    located = reader.locate(hidden)
                    diagnostics["exact_spans"] = all(
                        located[key][0].tolist() == expected
                        for key, expected in zip(
                            ("start", "hop_positions", "sources", "destinations"),
                            (oracle[0], oracle[1], oracle[2], oracle[3]),
                        )
                    )
                    return memory(hidden, located)["residual"].reshape(-1).cpu().numpy()

                logits, timing = runtime.forward(ids, labels, apply)
                correct = int(logits.argmax()) == case.answer
                key = f"{case.split}/{arm}"
                results[key]["n"] += 1
                results[key]["correct"] += correct
                results[key]["exact_spans"] += diagnostics["exact_spans"]
                stream.write(
                    json.dumps(
                        {
                            "id": case.ident,
                            "group": key,
                            "correct": correct,
                            "answer": int(logits.argmax()),
                            "expected": case.answer,
                            "ms": timing[0],
                            **diagnostics,
                        }
                    )
                    + "\n"
                )
                stream.flush()
    report = {
        "pid": os.getpid(),
        "evaluated_ns": time.time_ns(),
        "results": dict(results),
    }
    (args.output / "restarted-summary.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report), flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("adapt", "evaluate"))
    for name in (
        "reader",
        "memory",
        "library",
        "gguf",
        "cuda",
        "cpu",
        "tokenizer",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", default=10, type=int)
    parser.add_argument(
        "--limit", type=int, help="cap the evaluation cases in each fresh split"
    )
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(77419)
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    labels = [
        tokenizer.encode(name, add_special_tokens=False).ids[0] for name in LABELS
    ]
    data = partition()
    for item in data:
        prepare(item, tokenizer)
    runtime = Native(args.library, args.gguf, args.cuda, args.cpu, 8192)
    try:
        experiment = adapt if args.mode == "adapt" else evaluate
        return experiment(args, runtime, labels, tokenizer, data)
    finally:
        runtime.close()


if __name__ == "__main__":
    raise SystemExit(main())
