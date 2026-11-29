"""Measure a durable named endpoint update from verified prompt corrections."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

from safetensors.torch import load_file
from tokenizers import Tokenizer
import torch

from endpoint import EndpointReader, cache, cases, encode, fit, infer, measure
from native import Native
from plasticity import sync_directory, update_lock


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def groups():
    return {
        "feedback": cases(88457, 168, "unseen"),
        "replay": cases(38812, 108, "train"),
        "gate-new": cases(89479, 60, "unseen"),
        "gate-retention": cases(90071, 60, "familiar"),
        "fresh-new": cases(99102, 60, "unseen"),
        "fresh-retention": cases(99117, 60, "familiar"),
    }


def scores(rows):
    return {
        "n": len(rows),
        "correct": sum(got == expected for got, expected in rows),
        "false_activation": sum(
            got is not None and got != expected for got, expected in rows
        ),
    }


@torch.no_grad()
def gate_before(reader, data, records, offset, tokenizer, device):
    found = []
    for j, case in enumerate(data):
        hidden, seq, _ = torch.load(records / f"{offset + j:05}.pt", weights_only=True)
        answer = infer(reader(hidden[None].to(device))[0], seq, tokenizer)
        found.append((answer, case.expected))
    return found


def promote(root, candidate, baseline, metrics):
    sha = digest(candidate)
    dst = root / f"endpoint-{sha}.safetensors"
    with candidate.open("rb") as stream:
        os.fsync(stream.fileno())
    if not dst.exists():
        candidate.rename(dst)
    receipt = {
        "checkpoint": dst.name,
        "sha256": sha,
        "parent_sha256": digest(baseline),
        "gate": metrics,
    }
    with tempfile.NamedTemporaryFile(
        mode="w", dir=root, prefix="pending-", delete=False
    ) as handle:
        json.dump(receipt, handle, indent=2)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
        pointer = Path(handle.name)
    os.replace(pointer, root / "current.json")
    sync_directory(root)
    return receipt


def adapt(args, runtime, datasets, tokenizer, label):
    train = datasets["feedback"] + datasets["replay"]
    gates = datasets["gate-new"] + datasets["gate-retention"]
    new_count = len(datasets["gate-new"])
    reader = EndpointReader().to(args.device)
    with (
        update_lock(args.output),
        tempfile.TemporaryDirectory(prefix="feedback-", dir=args.output) as tmp,
    ):
        parent = args.initial
        if (args.output / "current.json").exists():
            parent = selected(args.output)
        reader.load_state_dict(load_file(parent))
        reader.eval()
        records = Path(tmp)
        cache(runtime, tokenizer, label, train + gates, records)
        baseline_rows = gate_before(
            reader, gates, records, len(train), tokenizer, args.device
        )
        baseline_new = scores(baseline_rows[:new_count])
        baseline_retention = scores(baseline_rows[new_count:])
        progress = {}

        def select(results):
            new, retained = scores(results[:new_count]), scores(results[new_count:])
            allowed = (
                new["correct"] > baseline_new["correct"]
                and retained["correct"] >= baseline_retention["correct"] - 2
                and new["false_activation"] <= 2
                and retained["false_activation"]
                <= baseline_retention["false_activation"] + 1
            )
            print(
                json.dumps({"new": new, "retention": retained, "eligible": allowed}),
                flush=True,
            )
            if not allowed:
                return None
            ranking = (new["correct"], -new["false_activation"], retained["correct"])
            progress[ranking] = {
                "baseline_new": baseline_new,
                "baseline_retention": baseline_retention,
                "candidate_new": new,
                "candidate_retention": retained,
            }
            return ranking

        provisional = records / "candidate.safetensors"
        fit(
            reader,
            records,
            train + gates,
            len(train),
            tokenizer,
            args.device,
            args.epochs,
            provisional,
            select=select,
            rate=0.00048,
        )
        if not provisional.exists():
            print(
                json.dumps(
                    {
                        "promoted": False,
                        "baseline_new": baseline_new,
                        "baseline_retention": baseline_retention,
                    }
                ),
                flush=True,
            )
            return 1
        print(
            json.dumps(
                {
                    "promoted": True,
                    **promote(
                        args.output, provisional, parent, progress[max(progress)]
                    ),
                }
            ),
            flush=True,
        )
    return 0


def selected(root):
    record = json.loads((root / "current.json").read_text())
    name = f"endpoint-{record['sha256']}.safetensors"
    if name != record["checkpoint"] or Path(name).name != name:
        raise ValueError("invalid endpoint checkpoint pointer")
    path = root / name
    if digest(path) != record["sha256"]:
        raise ValueError("endpoint checkpoint changed since promotion")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("adapt", "evaluate"))
    for key in ("library", "gguf", "cuda", "cpu", "tokenizer", "initial", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(61472)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    label = tokenizer.encode("A", add_special_tokens=False).ids
    data = groups()
    for case in (case for rows in data.values() for case in rows):
        encode(case, tokenizer)
    runtime = Native(args.library, args.gguf, args.cuda, args.cpu, 8192)
    try:
        if args.mode == "adapt":
            return adapt(args, runtime, data, tokenizer, label)
        holdouts = {
            key: value for key, value in data.items() if key.startswith("fresh-")
        }
        reader = EndpointReader().to(args.device).eval()
        for arm, snapshot in (
            ("before", args.initial),
            ("restored", selected(args.output)),
        ):
            reader.load_state_dict(load_file(snapshot))
            measure(
                runtime,
                reader,
                tokenizer,
                label,
                holdouts,
                args.device,
                args.output / f"{arm}-trials.jsonl",
            )
    finally:
        runtime.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
