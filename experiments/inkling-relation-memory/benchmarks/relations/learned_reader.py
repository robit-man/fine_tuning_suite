"""Learn the positions of relation fields from frozen Inkling prompt activations."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import random
import statistics

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

from answer_only import PREFIX, SUFFIX
from data import LABELS, original, generated
from memory import RelationMemory
from native import Native

HIDDEN = 2304
ROLES = 4
ROWS = 26


@dataclass(frozen=True)
class ReaderCase:
    ident: str
    split: str
    prompt: str
    ends: tuple
    answer: int
    start: int
    budget: int
    edges: tuple
    marks: tuple


def render(case, rng, split, after, distractors, dialect):
    query_words = [
        ("Start at ", ". Follow exactly ", " mappings, then give the final letter."),
        (
            "Begin with ",
            ". Advance through ",
            " links and return the resulting letter.",
        ),
        ("Take ", " as the starting entity and make ", " dependency hops."),
        ("Initial entity ", ". Traverse ", " edges and give the resulting letter."),
        ("Trace from ", " through ", " connections and name the endpoint."),
        ("Use ", " as the origin. Carry out ", " consecutive relation transitions."),
    ]
    patterns = [
        ("", " -> ", ""),
        ("Service ", " requires component ", " before launch."),
        ("Component ", " points to ", "."),
        ("The next item for ", " is ", "."),
        ("A handoff from ", " lands at ", "."),
        ("The successor to ", " is defined as ", "."),
    ]
    # Hold out wordings independently of the graph seeds. Each distribution
    # includes query-first and query-last layouts and shuffled fact order.
    question_style = rng.randrange(4) if dialect == "seen" else rng.randrange(4, 6)
    q0, q1, q2 = query_words[question_style]
    question = q0 + LABELS[case.steps[0]] + q1 + str(case.hops) + q2 + "\n"
    qs = len(q0) + 1
    qb = len(q0) + 1 + len(q1) + len(str(case.hops))
    entries = [(u, v, False) for u, v in case.edges]
    notes = (
        "The monitoring service saw ",
        "Deployment logs mentioned ",
        "A test runner printed ",
    )
    for _ in range(distractors):
        entries.append((rng.randrange(26), rng.randrange(26), True))
    rng.shuffle(entries)
    body = "Recorded facts\n"
    src, dst, aligned_edges, marks = [], [], [], []
    for u, v, distractor in entries:
        if distractor:
            body += (
                rng.choice(notes)
                + LABELS[u]
                + " and "
                + LABELS[v]
                + " in a status update.\n"
            )
            continue
        form = rng.randrange(4) if dialect == "seen" else rng.randrange(4, 6)
        lead, middle, tail = patterns[form]
        if rng.randrange(5) == 0:
            lead, middle, tail = "Component ", " is required by service ", "."
            dst.append(len(body + lead) + 1)
            src.append(len(body + lead + LABELS[v] + middle) + 1)
            body += lead + LABELS[v] + middle + LABELS[u] + tail + "\n"
        else:
            src.append(len(body + lead) + 1)
            dst.append(len(body + lead + LABELS[u] + middle) + 1)
            body += lead + LABELS[u] + middle + LABELS[v] + tail + "\n"
        aligned_edges.append((u, v))
        marks.append(form)
    frame = PREFIX + "<|message_user|><|content_text|>"
    q_offset = len(frame) + (len(body) if after else 0)
    fact_offset = len(frame) + (0 if after else len(question))
    prompt = (
        frame
        + (body + question if after else question + body)
        + "Reply with one letter."
        + SUFFIX
        + " "
    )
    return ReaderCase(
        case.ident,
        split,
        prompt,
        (
            qs + q_offset,
            qb + q_offset,
            tuple(i + fact_offset for i in src),
            tuple(i + fact_offset for i in dst),
        ),
        case.answer,
        case.steps[0],
        case.hops,
        tuple(aligned_edges),
        (after, distractors, dialect, tuple(marks)),
    )


def cases(train_count):
    rng = random.Random(61793)
    train = generated(7192, train_count)
    dev = generated(38195, 96)
    examples = []
    for split, items, dialect in (
        ("train", train, "seen"),
        ("development", dev, "seen"),
        ("fresh-seen", original(5843), "seen"),
        ("unseen-wording", original(15077), "unseen"),
        ("unseen-after-distractors", original(17021), "unseen"),
    ):
        for i, case in enumerate(items):
            after = i % 2 == 0 or split == "unseen-after-distractors"
            noise = (
                rng.randrange(8)
                if split != "unseen-after-distractors"
                else rng.randint(5, 9)
            )
            examples.append(render(case, rng, split, after, noise, dialect))
    assert len({c.prompt for c in examples}) == len(examples)
    return examples


def prepare(case, tokenizer):
    encoded = tokenizer.encode(case.prompt, add_special_tokens=False)
    if len(encoded.ids) > 512:
        raise ValueError(f"{case.ident} exceeds the frozen prefill microbatch")

    def align(end):
        return next(
            i for i, (left, right) in enumerate(encoded.offsets) if left < end <= right
        )

    start, budget, source, dest = case.ends
    positions = (
        align(start),
        align(budget),
        [align(x) for x in source],
        [align(x) for x in dest],
    )
    return encoded.ids, positions


class SpanReader(nn.Module):
    def __init__(self, width=96):
        super().__init__()
        self.norm = nn.LayerNorm(HIDDEN)
        self.input = nn.Linear(HIDDEN, width)
        self.context = nn.Conv1d(width, width, 5, padding=2, groups=width)
        self.head = nn.Sequential(nn.GELU(), nn.Linear(width, ROLES))

    def forward(self, hidden):
        projected = self.input(self.norm(hidden.float()))
        local = self.context(projected.transpose(1, 2)).transpose(1, 2)
        return self.head(projected + local)

    def locate(self, hidden):
        scores = self(hidden)
        return {
            "start": scores[..., 0].argmax(1),
            "hop_positions": scores[..., 1].argmax(1),
            "sources": scores[..., 2].topk(ROWS, dim=1).indices.sort(dim=1).values,
            "destinations": scores[..., 3].topk(ROWS, dim=1).indices.sort(dim=1).values,
        }


def tensors(positions, device):
    start, budget, source, destination = positions
    return {
        name: torch.tensor(value, device=device)
        for name, value in {
            "start": [start],
            "hop_positions": [budget],
            "sources": [source],
            "destinations": [destination],
        }.items()
    }


def cache_states(runtime, tokenizer, ids, items, output):
    for i, case in enumerate(items):
        sequence, positions = prepare(case, tokenizer)
        captured = []

        def cache(hidden):
            captured.append(hidden[0].half().clone())
            return None

        runtime.forward(sequence, ids, cache)
        torch.save((captured[0], positions), output / f"{i:05}.pt")
        if (i + 1) % 100 == 0:
            print(json.dumps({"captured": i + 1}), flush=True)


def load_batch(path, indices, items, device):
    entries = [torch.load(path / f"{i:05}.pt", weights_only=True) for i in indices]
    size = max(hidden.size(0) for hidden, _ in entries)
    hidden = torch.zeros(len(indices), size, HIDDEN, dtype=torch.float16, device=device)
    target = torch.zeros(len(indices), size, ROLES, device=device)
    valid = torch.zeros(len(indices), size, 1, dtype=torch.bool, device=device)
    fields = defaultdict(list)
    for j, (vector, positions) in enumerate(entries):
        hidden[j, : len(vector)] = vector.to(device)
        valid[j, : len(vector)] = True
        start, budget, source, destination = positions
        for channel, where in enumerate(([start], [budget], source, destination)):
            target[j, where, channel] = 1
        for key, values in tensors(positions, device).items():
            fields[key].append(values)
    fields = {key: torch.cat(values) for key, values in fields.items()}
    examples = [items[i] for i in indices]
    return hidden, valid, target, fields, examples


def fit_epoch(reader, memory, optim, train, cache, items, device):
    total = []
    for i in range(0, len(train), 12):
        h, valid, targets, fields, sample = load_batch(
            cache, train[i : i + 12], items, device
        )
        scores = reader(h)
        locator_loss = F.binary_cross_entropy_with_logits(
            scores,
            targets,
            reduction="none",
            pos_weight=scores.new_tensor([80, 80, 7, 7]),
        )
        locator_loss = (locator_loss * valid).sum() / (4 * valid.sum())
        expected_edges = torch.tensor([x.edges for x in sample], device=device)
        expected_start = torch.tensor([x.start for x in sample], device=device)
        expected_steps = torch.tensor([x.budget - 1 for x in sample], device=device)
        left, right, start, budget, _ = memory.extract(h, fields)
        value_loss = (
            F.cross_entropy(left.flatten(0, 1), expected_edges[..., 0].flatten())
            + F.cross_entropy(right.flatten(0, 1), expected_edges[..., 1].flatten())
            + F.cross_entropy(start, expected_start)
            + F.cross_entropy(budget, expected_steps)
        ) / 4
        loss = locator_loss + value_loss
        optim.zero_grad(set_to_none=True)
        loss.backward()
        optim.step()
        total.append(float(loss.detach()))
    return total


def train_reader(reader, memory, cache, items, epochs, device, output):
    params = list(reader.parameters()) + [
        p for n, p in memory.named_parameters() if n != "write.weight"
    ]
    memory.write.requires_grad_(False)
    optim = torch.optim.AdamW(params, lr=0.002)
    train = [i for i, c in enumerate(items) if c.split == "train"]
    validation = [i for i, c in enumerate(items) if c.split == "development"]
    rng = random.Random(1707)
    best = -1
    for epoch in range(epochs):
        rng.shuffle(train)
        total = fit_epoch(reader, memory, optim, train, cache, items, device)
        correct = 0
        with torch.no_grad():
            for i in validation:
                h, _, _, _, sample = load_batch(cache, [i], items, device)
                result = memory(h, reader.locate(h))
                correct += int(result["prediction"].argmax()) == sample[0].answer
        print(
            json.dumps(
                {
                    "epoch": epoch + 1,
                    "loss": statistics.mean(total),
                    "development_latent_correct": correct,
                }
            ),
            flush=True,
        )
        if correct > best:
            best = correct
            save_file(reader.cpu().state_dict(), str(output / "reader.safetensors"))
            save_file(
                memory.cpu().state_dict(), str(output / "adapted-memory.safetensors")
            )
            reader.to(device)
            memory.to(device)
    reader.load_state_dict(load_file(output / "reader.safetensors"))
    memory.load_state_dict(load_file(output / "adapted-memory.safetensors"))


def measure(
    runtime,
    tokenizer,
    label_ids,
    items,
    original_memory,
    memory,
    reader,
    output,
    device,
):
    settings = (
        "stock",
        "original-oracle-spans",
        "adapted-oracle-spans",
        "learned-spans",
    )
    stats = defaultdict(list)
    with output.open("x", encoding="utf-8") as stream, torch.no_grad():
        for case in items:
            if case.split in ("train", "development"):
                continue
            ids, positions = prepare(case, tokenizer)
            oracle = tensors(positions, device)
            for arm in settings:
                diagnostics = {}

                def apply(hidden):
                    hidden = hidden.to(device)
                    if arm == "learned-spans":
                        lookup = reader.locate(hidden)
                        diagnostics["fields_exact"] = all(
                            torch.equal(oracle[k], v) for k, v in lookup.items()
                        )
                    else:
                        lookup = oracle
                    block = original_memory if arm.startswith("original") else memory
                    result = block(hidden, lookup)
                    diagnostics["latent_answer"] = int(result["prediction"].argmax())
                    return result["residual"].reshape(-1).float().cpu().numpy()

                probs, (latency, addon) = runtime.forward(
                    ids, label_ids, apply if arm != "stock" else None
                )
                answer = int(probs.argmax())
                row = {
                    "arm": arm,
                    "split": case.split,
                    "id": case.ident,
                    "hops": case.budget,
                    "after": case.marks[0],
                    "distractors": case.marks[1],
                    "expected": case.answer,
                    "answer": answer,
                    "correct": answer == case.answer,
                    "ms": latency,
                    "addon_ms": addon,
                    **diagnostics,
                }
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                stats[arm, case.split].append(row)
    return {
        "/".join(k): {
            "n": len(rows),
            "correct": sum(r["correct"] for r in rows),
            "latency_ms": statistics.median(r["ms"] for r in rows),
            "callback_ms": statistics.median(r["addon_ms"] for r in rows),
            "fields_exact": sum(r.get("fields_exact", False) for r in rows),
        }
        for k, rows in stats.items()
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("library", "gguf", "cpu", "cuda", "tokenizer", "weights", "output"):
        p.add_argument(f"--{arg}", type=Path, required=True)
    p.add_argument("--count", type=int, default=576)
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--reuse-cache", action="store_true")
    args = p.parse_args()
    torch.manual_seed(71)
    torch.set_num_threads(4)
    device = "cuda"
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / "activations"
    cache.mkdir(exist_ok=True)
    items = cases(args.count)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    ids = [tokenizer.encode(x, add_special_tokens=False).ids[0] for x in LABELS]
    runtime = Native(args.library, args.gguf, args.cuda, args.cpu, 8192)
    try:
        training = [case for case in items if case.split in ("train", "development")]
        if not args.reuse_cache:
            cache_states(runtime, tokenizer, ids, training, cache)
        original_memory = RelationMemory(HIDDEN).to(device).eval()
        original_memory.load_state_dict(load_file(args.weights))
        adapted = RelationMemory(HIDDEN).to(device).eval()
        adapted.load_state_dict(original_memory.state_dict())
        reader = SpanReader().to(device)
        train_reader(reader, adapted, cache, items, args.epochs, device, args.output)
        report = measure(
            runtime,
            tokenizer,
            ids,
            items,
            original_memory,
            adapted,
            reader,
            args.output / "trials.jsonl",
            device,
        )
        (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
