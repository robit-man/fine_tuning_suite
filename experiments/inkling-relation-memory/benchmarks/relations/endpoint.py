"""Train a span reader for open-ended named endpoints in Inkling's normal chat."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import statistics

from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
import torch
from torch import nn

from answer_only import PREFIX
from entity_slots import (
    ALIASES,
    VERBS,
    MODIFIERS,
    HOLDOUT,
    NAMES,
    EDGE_TYPE,
    QUERY_TYPE,
    Q_START,
    Q_START_END,
    S_START,
    S_END,
    D_START,
    D_END,
    cache,
    encode,
    walk,
)
from learned_reader import HIDDEN, SpanReader
from native import Native

ROLES = 15
INTENT = 14
USER = "<|message_user|><|content_text|>"
END = "<|end_message|>"
TRAIN_TERMS = (VERBS, ALIASES, ("needs", "sends to", "pages"))
NEW_TERMS = ("relies on", "forwards to", "signals")
NOVEL_NAMES = (
    "copy desk",
    "floor coordinator",
    "sorting bay",
    "curation desk",
    "water gauge",
    "flow limiter",
    "winding drum",
    "delivery pod",
    "actuator journal",
    "analyst queue",
    "spindle driver",
    "survey form",
    "message ledger",
    "process console",
    "tachometer host",
    "layout studio",
    "supply terminal",
    "service crate",
    "vent monitor",
    "signal vessel",
    "preservation store",
    "fleet relay",
    "thermal archive",
    "cart mapper",
)
PROMPTS = (
    (
        "Which component do you reach from ",
        " if you follow, in order, ",
        "? Give the exact name.",
    ),
    (
        "Find the endpoint. Begin at ",
        " and take these relations: ",
        ". Reply with the component name.",
    ),
    (
        "Starting from ",
        ", trace this ordered route: ",
        ". What is the final component?",
    ),
    ("Name the final service after leaving ", " along the following relations: ", "."),
    ("Identify the final node. Start at ", " and follow ", ". Use its complete name."),
    ("Report the service reached from ", ". The relation sequence is ", "."),
)
NOVEL_PROMPTS = (
    (
        "Where does the request land after starting at ",
        " and taking these handoffs: ",
        "? Use the full service name.",
    ),
    (
        "Give the full name of the eventual destination. Use ",
        " as the origin with this itinerary: ",
        ".",
    ),
)
NON_ROUTE = (
    "Show me the parts with the most outgoing connections and explain what that means.",
    "Clean up these notes for the maintenance team. Keep all original identifiers.",
    "Summarize the inventory and describe how one service is named.",
    "Create a Python dataclass for a service record. Include a short example.",
    "Which service appears first alphabetically? Reply with the exact name.",
    "List every referenced component exactly once in alphabetical order.",
    "Why do systems represent dependencies as graphs? Use these notes to illustrate.",
    "Explain two ways to inspect a stuck worker on a Linux host.",
)


@dataclass(frozen=True)
class EndpointCase:
    ident: str
    text: str
    prompt: str
    fields: tuple
    expected: str | None
    scenario: str
    hops: int


def cases(seed, count, split):
    randomizer = random.Random(seed)
    results = []
    for i in range(count):
        novel = split == "unseen"
        scenario = ("none", "branch", "missing", "unique", "unique", "unique")[i % 6]
        if split == "negative":
            scenario = ("none", "branch", "missing")[i % 3]
        maximum = 6 if split == "longer" else 4
        depth = randomizer.randint(5 if split == "longer" else 1, maximum)
        nodes = randomizer.sample(
            NOVEL_NAMES if novel else NAMES, randomizer.randint(9, 16)
        )
        labels = MODIFIERS if split in ("train", "dev") else HOLDOUT
        names = [randomizer.choice(labels) + " " + name for name in nodes]
        origin, target = names[0], names[depth]
        schedule = tuple(randomizer.randrange(3) for _ in range(depth))
        launch_terms = randomizer.choice(TRAIN_TERMS) if not novel else NEW_TERMS
        chain = [
            (names[j], relation, names[j + 1]) for j, relation in enumerate(schedule)
        ]
        other = names[depth + 1 :]
        edges = set(chain)
        if scenario == "missing":
            edges.remove(chain[randomizer.randrange(len(chain))])
        if scenario == "branch":
            edges.add((names[depth - 1], schedule[-1], other[0]))
        # Keep the unique, branching and missing cases exact while adding
        # distractor links, back-edges, and names outside the reachable path.
        desired = (
            {target}
            if scenario not in ("branch", "missing")
            else ({target, other[0]} if scenario == "branch" else set())
        )
        for _ in range(45):
            if len(edges) >= len(names) + 2:
                break
            left, right = randomizer.sample(names, 2)
            candidate = (left, randomizer.randrange(3), right)
            trial = edges | {candidate}
            if walk(trial, origin, schedule) == desired:
                edges = trial
        assert walk(edges, origin, schedule) == desired
        facts = sorted(edges)
        randomizer.shuffle(facts)
        fields = []
        text = ""

        def add(part, start=None, end=None):
            nonlocal text
            if start is not None:
                fields.append((start, len(PREFIX + USER) + len(text) + 1))
            text += part
            if end is not None:
                fields.append((end, len(PREFIX + USER) + len(text)))

        def question():
            if scenario == "none":
                add(randomizer.choice(NON_ROUTE) + "\n")
                return
            lead, middle, ending = randomizer.choice(
                NOVEL_PROMPTS if novel else PROMPTS
            )
            # The marked request token is the lead's final word. The
            # projection token itself and its neighbours learn the intent.
            add(lead.rstrip(), end=INTENT)
            add(" ")
            add(origin, Q_START, Q_START_END)
            add(middle)
            for j, relation in enumerate(schedule):
                if j:
                    add(randomizer.choice((", ", " then ", "; ")))
                add(launch_terms[relation], end=QUERY_TYPE + relation)
            add(ending + "\n")

        def evidence():
            add(
                randomizer.choice(
                    ("Service notes\n", "Current routes\n", "Recorded links\n", "")
                )
            )
            for left, kind, right in facts:
                terms = NEW_TERMS if novel else randomizer.choice(TRAIN_TERMS)
                add(randomizer.choice(("- ", "The ", "", "  ")))
                add(left, S_START, S_END)
                add(" ")
                add(terms[kind], end=EDGE_TYPE + kind)
                add(randomizer.choice((" ", " the ")))
                add(right, D_START, D_END)
                add(randomizer.choice((".\n", "\n", ";\n")))
                if randomizer.randrange(10) == 1:
                    add(
                        "Earlier logs briefly mentioned "
                        + randomizer.choice(names)
                        + ".\n"
                    )

        if i % 2:
            evidence()
            question()
        else:
            question()
            evidence()
        # Include requests with no relation evidence so the reader must
        # separate an endpoint task from unrelated requests of similar length.
        if scenario == "none" and i % 12 == 0:
            fields.clear()
            text = randomizer.choice(NON_ROUTE)
        expected = target if scenario == "unique" else None
        results.append(
            EndpointCase(
                f"{split}-{i:04}",
                text,
                PREFIX + USER + text + END,
                tuple(fields),
                expected,
                scenario,
                depth,
            )
        )
    return results


def datasets(count):
    return {
        "train": cases(38812, count, "train"),
        "dev": cases(44991, 120, "dev"),
        "familiar": cases(59382, 90, "familiar"),
        "longer": cases(61710, 90, "longer"),
        "unseen": cases(71021, 90, "unseen"),
        "negative": cases(72021, 48, "negative"),
    }


class EndpointReader(SpanReader):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.GELU(), nn.Linear(96, ROLES))


def infer(scores, sequence, tokenizer):
    hits = [(scores[:, role] > 0).nonzero().flatten().tolist() for role in range(ROLES)]
    if len(hits[INTENT]) != 1:
        return None
    relations = sorted(
        (pos, kind) for kind in range(3) for pos in hits[EDGE_TYPE + kind]
    )
    steps = sorted((pos, kind) for kind in range(3) for pos in hits[QUERY_TYPE + kind])
    left, left_end, right, right_end = [
        hits[i] for i in (S_START, S_END, D_START, D_END)
    ]
    start, start_end = hits[Q_START], hits[Q_START_END]
    if (
        len(start) != 1
        or len(start_end) != 1
        or not 1 <= len(steps) <= 12
        or not relations
    ):
        return None
    if (
        len({pos for pos, _ in steps}) != len(steps)
        or not start[0] <= start_end[0] < steps[0][0]
    ):
        return None
    if len({len(part) for part in (relations, left, left_end, right, right_end)}) != 1:
        return None

    def name(first, last):
        if not 0 <= last - first <= 11:
            return None
        return (
            " ".join(tokenizer.decode(sequence[first : last + 1]).split()).lower()
            or None
        )

    edges = []
    for index, (pos, kind) in enumerate(relations):
        a, b = left[index], right[index]
        if not a <= left_end[index] < pos < b <= right_end[index]:
            return None
        if index and right_end[index - 1] >= a:
            return None
        u, v = name(a, left_end[index]), name(b, right_end[index])
        if not u or not v:
            return None
        edges.append((u, kind, v))
    origin = name(start[0], start_end[0])
    reached = walk(edges, origin, tuple(kind for _, kind in steps))
    return next(iter(reached)) if len(reached) == 1 else None


def fit(
    reader,
    records,
    items,
    split,
    tokenizer,
    device,
    epochs,
    output,
    *,
    select=None,
    rate=0.0014,
):
    rng = random.Random(880714)
    optimizer = torch.optim.AdamW(reader.parameters(), lr=rate)
    weights = torch.tensor(
        [7, 7, 7, 7, 40, 40, 1, 1, 14, 14, 14, 32, 32, 32, 60], device=device
    )
    best = (-1, 0)
    trained = list(range(split))
    for epoch in range(epochs):
        rng.shuffle(trained)
        losses = []
        reader.train()
        for offset in range(0, len(trained), 16):
            group = trained[offset : offset + 16]
            records_batch = [
                torch.load(records / f"{i:05}.pt", weights_only=True) for i in group
            ]
            length = max(len(x[1]) for x in records_batch)
            hidden = torch.zeros(
                len(group), length, HIDDEN, dtype=torch.float16, device=device
            )
            targets = torch.zeros(len(group), length, ROLES, device=device)
            mask = torch.zeros(len(group), length, 1, device=device)
            for j, (states, ids, gold) in enumerate(records_batch):
                hidden[j, : len(ids)] = states
                mask[j, : len(ids)] = 1
                for field, position in gold:
                    targets[j, position, field] = 1
            pred = reader(hidden)
            loss = nn.functional.binary_cross_entropy_with_logits(
                pred, targets, pos_weight=weights, reduction="none"
            )
            loss = (loss * mask).sum() / (mask.sum() * ROLES)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        reader.eval()
        with torch.no_grad():
            expected = [(i, item) for i, item in enumerate(items) if i >= split]
            answers = []
            for i, item in expected:
                states, ids, _ = torch.load(records / f"{i:05}.pt", weights_only=True)
                got = infer(reader(states.unsqueeze(0).to(device))[0], ids, tokenizer)
                answers.append((got, item.expected))
            correct = sum(a == b for a, b in answers)
            bad = sum(a is not None and a != b for a, b in answers)
        report = {
            "epoch": epoch + 1,
            "loss": statistics.mean(losses),
            "correct": correct,
            "wrong_activation": bad,
            "n": len(answers),
        }
        print(json.dumps(report), flush=True)
        rank = select(answers) if select is not None else (correct, -bad)
        if rank is not None and rank > best:
            best = rank
            save_file(
                {k: v.detach().cpu() for k, v in reader.state_dict().items()},
                str(output),
            )


@torch.no_grad()
def measure(runtime, reader, tokenizer, label_ids, examples, device, output):
    with output.open("x") as rows:
        for split, values in examples.items():
            correct = 0
            for item in values:
                ids, _ = encode(item, tokenizer)
                records = {}

                def read(states):
                    records["answer"] = infer(
                        reader(states.to(device))[0], ids, tokenizer
                    )
                    return None

                _, (wall, addon) = runtime.forward(ids, label_ids, read)
                answer = records["answer"]
                correct += answer == item.expected
                rows.write(
                    json.dumps(
                        {
                            "id": item.ident,
                            "split": split,
                            "scenario": item.scenario,
                            "expected": item.expected,
                            "candidate": answer,
                            "hops": item.hops,
                            "wall_ms": wall,
                            "reader_ms": addon,
                        }
                    )
                    + "\n"
                )
                rows.flush()
            print(
                json.dumps({"split": split, "correct": correct, "n": len(values)}),
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("library", "gguf", "cuda", "cpu", "tokenizer", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--initializer", type=Path)
    parser.add_argument("--reader", type=Path)
    parser.add_argument("--count", type=int, default=1080)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(51790)
    device = args.device
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    label = tokenizer.encode("A", add_special_tokens=False).ids
    data = datasets(args.count)
    base, dev = data.pop("train"), data.pop("dev")
    for item in [*base, *dev, *(v for group in data.values() for v in group)]:
        encode(item, tokenizer)
    reader = EndpointReader().to(device)
    runtime = Native(args.library, args.gguf, args.cuda, args.cpu, 8192)
    try:
        checkpoint = args.reader
        if checkpoint is None:
            if args.initializer:
                weights = load_file(args.initializer)
                reader.load_state_dict(
                    {k: v for k, v in weights.items() if not k.startswith("head.")},
                    strict=False,
                )
            records = output / "activations"
            cache(runtime, tokenizer, label, base + dev, records)
            checkpoint = output / "endpoint-reader.safetensors"
            fit(
                reader,
                records,
                base + dev,
                len(base),
                tokenizer,
                device,
                args.epochs,
                checkpoint,
            )
        reader.load_state_dict(load_file(checkpoint))
        reader.eval()
        measure(
            runtime,
            reader,
            tokenizer,
            label,
            data,
            device,
            output / "endpoint-trials.jsonl",
        )
        print(
            json.dumps({"sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest()})
        )
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
