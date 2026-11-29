"""Typed relation reasoning with learned spans and request-local named slots."""

from __future__ import annotations

import argparse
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
from learned_reader import HIDDEN, SpanReader
from native import Native
from memory import RelationMemory

S_START, S_END, D_START, D_END, Q_START, Q_START_END, Q_END, Q_END_END = range(8)
EDGE_TYPE = 8
QUERY_TYPE = 11
KINDS = 3
ROLES = 14
VERBS = ("requires", "feeds", "notifies")
ALIASES = ("depends on", "streams to", "alerts")
NAMES = (
    "camera controller",
    "capture service",
    "frame monitor",
    "event bridge",
    "image worker",
    "archive reader",
    "power sampler",
    "route planner",
    "alert dispatcher",
    "config loader",
    "clock service",
    "sensor hub",
    "memory writer",
    "policy checker",
    "metrics collector",
    "vision gateway",
    "task broker",
    "input relay",
    "camera filter",
    "report compiler",
    "trip engine",
    "radio adapter",
    "location service",
    "graph manager",
)
MODIFIERS = (
    "cedar",
    "ash",
    "reed",
    "elm",
    "pine",
    "birch",
    "oak",
    "beech",
    "alder",
    "fern",
    "maple",
    "willow",
)
HOLDOUT = (
    "amber",
    "violet",
    "silver",
    "topaz",
    "indigo",
    "bronze",
    "ivory",
    "copper",
    "jade",
    "ruby",
    "teal",
    "ochre",
)


@dataclass(frozen=True)
class GraphCase:
    ident: str
    split: str
    prompt: str
    fields: tuple
    truth: bool
    depth: int
    node_count: int
    graph: tuple
    request: tuple


def walk(edges, origin, schedule):
    states = {origin}
    for kind in schedule:
        states = {
            target for source, rel, target in edges if source in states and rel == kind
        }
    return states


def generate(
    seed,
    n,
    split,
    *,
    max_depth,
    combo=False,
    negative=False,
    feedback=False,
    wording=None,
):
    rng = random.Random(seed)
    examples = []
    for number in range(n):
        alternate = (
            wording
            if wording is not None
            else split in ("unseen-combinations", "new-layout", "online-test")
        )
        if negative:
            phrases = [
                "Draft a short maintenance update about the camera controller and report what you still need to check.",
                "What are some natural ways to introduce a new colleague to the capture service team?",
                "Summarize the purpose of a vision gateway. Include your assumptions and distinguish observations from conclusions.",
                "Write a two sentence explanation of why a clock service can drift after suspend.",
            ]
            text = (
                phrases[number % len(phrases)]
                + f" Use example number {rng.randrange(1000000)}."
            )
            examples.append(
                GraphCase(
                    f"{split}-{number}",
                    split,
                    PREFIX + "<|message_user|><|content_text|>" + text + SUFFIX + " ",
                    (),
                    False,
                    0,
                    0,
                    (),
                    (),
                )
            )
            continue
        depth = (
            rng.randint(max(2, max_depth - 2), max_depth)
            if split in ("longer", "new-layout")
            else rng.randint(1, max_depth)
        )
        nodes = rng.randint(max(9, depth + 3), 19 if split != "longer" else 24)
        nouns = rng.sample(NAMES, nodes)
        adjectives = MODIFIERS if split in ("train", "development") else HOLDOUT
        names = [rng.choice(adjectives) + " " + q for q in nouns]
        origin, destination = names[0], names[depth]
        policy = (
            (0, 2)
            if combo and number % 2 == 0
            else (1, 2)
            if combo
            else rng.choice(((0,), (1,), (2,), (0, 1)))
        )
        schedule = [rng.choice(policy) for _ in range(depth)]
        if combo and depth >= 2:
            schedule[:2] = policy
        real = [(names[i], schedule[i], names[i + 1]) for i in range(depth)]
        candidate = set(real)
        row_bound = max(depth + 2, nodes - 1) + rng.randint(0, 2)
        while len(candidate) < row_bound:
            a, b = rng.sample(names, 2)
            relation = rng.randrange(KINDS)
            candidate.add((a, relation, b))
        missing = set(candidate) - {real[depth // 2]}
        if destination in walk(missing, origin, schedule):
            # Build a missing-link control while preserving unrelated branches.
            missing = {e for e in missing if not (e[2] == destination)}
        expected = number % 2 == 0
        edges = sorted(candidate if expected else missing)
        assert (destination in walk(edges, origin, schedule)) == expected
        rng.shuffle(edges)
        fields = []
        text = PREFIX + "<|message_user|><|content_text|>"

        def append(value, first=None, last=None):
            nonlocal text
            if first is not None:
                fields.append((first, len(text) + 1))
            text += value
            if last is not None:
                fields.append((last, len(text)))

        def query():
            if feedback:
                append("Check the operational itinerary. Pivot from ")
            elif alternate:
                append("Under the stated notes, can a request travel from ")
            else:
                append("Can a request go from ")
            append(origin, Q_START, Q_START_END)
            append(" to ")
            append(destination, Q_END, Q_END_END)
            append(" by using these relation types in order: ")
            for i, kind in enumerate(schedule):
                if i:
                    append(", ")
                append(
                    ALIASES[kind] if feedback else VERBS[kind], last=QUERY_TYPE + kind
                )
            append("? Answer A for yes or B for no.\n")

        after = number % 2 == 0
        if not after:
            query()
        append("Observed dependencies\n")
        for idx, (a, kind, b) in enumerate(edges):
            if idx % 7 == 1:
                append(
                    "A status note mentioned "
                    + rng.choice(names)
                    + " with no graph changes.\n"
                )
            if alternate or feedback:
                append(a, S_START, S_END)
                append(" ")
                append(ALIASES[kind], last=EDGE_TYPE + kind)
                append(" ")
                append(b, D_START, D_END)
                append(".\n")
            else:
                append("The ")
                append(a, S_START, S_END)
                append(" ")
                append(VERBS[kind], last=EDGE_TYPE + kind)
                append(" the ")
                append(b, D_START, D_END)
                append(".\n")
        if after:
            query()
        text += SUFFIX + " "
        examples.append(
            GraphCase(
                f"{split}-{number}",
                split,
                text,
                tuple(fields),
                expected,
                depth,
                nodes,
                tuple(edges),
                (origin, destination, tuple(schedule)),
            )
        )
    return examples


def encode(case, tokenizer):
    encoded = tokenizer.encode(case.prompt, add_special_tokens=False)
    if len(encoded.ids) > 512:
        raise ValueError(f"{case.ident} has {len(encoded.ids)} tokens")
    positions = []
    for role, end in case.fields:
        positions.append(
            (role, next(i for i, (a, b) in enumerate(encoded.offsets) if a < end <= b))
        )
    return encoded.ids, positions


class EntityReader(SpanReader):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.GELU(), nn.Linear(96, ROLES))


def slots(scores, token_ids, tokenizer, threshold=0.0):
    # A token stream is used only to identify names at positions found by
    # the trained reader. No positions or entities are supplied by the caller.
    selected = [
        (scores[:, i] > threshold).nonzero().flatten().tolist() for i in range(ROLES)
    ]

    def match_spans(left, right):
        if len(left) != len(right) or any(
            a > b or b - a > 7 for a, b in zip(left, right)
        ):
            return None
        return [
            " ".join(tokenizer.decode(token_ids[a : b + 1]).lower().split())
            for a, b in zip(left, right)
        ]

    left = match_spans(selected[S_START], selected[S_END])
    right = match_spans(selected[D_START], selected[D_END])
    q0 = match_spans(selected[Q_START], selected[Q_START_END])
    q1 = match_spans(selected[Q_END], selected[Q_END_END])
    rel = sorted((p, i) for i in range(3) for p in selected[EDGE_TYPE + i])
    query = sorted((p, i) for i in range(3) for p in selected[QUERY_TYPE + i])
    if (
        not left
        or right is None
        or not q0
        or not q1
        or len(q0) != 1
        or len(q1) != 1
        or not query
    ):
        return None
    if len(left) != len(right) or len(left) != len(rel):
        return None
    graph = tuple((a, i, b) for a, (_, i), b in zip(left, rel, right))
    request = (q0[0], q1[0], tuple(i for _, i in query))
    return graph, request


def cache(runtime, tokenizer, binary_ids, examples, target):
    target.mkdir(exist_ok=True)
    for i, item in enumerate(examples):
        sequence, positions = encode(item, tokenizer)
        stored = []

        def copy(hidden):
            stored.append(hidden[0].half().clone())
            return None

        runtime.forward(sequence, binary_ids, copy)
        torch.save((stored[0], sequence, positions), target / f"{i:05}.pt")
        if (i + 1) % 100 == 0:
            print(json.dumps({"captured": i + 1}), flush=True)


def train(
    reader, training, dev, records, tokenizer, epochs, device, output, rate=0.002
):
    optim = torch.optim.AdamW(reader.parameters(), lr=rate)
    rng = random.Random(487)
    best = -1
    for epoch in range(epochs):
        rng.shuffle(training)
        errors = []
        for i in range(0, len(training), 12):
            examples = [
                torch.load(records / f"{j:05}.pt", weights_only=True)
                for j in training[i : i + 12]
            ]
            length = max(len(h) for h, _, _ in examples)
            hidden = torch.zeros(
                len(examples), length, HIDDEN, dtype=torch.float16, device=device
            )
            label = torch.zeros(len(examples), length, ROLES, device=device)
            mask = torch.zeros(len(examples), length, 1, device=device)
            for b, (h, _, indices) in enumerate(examples):
                hidden[b, : len(h)] = h.to(device)
                mask[b, : len(h)] = 1
                for role, pos in indices:
                    label[b, pos, role] = 1
            logits = reader(hidden)
            loss = F.binary_cross_entropy_with_logits(
                logits,
                label,
                reduction="none",
                pos_weight=logits.new_tensor(
                    [8, 8, 8, 8, 65, 65, 65, 65, 14, 14, 14, 32, 32, 32]
                ),
            )
            loss = (loss * mask).sum() / (mask.sum() * ROLES)
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
            errors.append(float(loss.detach()))
        correct = 0
        with torch.no_grad():
            for i, item in dev:
                h, ids, _ = torch.load(records / f"{i:05}.pt", weights_only=True)
                found = slots(reader(h[None].to(device))[0], ids, tokenizer)
                correct += int(
                    found is None
                    if not item.request
                    else found is not None
                    and (found[1][1] in walk(found[0], found[1][0], found[1][2]))
                    == item.truth
                )
        print(
            json.dumps(
                {
                    "entity_epoch": epoch + 1,
                    "loss": statistics.mean(errors),
                    "development_correct": correct,
                    "n": len(dev),
                }
            ),
            flush=True,
        )
        if correct > best:
            best = correct
            save_file({k: v.cpu() for k, v in reader.state_dict().items()}, str(output))
    reader.load_state_dict(load_file(output))


def evaluate(
    runtime,
    tokenizer,
    binary_ids,
    memory,
    reader,
    examples,
    device,
    output,
    *,
    gain=1.0,
):
    with output.open("x", encoding="utf-8") as stream, torch.no_grad():
        for item in examples:
            ids, _ = encode(item, tokenizer)
            for enabled in (False, True):
                diagnostics = {}

                def apply(hidden):
                    found = slots(reader(hidden.to(device))[0], ids, tokenizer)
                    diagnostics["active"] = found is not None
                    if found is None:
                        return None
                    graph, request = found
                    endpoints = walk(graph, request[0], request[2])
                    result = request[1] in endpoints
                    diagnostics.update(
                        graph_predict=result,
                        graph_edges=len(graph),
                        edge_exact=set(graph) == set(item.graph),
                        query_exact=request == item.request,
                        named_slot=sorted(endpoints) if result else [],
                    )
                    code = torch.tensor(int(not result), device=device)
                    residual = gain * memory.write(F.one_hot(code, 26).float())
                    return residual.cpu().numpy()

                logits, timing = runtime.forward(
                    ids, binary_ids, apply if enabled else None
                )
                answer = int(logits.argmax()) == 0
                stream.write(
                    json.dumps(
                        {
                            "arm": "named-slots" if enabled else "stock",
                            "id": item.ident,
                            "split": item.split,
                            "depth": item.depth,
                            "nodes": item.node_count,
                            "expected": item.truth,
                            "answer": answer,
                            "correct": (
                                not diagnostics.get("active")
                                if item.split == "unrelated"
                                else answer == item.truth
                                and (not enabled or diagnostics.get("active", False))
                            ),
                            "ms": timing[0],
                            "addon_ms": timing[1],
                            **diagnostics,
                        }
                    )
                    + "\n"
                )
                stream.flush()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--span-reader", type=Path)
    for arg in ("library", "gguf", "cuda", "cpu", "tokenizer", "weights", "output"):
        p.add_argument(f"--{arg}", type=Path, required=True)
    p.add_argument("--count", type=int, default=432)
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument(
        "--reader", type=Path, help="evaluate an existing reader without training"
    )
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    torch.manual_seed(81)
    torch.set_num_threads(4)
    device = args.device
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    ids = [tokenizer.encode(i, add_special_tokens=False).ids[0] for i in "AB"]
    runtime = Native(args.library, args.gguf, args.cuda, args.cpu, 8192)
    try:
        data = generate(72902, args.count, "train", max_depth=4) + generate(
            72903, 64, "development", max_depth=4
        )
        data += generate(72906, 48, "unrelated", max_depth=0, negative=True)
        tests = generate(72909, 48, "longer", max_depth=8) + generate(
            72912, 48, "unseen-combinations", max_depth=4, combo=True
        )
        tests += generate(72913, 48, "unrelated", max_depth=0, negative=True)
        reader = EntityReader().to(device)
        memory = RelationMemory(HIDDEN).to(device)
        memory.load_state_dict(load_file(args.weights))
        if args.reader:
            controls = (
                generate(87011, 32, "fresh-names", max_depth=4)
                + generate(
                    87012,
                    32,
                    "composition-only",
                    max_depth=4,
                    combo=True,
                    wording=False,
                )
                + generate(87013, 32, "wording-only", max_depth=4, wording=True)
            )
            reader.load_state_dict(load_file(args.reader))
            evaluate(
                runtime,
                tokenizer,
                ids,
                memory,
                reader,
                controls,
                device,
                args.output / "trials.jsonl",
            )
            return
        if args.span_reader is None:
            p.error("--span-reader is required when training a new entity reader")
        for case in data + tests:
            encode(case, tokenizer)
        cache(runtime, tokenizer, ids, data, args.output / "activations")
        initial = load_file(args.span_reader)
        reader.load_state_dict(
            {k: v for k, v in initial.items() if not k.startswith("head.")},
            strict=False,
        )
        train(
            reader,
            [i for i, c in enumerate(data) if c.split in ("train", "unrelated")],
            [(i, c) for i, c in enumerate(data) if c.split == "development"],
            args.output / "activations",
            tokenizer,
            args.epochs,
            device,
            args.output / "entity-reader.safetensors",
        )
        evaluate(
            runtime,
            tokenizer,
            ids,
            memory,
            reader,
            tests,
            device,
            args.output / "trials.jsonl",
        )
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
