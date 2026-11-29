"""Frozen-checkpoint transfer to prose dependencies and historical flight reachability."""
from __future__ import annotations

import argparse
from collections import defaultdict, deque
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import time

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

from answer_only import PREFIX, SUFFIX
from data import LABELS, original
from memory import RelationMemory, by_token
from native import Native

ROUTE_SHA = "bd373706238134f619c624c606dccc74c05c2582a977c489c81de501735f2390"
ROUTE_REV = "0040481055b69f4c8f01ebdc8ac4feea148be32e"
OPEN = PREFIX + "<|message_user|><|content_text|>"
CLOSE = SUFFIX + " "
INTRO = "Each line of the lookup table maps its left letter to its right letter. "


@dataclass(frozen=True)
class Case:
    ident: str
    family: str
    form: str
    prompt: str
    spans: tuple
    edges: tuple
    start: int
    budget: int
    expected: int
    target: int | None = None


def align(offsets, end):
    return next(i for i, (left, right) in enumerate(offsets) if left < end <= right)


def route_facts(edges, kind, aliases):
    text = ""
    sources, destinations = [], []
    for u, v in edges:
        s, d = LABELS[u], LABELS[v]
        if kind == "arrow":
            lead, middle, tail = "", " -> ", ""
        elif kind == "dependency-prose":
            lead, middle, tail = "Service ", " requires component ", " before launch."
        else:
            lead, middle, tail = "", f" ({aliases[u]}) flies to ", f" ({aliases[v]})."
        sources.append(len(text + lead + s))
        destinations.append(len(text + lead + s + middle + d))
        text += lead + s + middle + d + tail + "\n"
    return text.rstrip("\n"), sources, destinations


def dependency_cases(limit):
    items = sorted(original(45179), key=lambda item: item.ident)
    for item in items[:limit]:
        start = LABELS[item.steps[0]]
        query = (f"{OPEN}{INTRO}Start at {start}. Follow exactly {item.hops} mappings, "
                 "taking the right letter at each step. Return the final letter only.\n\nLookup table\n")
        for form in ("arrow", "dependency-prose"):
            text, src, dst = route_facts(item.edges, form, {})
            yield Case(item.ident, "dependency", form, query + text + CLOSE,
                       (query.index("Start at ") + len("Start at X"),
                        query.index("Follow exactly ") + len("Follow exactly ") + len(str(item.hops)),
                        [len(query) + i for i in src], [len(query) + i for i in dst]),
                       item.edges, item.steps[0], item.hops, item.answer)


def load_routes(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != ROUTE_SHA:
        raise ValueError("OpenFlights file does not match the pinned snapshot")
    flights = defaultdict(set)
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.reader(stream):
            u, v = row[2].upper(), row[4].upper()
            if len(u) == len(v) == 3 and u.isalpha() and v.isalpha() and u != v and row[7] == "0":
                flights[u].add(v)
    return {key: sorted(links) for key, links in flights.items()}


def reachable(edges, origin, destination, budget):
    links = defaultdict(set)
    for start, end in edges:
        links[start].add(end)
    queue = deque([(origin, 0)])
    visited = {origin}
    while queue:
        node, dist = queue.popleft()
        if node == destination:
            return True
        if dist < budget:
            for nxt in links[node] - visited:
                visited.add(nxt)
                queue.append((nxt, dist + 1))
    return False


def flight_cases(flights, pairs, seed=21419):
    rng = random.Random(seed)
    airports = sorted(flights)
    chosen = set()
    count = 0
    for _ in range(3000):
        if count == pairs:
            return
        path = [rng.choice(airports)]
        depth = (count % 4) + 2
        while len(path) <= depth:
            next_places = sorted(set(flights.get(path[-1], ())) - set(path))
            if not next_places:
                break
            path.append(rng.choice(next_places))
        if len(path) != depth + 1:
            continue
        main = list(zip(path, path[1:]))
        critical = main[depth // 2]
        if tuple(path) in chosen:
            continue
        nodes = set(path)
        routes = set(main)
        for sweep in range(60):
            u = rng.choice(sorted(nodes))
            possible = flights.get(u, ())
            if not possible:
                continue
            v = rng.choice(possible)
            if v not in nodes and len(nodes) >= 21:
                continue
            routes.add((u, v))
            nodes.add(v)
            if len(routes) >= 26:
                break
        if len(routes) < 17:
            continue
        closed = routes - {critical}
        if reachable(closed, path[0], path[-1], depth):
            continue
        chosen.add(tuple(path))
        order = sorted(nodes)
        rng.shuffle(order)
        ids = {code: i for i, code in enumerate(order)}
        from_id, to_id = ids[path[0]], ids[path[-1]]
        alias = {i: code for code, i in ids.items()}
        shuffled = sorted(routes)
        rng.shuffle(shuffled)
        count += 1
        for variant, truth in (("available", True), ("closure", False)):
            facts = shuffled if truth else [fact for fact in shuffled if fact != critical]
            edges = tuple((ids[u], ids[v]) for u, v in facts)
            assert reachable(edges, from_id, to_id, depth) is truth
            for form in ("arrow", "airport-prose"):
                query = (f"{OPEN}Use only the listed one-way flights. Can a passenger travel from airport "
                         f"{LABELS[from_id]} to airport {LABELS[to_id]} using at most {depth} flights? "
                         "Reply A for yes or B for no.\n\nRoutes\n")
                text, src, dst = route_facts(edges, form, alias)
                yield Case(f"route-{count:02}-{variant}", "flights", form, query + text + CLOSE,
                           (0, 0, [len(query) + i for i in src], [len(query) + i for i in dst]),
                           edges, from_id, depth, 0 if truth else 1, to_id)
    raise RuntimeError(f"generated only {count}/{pairs} route pairs")


def score(runtime, tokenizer, adapter, cases, output):
    label_ids = [tokenizer.encode(x, add_special_tokens=False).ids for x in LABELS]
    if any(len(x) != 1 for x in label_ids):
        raise ValueError("required single-token answers")
    with output.open("x", encoding="utf-8") as stream, torch.no_grad():
        for i, case in enumerate(cases):
            tokens = tokenizer.encode(case.prompt, add_special_tokens=False)
            start, budget, sources, destinations = case.spans
            batch = {key: torch.tensor(value) for key, value in {
                "sources": [[align(tokens.offsets, pos) for pos in sources]],
                "destinations": [[align(tokens.offsets, pos) for pos in destinations]],
            }.items()}
            ids = [x[0] for x in label_ids[:2 if case.target is not None else 26]]
            if case.target is None:
                batch.update(start=torch.tensor([align(tokens.offsets, start)]),
                             hop_positions=torch.tensor([align(tokens.offsets, budget)]))

            def memory(hidden):
                if case.target is None:
                    result = adapter(hidden, batch)
                    return result["residual"].reshape(-1).numpy()
                left = adapter.source(by_token(hidden, batch["sources"]).float()).argmax(-1)[0].tolist()
                right = adapter.destination(by_token(hidden, batch["destinations"]).float()).argmax(-1)[0].tolist()
                projected = tuple(zip(left, right))
                facts["edges_correct"] = sum(e == p for e, p in zip(case.edges, projected))
                facts["edges_total"] = len(case.edges)
                # This arm explicitly traverses the learned edge reads. Its arguments
                # are the requested endpoints and hop bound, with no oracle edges.
                prediction = int(not reachable(projected, case.start, case.target, case.budget))
                facts["graph_prediction"] = prediction
                state = torch.nn.functional.one_hot(torch.tensor(prediction), 26).float()
                return adapter.write(state).numpy()

            for adapted in ((False, True) if i % 2 == 0 else (True, False)):
                facts = {}
                clock = time.perf_counter()
                logits, times = runtime.forward(tokens.ids, ids, memory if adapted else None)
                latency = 1000 * (time.perf_counter() - clock)
                prediction = int(logits.argmax())
                arm = ("frontier" if case.target is not None else "serial") if adapted else "stock"
                stream.write(json.dumps({"family": case.family, "format": case.form, "id": case.ident,
                    "prompt_sha256": hashlib.sha256(case.prompt.encode()).hexdigest(),
                    "arm": arm, "budget": case.budget, "answer": prediction, "expected": case.expected,
                    "correct": prediction == case.expected, "ms": latency, "addon_ms": times[1], **facts}) + "\n")
                stream.flush()


def summarize(output):
    groups = defaultdict(list)
    for ln in output.read_text().splitlines():
        row = json.loads(ln)
        groups[row["family"], row["format"], row["arm"]].append(row)
    return {"/".join(group): {"n": len(rows), "correct": sum(r["correct"] for r in rows),
        "edge_correct": sum(r.get("edges_correct", 0) for r in rows),
        "edge_total": sum(r.get("edges_total", 0) for r in rows)}
        for group, rows in groups.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("library", "gguf", "cuda", "cpu", "tokenizer", "weights", "routes", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    parser.add_argument("--dependency-cases", type=int, default=88)
    parser.add_argument("--route-pairs", type=int, default=24)
    args = parser.parse_args()
    torch.set_num_threads(4)
    adapter = RelationMemory(2304)
    adapter.load_state_dict(load_file(args.weights))
    adapter.eval()
    series = list(dependency_cases(args.dependency_cases)) + list(flight_cases(load_routes(args.routes), args.route_pairs))
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    assert max(len(tokenizer.encode(c.prompt, add_special_tokens=False).ids) for c in series) <= 512
    runtime = Native(args.library, args.gguf, args.cuda, args.cpu, 8192)
    try:
        score(runtime, tokenizer, adapter, series, args.output)
    finally:
        runtime.close()
    report = summarize(args.output)
    args.output.with_suffix(".summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
