"""Deterministic, disjoint prompt splits and input-only token span alignment."""
from __future__ import annotations

from dataclasses import dataclass
import random
import re
import string
from collections import Counter

import torch

from answer_only import PREFIX, SUFFIX, cases

LABELS = string.ascii_uppercase
MAX_HOPS = 12
ROW_COUNT = len(LABELS)
HEADER = "\n\nLookup table\n"
INSTRUCTION = re.compile(r"Start at (?P<start>[A-Z]).*?Follow exactly (?P<hops>\d+) mappings")
ROW = re.compile(r"^([A-Z])(?: -> | maps to | points to )([A-Z])\.?$", re.MULTILINE)


@dataclass(frozen=True)
class Example:
    ident: str
    prompt: str
    steps: tuple[int, ...]
    edges: tuple[tuple[int, int], ...]
    hops: int
    pair_group: str = ""

    @property
    def answer(self) -> int:
        return self.steps[-1]


def example(ident: str, prompt: str, pair_group: str = "") -> Example:
    instruction = INSTRUCTION.search(prompt)
    header = prompt.index(HEADER)
    stop = prompt.index("<|end_message|>", header)
    rows = tuple((LABELS.index(x), LABELS.index(y)) for x, y in ROW.findall(prompt[header + len(HEADER):stop]))
    if instruction is None or len(rows) != ROW_COUNT or len(dict(rows)) != ROW_COUNT:
        raise ValueError(f"invalid lookup graph in {ident}")
    current = LABELS.index(instruction["start"])
    hops = int(instruction["hops"])
    if not 1 <= hops <= MAX_HOPS:
        raise ValueError(f"invalid hop count in {ident}")
    steps = [current]
    mapping = dict(rows)
    for _ in range(hops):
        current = mapping[current]
        steps.append(current)
    return Example(ident, prompt, tuple(steps), rows, hops, pair_group)


def original(seed: int = 42, items_per_hop: int = 8) -> list[Example]:
    items = []
    for row in cases(seed, items_per_hop):
        item = example(row["id"], row["prompt"])
        assert LABELS[item.answer] == row["expected"]
        items.append(item)
    return items


def generated(seed: int, count: int, *, ood: bool = False, training_format: str = "mixed") -> list[Example]:
    rng = random.Random(seed)
    items = []
    hop_counts = list(range(1, MAX_HOPS + 1))
    for index in range(count):
        if index % len(hop_counts) == 0:
            rng.shuffle(hop_counts)
        hops = hop_counts[index % len(hop_counts)]
        nodes = list(LABELS)
        rng.shuffle(nodes)
        if ood:
            # A simple path ending in a self-loop, with shared destinations elsewhere.
            reachable = nodes[: rng.randint(hops + 1, ROW_COUNT - 2)]
            relation = dict(zip(reachable, reachable[1:] + reachable[-1:]))
            relation.update({node: rng.choice(nodes) for node in nodes[len(reachable):]})
            form = " points to "
            start = reachable[0]
        else:
            cuts = rng.choice((16, 17, 20, 22))
            relation = {x: y for cycle in (nodes[:cuts], nodes[cuts:])
                        for x, y in zip(cycle, cycle[1:] + cycle[:1])}
            form = rng.choice((" -> ", " maps to "))
            start = rng.choice(nodes[:cuts])
        rng.shuffle(nodes)
        if training_format == "mixed" and not ood:
            preamble = rng.choice((
                "Each line of the lookup table maps its left letter to its right letter. ",
                "Each line of the lookup table maps its left letter to its right letter. ",
                "Use the ordered pairs in the table below. ",
                "",
            ))
        else:
            preamble = ""
        query = (f"Start at {start}. Follow exactly {hops} mappings, taking the right letter at each step. "
                 "Return the final letter only.")
        rows = "\n".join(source + form + relation[source] for source in nodes)
        prompt = PREFIX + "<|message_user|><|content_text|>" + preamble + query + HEADER + rows + SUFFIX + " "
        items.append(example(f"generated-{seed}-{index:06}", prompt))
    return items


def counterfactual(seed: int, count: int) -> list[Example]:
    result = []
    for item in original(seed, (count + 10) // 11)[:count]:
        header = item.prompt.index(HEADER)
        start = LABELS[item.steps[0]]
        row_pattern = re.compile(rf"(?m)^({start} -> )([A-Z])$")
        for target in LABELS:
            altered, changed = row_pattern.subn(rf"\g<1>{target}", item.prompt[header:])
            if changed != 1:
                raise ValueError(f"invalid counterfactual for {item.ident}")
            alternate = example(item.ident + "-edit", item.prompt[:header] + altered, item.ident)
            if alternate.answer != item.answer:
                result.extend((example(item.ident + "-base", item.prompt, item.ident), alternate))
                break
        else:
            raise ValueError(f"could not change the answer for {item.ident}")
    return result


def token_positions(prompt: str, offsets: list[tuple[int, int]]) -> tuple[int, int, list[int], list[int]]:
    """Select token positions, without supplying entity identities or numbers."""
    instruction = INSTRUCTION.search(prompt)
    beginning = prompt.index(HEADER) + len(HEADER)
    end = prompt.index("<|end_message|>", beginning)
    rows = list(ROW.finditer(prompt, beginning, end))
    if instruction is None or len(rows) != ROW_COUNT:
        raise ValueError("expected a lookup question and all relation rows")

    def token_at(char_end: int) -> int:
        return next(token for token, (left, right) in enumerate(offsets) if left < char_end <= right)

    return (token_at(instruction.end("start")), token_at(instruction.end("hops")),
            [token_at(row.end(1)) for row in rows], [token_at(row.end(2)) for row in rows])


def collate(items: list[Example], tokenizer, device: str) -> dict:
    prompts = [item.prompt for item in items]
    encoding = tokenizer(prompts, add_special_tokens=False, padding=True, return_offsets_mapping=True)
    start, hops, source, dest = zip(*(token_positions(p, offsets) for p, offsets in zip(prompts, encoding["offset_mapping"])))
    return {
        "items": items,
        "ids": torch.tensor(encoding["input_ids"], device=device),
        "mask": torch.tensor(encoding["attention_mask"], device=device),
        "start": torch.tensor(start, device=device),
        "hop_positions": torch.tensor(hops, device=device),
        "sources": torch.tensor(source, device=device),
        "destinations": torch.tensor(dest, device=device),
        "counts": torch.tensor([item.hops for item in items], device=device),
        "targets": torch.tensor([item.answer for item in items], device=device),
        "steps": torch.tensor([(item.steps + (-100,) * (MAX_HOPS + 1 - len(item.steps))) for item in items], device=device),
        "edges": torch.tensor([item.edges for item in items], device=device),
    }


def labels_from_tokenizer(tokenizer) -> list[int]:
    ids = [tokenizer(x, add_special_tokens=False)["input_ids"] for x in LABELS]
    if any(len(x) != 1 for x in ids) or len(set(x[0] for x in ids)) != ROW_COUNT:
        raise ValueError("all 26 answer labels must be distinct single tokens")
    return [x[0] for x in ids]


def splits(count: int, holdout_seeds: list[int], test_only: bool = False, *,
           training_format: str = "mixed") -> dict[str, list[Example]]:
    result = {"original42": original(), **{f"fresh{seed}": original(seed) for seed in holdout_seeds},
              "unseen-format": generated(73121, 88, ood=True), "counterfactual": counterfactual(73122, 44)}
    if not test_only:
        result.update(train=generated(72301, count, training_format=training_format),
                      development=generated(72302, 96, training_format=training_format))
    prompts = Counter(x.prompt for label, items in result.items() if label != "counterfactual" for x in items)
    if max(prompts.values()) != 1:
        raise ValueError("duplicate prompts across disjoint splits")
    signatures = Counter((tuple(sorted(x.edges)), x.steps[0], x.hops)
                         for items in result.values() for x in items)
    if max(signatures.values()) != 1:
        raise ValueError("duplicate graph-query pairs across disjoint splits")
    return result
