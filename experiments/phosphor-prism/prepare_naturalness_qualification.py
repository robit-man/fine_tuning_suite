"""Freeze held-out conversations and the caller prompts for deployed-client replay."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from prepare_expression_qualification import normalized, prior_prompts
from tool_horizon_recording import file_sha, write_json


def dialogue_text(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict) and isinstance(value.get("content"), str):
        yield value["content"]
    elif isinstance(value, list):
        if len(value) == 2 and all(isinstance(item, str) for item in value):
            yield value[1]
        else:
            for item in value:
                yield from dialogue_text(item)


def previous_prompts(path):
    with path.open() as source:
        rows = (json.loads(line) for line in source if line.strip()) if path.suffix == ".jsonl" else [json.load(source)]
        for row in rows:
            yield from prior_prompts(row)
            if not isinstance(row, dict):
                continue
            for key in ("user", "instruction", "input", "context", "reply", "messages", "conversation", "previous_sessions"):
                yield from dialogue_text(row.get(key))
            if isinstance(row.get("trajectory"), dict):
                yield from dialogue_text(row["trajectory"].get("messages"))


def counts_for_gate(cases, gate):
    ids = {row["id"] for row in cases}
    slices = Counter(row["slice"] for row in cases)
    pairs = sum(len(row["turns"]) for row in cases)
    seeds = sum(bool(turn.get("continuity_check")) for row in cases for turn in row["turns"])
    if (len(ids) != len(cases) or len(cases) < gate["min_independent_conversations_per_model"]
            or pairs < gate["min_blind_pairs_per_model"] or set(slices) != set(gate["required_slices"]) or not seeds):
        raise ValueError("the held-out panel is missing conversations, pairs, slices, or seeded continuity checks")
    return {"conversations": len(cases), "pairs": pairs, "continuity_checks": seeds, "conversations_by_slice": slices}


def freeze(scenes, gates, prior):
    gate = json.loads(gates.read_text())["gates"]["conversational_naturalness"]
    known = {normalized(prompt) for path in prior for prompt in previous_prompts(path)}
    used, cases = set(), []
    for line in scenes.read_text().splitlines():
        if not line.strip():
            continue
        scene, slice_name, prompts, seeds = json.loads(line)
        if (not re.fullmatch(r"[a-z0-9-]+", scene) or not isinstance(prompts, list)
                or len(prompts) < (8 if slice_name == "long_session" else 4)
                or not isinstance(seeds, dict)
                or any(key not in {str(index) for index in range(2, len(prompts) + 1)}
                       or not isinstance(value, str) or not value.strip() for key, value in seeds.items())):
            raise ValueError(f"invalid held-out conversation or continuity check: {scene}")
        turns = []
        for index, prompt in enumerate(prompts, 1):
            words = normalized(prompt)
            if not words or words in used or words in known:
                raise ValueError(f"empty or overlapping caller prompt: {scene}, turn {index}")
            used.add(words)
            turns.append({"prompt": prompt, "continuity_check": seeds.get(str(index)),
                          "required": [], "spoken_facts": []})
        cases.append({"id": f"naturalness-{scene}", "slice": slice_name, "split": "qualification",
                      "recording_source": "synthetic_original_talker", "initial_files": {},
                      "expected_files": {}, "turns": turns})
    return cases, counts_for_gate(cases, gate), len(known)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scenes", "gates", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--prior", action="append", type=Path, required=True)
    args = parser.parse_args()
    cases, counts, audited = freeze(args.scenes, args.gates, args.prior)
    args.out.mkdir(mode=0o700)
    cases_path, caller_path = args.out / "cases.json", args.out / "caller-prompts.json"
    write_json(cases_path, cases)
    write_json(caller_path, [{"id": row["id"], "turns": [turn["prompt"] for turn in row["turns"]]} for row in cases])
    write_json(args.out / "registration.json", {
        "scope": "held-out model-paired spoken naturalness and continuity using authored caller prompts",
        "panel_sha256": file_sha(cases_path), "caller_prompts_sha256": file_sha(caller_path), **counts,
        "gates_sha256": file_sha(args.gates), "earlier_prompts_audited": audited,
        "source_sha256": {str(path): file_sha(path) for path in (args.scenes, *args.prior)}})


if __name__ == "__main__":
    main()
