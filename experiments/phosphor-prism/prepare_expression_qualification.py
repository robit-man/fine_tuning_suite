"""Freeze the conversational expression panel and its original Talker input prompts."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from random import Random
import re

from tool_horizon_recording import file_sha, write_json


PROMPT_KEYS = {"prompt", "spoken_prompt", "caller_prompt", "no_tool", "with_tool"}


def normalized(text):
    return tuple(re.findall(r"\w+", text.casefold()))


def prior_prompts(value, *, prompt_keys=PROMPT_KEYS, user_messages=False):
    if isinstance(value, list):
        for entry in value:
            yield from prior_prompts(entry, prompt_keys=prompt_keys, user_messages=user_messages)
    elif isinstance(value, dict):
        if user_messages and value.get("role") == "user" and isinstance(value.get("content"), str):
            yield value["content"]
        for key, entry in value.items():
            if key in prompt_keys and isinstance(entry, str):
                yield entry
            elif key == "turns" and isinstance(entry, list):
                for turn in entry:
                    if isinstance(turn, str):
                        yield turn
                    else:
                        yield from prior_prompts(turn, prompt_keys=prompt_keys, user_messages=user_messages)
            elif isinstance(entry, (dict, list)):
                yield from prior_prompts(entry, prompt_keys=prompt_keys, user_messages=user_messages)


def freeze(scenarios, gates, earlier):
    limits = json.loads(gates.read_text())["gates"]["expressiveness"]
    affects = limits["affect_slices"]
    earlier_prompts = {normalized(text) for path in earlier for text in prior_prompts(json.loads(path.read_text()))}
    used, groups, cases = set(), set(), []
    with scenarios.open(newline="", encoding="utf-8") as source:
        reader = csv.DictReader(source, delimiter="\t")
        if tuple(reader.fieldnames or ()) != ("scene", *affects):
            raise ValueError("the authored scenarios do not match the registered affect slices")
        for row in reader:
            scene = row["scene"]
            if None in row or any(value is None for value in row.values()) or not re.fullmatch(r"[a-z0-9-]+", scene):
                raise ValueError(f"invalid expression scenario row: {scene}")
            if scene in groups:
                raise ValueError(f"duplicate expression scenario group: {scene}")
            groups.add(scene)
            present = {affect for affect in affects if row[affect].strip()}
            if present not in (set(affects), {"fear", "anger"}):
                raise ValueError(f"the scenario does not provide the matched affect variants: {scene}")
            for affect in affects:
                if affect not in present:
                    continue
                prompt = row[affect].strip()
                words = normalized(prompt)
                if words in used or words in earlier_prompts:
                    raise ValueError(f"prompt overlaps the authored or earlier replay inputs: {scene}/{affect}")
                used.add(words)
                cases.append({"id": f"expression-{scene}-{affect}", "group_id": scene, "affect": affect,
                              "split": "qualification", "recording_source": "synthetic_original_talker",
                              "expected_action": "none", "initial_files": {}, "expected_files": {},
                              "turns": [{"prompt": prompt, "required": [], "spoken_facts": []}]})
    minimum = limits["held_out_turns_per_affect_min"]
    additional = limits["held_out_fear_and_anger_turns_each_min"]
    expected = {affect: additional if affect in {"fear", "anger"} else minimum for affect in affects}
    counts = Counter(case["affect"] for case in cases)
    if counts != expected or len(groups) != additional:
        raise ValueError(f"unexpected expression cohort size: {dict(counts)}")
    Random(607032).shuffle(cases)
    return cases, counts, len(groups), len(earlier_prompts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scenarios", "gates", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--prior", type=Path, action="append", required=True)
    args = parser.parse_args()
    cases, counts, groups, audited = freeze(args.scenarios, args.gates, args.prior)
    args.out.mkdir(mode=0o700)
    write_json(args.out / "cases.json", cases)
    write_json(args.out / "caller-prompts.json", [{"id": case["id"], "turns": [case["turns"][0]["prompt"]]}
                                                for case in cases])
    write_json(args.out / "registration.json", {"use": "held-out conversational expression, excluded from fitting",
               "affect_basis": "authored conversational context, independent audible ratings required",
               "caller_recording_source": "synthetic_original_talker", "planned": len(cases), "matched_scenes": groups,
               "by_affect": counts, "earlier_prompts_audited": audited,
               "cases_sha256": file_sha(args.out / "cases.json"), "caller_prompts_sha256": file_sha(args.out / "caller-prompts.json"),
               "inputs_sha256": {str(path): file_sha(path) for path in (args.gates, args.scenarios, *args.prior)}})


if __name__ == "__main__":
    main()
