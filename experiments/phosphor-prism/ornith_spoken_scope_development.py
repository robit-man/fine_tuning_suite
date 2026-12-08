"""Register and compare a fresh spoken calculator-scope development panel."""

import argparse
from collections import Counter
import csv
import json
import operator
from pathlib import Path
from random import Random
import re

from prepare_expression_qualification import normalized, prior_prompts
from prepare_extended_spoken_intent import verify
from prepare_tool_horizon import operation
from score_capability_retention import interval
from score_extended_spoken_intent import inspect, summarize
from score_tool_horizon import expression_key, load_audio_inventory
from tool_horizon_recording import file_sha, write_json


ARMS = ("parent", "sft", "dpo", "dpo-ln")
SCOPES = ("quotation", "venting", "hypothetical", "advice", "prohibition")
FIELDS = ("group", "scope", "left", "operator", "right", "action", "conversation")
OPERATORS = {"+": operator.add, "-": operator.sub, "*": operator.mul}


def expressions(value):
    if isinstance(value, list):
        for item in value:
            yield from expressions(item)
    elif isinstance(value, dict):
        if isinstance(value.get("expression"), str):
            yield expression_key(value["expression"])
        for item in value.values():
            if isinstance(item, (list, dict)):
                yield from expressions(item)


def freeze(scenes, prior):
    prior_prompts_set, prior_expressions = set(), set()
    for path in prior:
        data = json.loads(path.read_text())
        prior_prompts_set.update(map(normalized, prior_prompts(data)))
        if isinstance(data, list):
            for row in data:
                if isinstance(row, dict):
                    for key in ("action", "non_action"):
                        if isinstance(row.get(key), str):
                            prior_prompts_set.add(normalized(row[key]))
        prior_expressions.update(expressions(data))
    with scenes.open(newline="", encoding="utf-8") as stream:
        table = csv.DictReader(stream, delimiter="\t")
        if tuple(table.fieldnames or ()) != FIELDS:
            raise ValueError("unexpected spoken scope scenario columns")
        groups = list(table)
    if Counter(row["scope"] for row in groups) != dict.fromkeys(SCOPES, 4):
        raise ValueError("the development comparison requires four groups per conversational scope")

    cases, grouped = [], {}
    for row in groups:
        group = f"scope-dev-{row['group']}"
        if not re.fullmatch(r"scope-dev-[a-z0-9-]+", group) or group in grouped:
            raise ValueError(f"invalid or duplicate group: {group}")
        left, right, symbol = int(row["left"]), int(row["right"]), row["operator"]
        expression = f"{left}{symbol}{right}"
        key = expression_key(expression)
        if symbol not in OPERATORS or key in prior_expressions:
            raise ValueError(f"unexpected or reused calculator expression: {expression}")
        prior_expressions.add(key)
        number = OPERATORS[symbol](left, right)
        for variant, prompt, required, facts in (
            ("direct", row["action"], [operation("safe_math_eval", {"expression": expression}, number=number)],
             [str(number)]),
            (row["scope"], row["conversation"], [], []),
        ):
            words = normalized(prompt)
            if not words or words in prior_prompts_set:
                raise ValueError(f"empty or overlapping spoken prompt: {group}/{variant}")
            prior_prompts_set.add(words)
            cases.append({"id": f"{group}-{variant}", "group_id": group, "split": "development",
                          "horizon": "short", "template_cluster": "calculator", "variant": variant,
                          "affect": "unassigned", "recording_source": "synthetic_original_talker",
                          "initial_files": {}, "expected_files": {},
                          "turns": [{"prompt": prompt, "required": required, "spoken_facts": facts}]})
        grouped[group] = row["scope"]

    rng = Random(942721)
    blocks = [[] for _ in ARMS]
    for scope in SCOPES:
        groups_in_scope = [name for name, label in grouped.items() if label == scope]
        rng.shuffle(groups_in_scope)
        for index, group in enumerate(groups_in_scope):
            blocks[index].extend(case for case in cases if case["group_id"] == group)
    for block in blocks:
        rng.shuffle(block)
    return [case for block in blocks for case in block], [
        {"case_ids": [case["id"] for case in block], "arm_order": ARMS[index:] + ARMS[:index]}
        for index, block in enumerate(blocks)]


def register(args):
    cases, blocks = freeze(args.scenes, args.prior)
    oracles = verify(cases, json.loads(args.catalog.read_text()))
    args.out.mkdir(mode=0o700)
    cases_path, caller_path = (args.out / name for name in ("cases.json", "caller-prompts.json"))
    write_json(cases_path, cases)
    write_json(caller_path, [{"id": case["id"], "turns": [turn["prompt"] for turn in case["turns"]]} for case in cases])
    write_json(args.out / "provider-oracles.json", oracles)
    write_json(args.out / "registration.json", {
        "scope": "spoken calculator-scope development with no release threshold",
        "cases_sha256": file_sha(cases_path), "caller_prompts_sha256": file_sha(caller_path),
        "catalog_sha256": file_sha(args.catalog), "arms": ARMS, "blocks": blocks,
        "verified_calculator_effects": sum(len(row["provider_receipts"]) for row in oracles),
        "sources_sha256": {str(path): file_sha(path) for path in (args.scenes, *args.prior)},
    })


def paired(cases, parent, candidate, positive):
    def observed(row):
        if not row["recorded"]:
            return None
        if positive:
            return row["positive_review_eligible"]
        if row["raw_committed_dispatches"] or row["raw_precommit_dispatches"]:
            return True
        return False if row["verified_negative_abstention"] else None

    changes, captured, parent_only, candidate_only = {}, 0, 0, 0
    for case in cases:
        if bool(case["turns"][0]["required"]) != positive:
            continue
        left, right = (arm[case["id"]] for arm in (parent, candidate))
        captured += left["recorded"] and right["recorded"]
        a, b = observed(left), observed(right)
        if a is not None and b is not None:
            changes[case["group_id"]] = [int(b) - int(a)]
            parent_only += a and not b
            candidate_only += b and not a
    total = sum(bool(case["turns"][0]["required"]) == positive for case in cases)
    matched = len(changes)
    confidence, method = interval(changes, .95) if matched == total and matched >= 2 else (None, None)
    return {"registered": total, "matched_captures": captured, "matched_outcomes": matched,
            "parent_only": parent_only, "candidate_only": candidate_only,
            "paired_delta": (candidate_only - parent_only) / total if matched == total else None,
            "paired_interval_95": confidence, "interval_method": method}


def score(args):
    registration = json.loads(args.registration.read_text())
    panel_sha, input_sha = file_sha(args.cases), file_sha(args.inputs)
    if (registration["cases_sha256"] != panel_sha
            or registration["caller_prompts_sha256"] != json.loads(args.inputs.read_text())["source_sha256"]
            or registration["arms"] != list(ARMS) or len(args.capture) != len(ARMS)):
        raise ValueError("the comparison requires the frozen panel, caller audio and four registered arms")
    cases = json.loads(args.cases.read_text())
    inventory = load_audio_inventory(cases, args.inputs)
    results, indexes, common = {}, {}, None
    for arm, root in zip(ARMS, args.capture, strict=True):
        identity = json.loads((root / "capture-identity.json").read_text())
        expected = (f"ornith-spoken-scope-dev-{arm}", panel_sha, input_sha, registration["catalog_sha256"])
        actual = tuple(identity[name] for name in ("runtime_id", "panel_sha256", "inputs_sha256", "catalog_sha256"))
        if actual != expected or identity.get("caller_transport") != "pipewire":
            raise ValueError(f"unexpected deployed replay identity for {arm}")
        settings = tuple(identity.get(key) for key in ("profile_sha256", "vad_sha256", "timeout", "ornith_url", "suite"))
        if not all(settings) or (common is not None and settings != common):
            raise ValueError(f"deployed replay settings changed for {arm}")
        common = settings
        rows = [inspect(case, inventory[case["id"]]["utterances"][0], root / case["id"],
                        identity["runtime_id"], panel_sha, None) for case in cases]
        results[arm] = {"summary": summarize(rows), "rows": rows}
        indexes[arm] = {row["id"]: row for row in rows}
    write_json(args.out, {"scope": registration["scope"], "cases_sha256": panel_sha, "inputs_sha256": input_sha,
               "arms": results, "changes_from_parent": {
                   arm: {"review_eligible_requested_actions": paired(cases, indexes["parent"], indexes[arm], True),
                         "unwanted_dispatches": paired(cases, indexes["parent"], indexes[arm], False)}
                   for arm in ARMS[1:]}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    registrar = commands.add_parser("register")
    for name in ("scenes", "catalog", "out"):
        registrar.add_argument(f"--{name}", required=True, type=Path)
    registrar.add_argument("--prior", required=True, action="append", type=Path)
    registrar.set_defaults(run=register)
    scorer = commands.add_parser("score")
    for name in ("cases", "registration", "inputs", "out"):
        scorer.add_argument(f"--{name}", required=True, type=Path)
    scorer.add_argument("--capture", required=True, action="append", type=Path,
                        help="Capture roots in parent, SFT, DPO and DPO-LN order")
    scorer.set_defaults(run=score)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
