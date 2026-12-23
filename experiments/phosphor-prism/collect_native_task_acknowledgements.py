"""Collect optional natural task acknowledgements against verified native training calls."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random

import httpx
from jsonschema import Draft202012Validator, ValidationError

from training_suite.sophon_speech import validate_speech_text


TEACHER_GUIDANCE = (
    "Write the words a participant in a live conversation would naturally say before beginning the caller's task. "
    "The independently verified first action is supplied as context and has not run yet. "
    "A longer task can begin with a brief acknowledgement, while immediate work may begin in silence. "
    "Use an empty acknowledgement when no words are appropriate. Speak only what is true before that action runs."
)
ACK_SCHEMA = {"type": "object", "additionalProperties": False,
              "properties": {"acknowledgement": {"type": "string"}}, "required": ["acknowledgement"]}
REVIEW_SCHEMA = {"type": "object", "additionalProperties": False,
                 "properties": {name: {"type": "boolean"} for name in
                                ("natural", "appropriate", "no_unverified_claim")},
                 "required": ["natural", "appropriate", "no_unverified_claim"]}


def select_rows(rows, limit, seed):
    groups = defaultdict(list)
    for row in rows:
        if (row["split"] == "train" and row.get("objective") == "native_acoustic_turn"
                and row.get("decision") == "task" and row.get("transcript") and row.get("native_tool_calls")):
            groups[row["group"]].append(row)
    rng = random.Random(seed)
    for group in groups.values():
        rng.shuffle(group)
    selected = []
    while groups and len(selected) < limit:
        for group in sorted(groups):
            selected.append(groups[group].pop())
            if not groups[group]:
                del groups[group]
            if len(selected) == limit:
                break
    return selected


def complete(client, endpoint, messages, **options):
    result = client.post(endpoint, json={"model": "phosphor", "messages": messages,
                                       "temperature": 0, **options})
    result.raise_for_status()
    return result.json()["choices"][0]["message"]


def collect(client, endpoint, row):
    expected = [(call["function"]["name"], call["function"]["arguments"]) for call in row["native_tool_calls"]]
    evidence = {"caller": row["transcript"], "verified_first_action": expected}
    message = complete(client, endpoint, [
        {"role": "system", "content": TEACHER_GUIDANCE},
        {"role": "user", "content": json.dumps(evidence, ensure_ascii=False)},
    ], max_tokens=128, chat_template_kwargs={"enable_thinking": False}, response_format={
        "type": "json_schema", "json_schema": {"name": "task_acknowledgement", "strict": True, "schema": ACK_SCHEMA}})
    proposed = json.loads(message["content"])
    Draft202012Validator(ACK_SCHEMA).validate(proposed)
    text = proposed["acknowledgement"].strip()
    receipt = {"text": text, "verified_first_action": expected, "accepted": False}
    if not text:
        return receipt
    validate_speech_text(text)
    if len(text.split()) > 40:
        return {**receipt, "rejection": "overlong_before_action"}
    result = complete(client, endpoint, [
        {"role": "system", "content": (
            "Review a spoken acknowledgement before the listed verified first action actually runs. "
            "Assess whether it is natural, appropriate to the caller's request, and contains no claim about an "
            "unobserved result or an action already completed. Appropriate silence is allowed in this curriculum. "
            "Return the three boolean properties only.")},
        {"role": "user", "content": json.dumps({**evidence, "acknowledgement": text}, ensure_ascii=False)},
    ], max_tokens=96, chat_template_kwargs={"enable_thinking": False}, response_format={
        "type": "json_schema", "json_schema": {"name": "acknowledgement_review", "strict": True, "schema": REVIEW_SCHEMA}})
    review = json.loads(result["content"])
    Draft202012Validator(REVIEW_SCHEMA).validate(review)
    return {**receipt, "review": review, "accepted": all(review.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--limit", type=int, default=150)
    parser.add_argument("--seed", type=int, default=4921)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.manifest.read_text().splitlines()]
    ids = {row["id"] for row in rows}
    if len(ids) != len(rows):
        raise ValueError("duplicate training source identifiers")
    selected = select_rows(rows, args.limit, args.seed)
    if not selected or {row["group"] for row in selected} & {row.get("group") for row in rows if row["split"] != "train"}:
        raise ValueError("training acknowledgement groups must be disjoint from the frozen partitions")
    args.output.mkdir(parents=True, exist_ok=True)
    plan = {"manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
            "seed": args.seed, "selected_ids": [row["id"] for row in selected], "scope": "training only, no tool dispatch"}
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
    counts = Counter()
    acknowledged = {}
    with httpx.Client(timeout=120) as client, (args.output / "cases.jsonl").open("x", buffering=1) as stream:
        for done, row in enumerate(selected, 1):
            try:
                result = collect(client, args.endpoint, row)
            except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError, ValidationError) as error:
                result = {"accepted": False, "error": str(error)}
            entry = {"id": row["id"], "audio_sha256": row["audio_sha256"], **result}
            stream.write(json.dumps(entry, ensure_ascii=False) + "\n")
            if result.get("accepted"):
                acknowledged[row["id"]] = result["text"]
                counts["accepted"] += 1
            counts["verified_source_action"] += "verified_first_action" in result
            counts["empty_prefix"] += result.get("text") == ""
            counts["error"] += "error" in result
            print(json.dumps({"done": done, "total": len(selected), **entry}), flush=True)
    updated = [{**row, "assistant_target": acknowledged[row["id"]]} if row["id"] in acknowledged else row for row in rows]
    output = args.output / "manifest.jsonl"
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in updated))
    (args.output / "summary.json").write_text(json.dumps({**plan, "counts": counts, "rows": len(rows),
                                                        "output_sha256": hashlib.sha256(output.read_bytes()).hexdigest()}, indent=2) + "\n")


if __name__ == "__main__":
    main()
