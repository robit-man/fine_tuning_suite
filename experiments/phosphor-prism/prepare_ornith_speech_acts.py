"""Compile paired speech-act examples and typed rehearsal using Ornith's native tokenizer."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

from jsonschema import Draft202012Validator
from transformers import AutoTokenizer

from training_suite.datasets.ornith_native_targets import tokenize_assistant_target
from training_suite.sophon_speech import validate_speech_text

SYSTEM = "Speak naturally and briefly. Use tools for the actions the caller asks you to perform."


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def contrast_rows(groups, catalog):
    tools = [
        {"type": item["type"], "function": item["function"]}
        for item in catalog
        if item["shown_initially"]
    ]
    validators = {item["function"]["name"]: Draft202012Validator(item["function"]["parameters"]) for item in tools}
    assigned = set()
    for group in groups:
        name, split = group["group"], group["split"]
        if name in assigned or split not in {"train", "validation"}:
            raise ValueError(f"invalid contrast partition for {name}")
        assigned.add(name)
        if group["non_action"] == group["action"]:
            raise ValueError(f"contrast requests must differ for {name}")
        validate_speech_text(group["spoken_reply"])
        validators[group["tool"]].validate(group["arguments"])
        for intent in ("non_action", "action"):
            target = {"role": "assistant", "content": ""}
            if intent == "non_action":
                target["content"] = group["spoken_reply"]
            else:
                target["tool_calls"] = [{
                    "id": f"{name}-call", "type": "function",
                    "function": {"name": group["tool"], "arguments": group["arguments"]},
                }]
            yield {
                "id": f"{name}-{intent}", "group": name, "split": split, "kind": intent,
                "messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": group[intent]}, target],
                "tools": tools, "has_execution_receipt": False,
            }


def rehearsal_rows(path):
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("has_execution_receipt") is False and row.get("messages"):
                yield {**row, "kind": "typed_tool_rehearsal"}


def compile_rows(tokenizer, rows, path):
    counts = Counter()
    maxima = {}
    with path.open("x") as stream:
        for row in rows:
            messages = row["messages"]
            ids, start = tokenize_assistant_target(tokenizer, messages[:-1], messages[-1], tools=row["tools"])
            if tokenizer.eos_token_id not in ids[start:]:
                raise ValueError(f"target has no native turn terminator: {row['id']}")
            kind = row["kind"]
            counts[row["split"]] += 1
            maxima[kind] = max(maxima.get(kind, 0), len(ids))
            stream.write(json.dumps({
                "id": row["id"], "group": row["group"], "split": row["split"], "kind": kind,
                "input_ids": ids, "assistant_target_start": start, "has_execution_receipt": False,
            }, separators=(",", ":")) + "\n")
    return {"counts_by_source_split": dict(counts), "maximum_sequence_tokens_by_kind": maxima,
            "sha256": hash_file(path)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "contrasts", "catalog", "rehearsal", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    args.out.mkdir(mode=0o700)
    catalog = json.loads(args.catalog.read_text())
    groups = json.loads(args.contrasts.read_text())
    report = {
        "tokenizer_snapshot": str(args.snapshot),
        "template_sha256": hash_file(args.snapshot / "chat_template.jinja"),
        "sources": {name: hash_file(getattr(args, name)) for name in ("contrasts", "catalog", "rehearsal")},
        "contrasts": compile_rows(tokenizer, contrast_rows(groups, catalog), args.out / "contrast-targets.jsonl"),
        "rehearsal": compile_rows(tokenizer, rehearsal_rows(args.rehearsal), args.out / "rehearsal-targets.jsonl"),
    }
    (args.out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
