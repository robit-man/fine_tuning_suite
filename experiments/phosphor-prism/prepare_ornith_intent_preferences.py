"""Pack matched public replies and native actions as development preference pairs."""

import argparse
from collections import Counter
import json
from pathlib import Path

from transformers import AutoTokenizer

from prepare_expression_qualification import normalized, prior_prompts
from prepare_ornith_speech_acts import SYSTEM, contrast_rows
from tool_horizon_recording import file_sha, write_json
from training_suite.datasets.ornith_native_targets import tokenize_assistant_target


def pack_pairs(tokenizer, rows, held_out):
    groups = {}
    for row in rows:
        groups.setdefault(row["group"], {})[row["kind"]] = row

    used = set()
    for group, alternatives in groups.items():
        if set(alternatives) != {"action", "non_action"}:
            raise ValueError(f"expected a complete action and no-action pair: {group}")
        action, no_action = alternatives["action"], alternatives["non_action"]
        if (action["messages"][:-2], action["tools"], action["split"]) != (
                no_action["messages"][:-2], no_action["tools"], no_action["split"]):
            raise ValueError(f"the matched options must share the same context and schemas: {group}")
        for accepted, rejected in ((action, no_action), (no_action, action)):
            context = accepted["messages"][:-1]
            prompt = normalized(context[-1]["content"])
            if not prompt or prompt in used or prompt in held_out:
                raise ValueError(f"caller prompt is empty, duplicated or held out: {accepted['id']}")
            used.add(prompt)
            tools = accepted["tools"]
            native_prefix = tokenizer.apply_chat_template(
                context, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=True)
            visible_prefix = tokenizer.apply_chat_template(
                context, tools=tools, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            if visible_prefix != native_prefix + "\n</think>\n\n":
                raise ValueError(f"the native thinking and public reply boundaries differ: {accepted['id']}")
            chosen_ids, chosen_start = tokenize_assistant_target(
                tokenizer, context, accepted["messages"][-1], tools=tools)
            rejected_ids, rejected_start = tokenize_assistant_target(
                tokenizer, context, rejected["messages"][-1], tools=tools)
            if (chosen_start != rejected_start or chosen_ids[:chosen_start] != rejected_ids[:rejected_start]
                    or chosen_ids == rejected_ids
                    or any(tokenizer.eos_token_id not in ids[chosen_start:] for ids in (chosen_ids, rejected_ids))):
                raise ValueError(f"public targets must differ after the shared native prefix: {accepted['id']}")
            yield {"id": accepted["id"], "group": group, "split": accepted["split"],
                   "expected_intent": accepted["kind"], "assistant_target_start": chosen_start,
                   "chosen_input_ids": chosen_ids, "rejected_input_ids": rejected_ids}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "catalog", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--contrasts", type=Path, action="append", required=True)
    parser.add_argument("--holdout", type=Path, action="append", required=True)
    parser.add_argument("--system-prompt", type=Path)
    args = parser.parse_args()
    groups = [group for path in args.contrasts for group in json.loads(path.read_text())]
    held_out = {normalized(text) for path in args.holdout for text in prior_prompts(json.loads(path.read_text()))}
    system = args.system_prompt.read_text().strip() if args.system_prompt else SYSTEM
    if not system or not held_out:
        parser.error("a nonempty serving instruction and held-out caller inventory are required")
    catalog = json.loads(args.catalog.read_text())
    tokenizer = AutoTokenizer.from_pretrained(args.snapshot, local_files_only=True)
    pairs = list(pack_pairs(tokenizer, contrast_rows(groups, catalog, system), held_out))
    args.out.mkdir(mode=0o700)
    packed = args.out / "preference-targets.jsonl"
    with packed.open("x") as stream:
        for pair in pairs:
            stream.write(json.dumps(pair, separators=(",", ":")) + "\n")
    sources = [args.catalog, *args.contrasts, *args.holdout]
    if args.system_prompt:
        sources.append(args.system_prompt)
    write_json(args.out / "manifest.json", {
        "scope": "authored development pairs for native tool scope, with no supervised reasoning tokens",
        "snapshot": str(args.snapshot),
        "template_sha256": file_sha(args.snapshot / "chat_template.jinja"),
        "sources_sha256": {str(path): file_sha(path) for path in sources},
        "held_out_prompts_checked": len(held_out),
        "pairs_by_split": dict(Counter(row["split"] for row in pairs)),
        "groups_by_split": {split: len({row["group"] for row in pairs if row["split"] == split})
                            for split in ("train", "validation")},
        "intent_counts": dict(Counter(row["expected_intent"] for row in pairs)),
        "packed_sha256": file_sha(packed),
    })


if __name__ == "__main__":
    main()
