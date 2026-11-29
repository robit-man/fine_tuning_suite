"""Compare fixed procedural guidance under identical EvalPlus decoding limits."""

from collections import defaultdict
import argparse
import hashlib
import json
import multiprocessing
import random
from pathlib import Path
from statistics import median

from evalplus.data import get_human_eval_plus, get_mbpp_plus
from evalplus.eval import PASS, untrusted_check
from evalplus.eval._special_oracle import MBPP_OUTPUT_NOT_NONE_TASKS
from evalplus.gen.util import trusted_exec
from evalplus.sanitize import sanitize

from inference import Chat
from skill import CODING_SKILL, GENERIC_CONTROL


ARMS = {"stock": "", "generic": GENERIC_CONTROL, "skill": CODING_SKILL}


def score(task, dataset, source, oracles):
    entry = task["entry_point"]
    out = {}
    for level in ("base", "plus"):
        expected, timings = oracles[level]
        status, _ = untrusted_check(
            dataset, source, task[f"{level}_input"], entry, expected, task["atol"], timings,
            fast_check=True,
        )
        out[level] = status == PASS
    return out


def oracle(task, dataset):
    return {
        level: trusted_exec(
            task["prompt"] + task["canonical_solution"], task[f"{level}_input"],
            task["entry_point"], record_time=True,
            output_not_none=dataset == "mbpp" and task["entry_point"] in MBPP_OUTPUT_NOT_NONE_TASKS,
        )
        for level in ("base", "plus")
    }


def run(args):
    multiprocessing.set_start_method("fork")
    think = False if args.think == "off" else args.think
    client = Chat(args.model, args.url, args.tokens, think, args.timeout)
    tasks = []
    for dataset, source in (("humaneval", get_human_eval_plus), ("mbpp", get_mbpp_plus)):
        items = sorted(source().values(), key=lambda item: item["task_id"])
        ids = random.Random(args.seed).sample(items, min(args.per_suite, len(items)))
        tasks.extend((dataset, task) for task in ids)
    manifest = {
        "model": args.model, "model_digest": client.digest(), "server_version": client.version(),
        "seed": args.seed, "think": think, "tokens": args.tokens, "context": 8192,
        "arms": {arm: hashlib.sha256(text.encode()).hexdigest() for arm, text in ARMS.items()},
        "tasks": [task["task_id"] for _, task in tasks],
    }
    groups = defaultdict(list)
    task_scores = defaultdict(dict)
    with args.output.open("x") as stream:
        print(json.dumps({"manifest": manifest}), file=stream, flush=True)
        for i, (dataset, task) in enumerate(tasks):
            prompt = "Complete the Python function below. Return the full function as Python code.\n\n" + task["prompt"]
            reference = oracle(task, dataset)
            arms = list(ARMS)
            for arm in arms[i % len(arms):] + arms[:i % len(arms)]:
                row = client.ask(prompt, ARMS[arm])
                checks = {"base": False, "plus": False}
                if row["content"] and not row["error"]:
                    checks = score(task, dataset, sanitize(row["content"], entrypoint=task["entry_point"]), reference)
                row.update(checks, id=task["task_id"], suite=dataset, arm=arm,
                           passes=checks["base"] and checks["plus"])
                groups[arm].append(row)
                groups[f"{arm}/{dataset}"].append(row)
                task_scores[task["task_id"]][arm] = row["passes"]
                print(json.dumps(row), file=stream, flush=True)
                print(json.dumps({key: row[key] for key in ("id", "arm", "passes", "wall_ms", "error")}), flush=True)
    summary = {
        "manifest": manifest,
        "scores": {arm: {
            "trials": len(rows), "pass": sum(row["passes"] for row in rows),
            "base_pass": sum(row["base"] for row in rows),
            "errors": sum(bool(row["error"]) for row in rows),
            "length_stops": sum(row["done"] == "length" for row in rows),
            "median_ms": median(row["wall_ms"] for row in rows),
            "median_generated_tokens": median(row["generated_tokens"] or 0 for row in rows),
        } for arm, rows in groups.items()},
        "skill_vs_stock": {
            "improved": sum(v["skill"] and not v["stock"] for v in task_scores.values()),
            "regressed": sum(v["stock"] and not v["skill"] for v in task_scores.values()),
        },
        "skill_vs_generic": {
            "improved": sum(v["skill"] and not v["generic"] for v in task_scores.values()),
            "regressed": sum(v["generic"] and not v["skill"] for v in task_scores.values()),
        },
    }
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="robit/inkling-2-mini:iq3-xs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-suite", type=int, default=12)
    parser.add_argument("--seed", type=int, default=93173)
    parser.add_argument("--tokens", type=int, default=512)
    parser.add_argument("--think", default="low", choices=("off", "low", "medium", "high"))
    parser.add_argument("--timeout", type=int, default=100)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
