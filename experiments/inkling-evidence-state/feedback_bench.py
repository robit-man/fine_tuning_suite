"""Test execution-guided repair using only examples visible in the original task."""

import argparse
import ast
from collections import defaultdict
import doctest
import json
import multiprocessing
from pathlib import Path
import random
import re

from evalplus.data import get_human_eval_plus, get_mbpp_plus
from evalplus.eval import PASS, untrusted_check
from evalplus.sanitize import sanitize

from coding_bench import oracle, score
from inference import Chat


def literal(node):
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError):
        raise ValueError("example is not a literal") from None


def target_call(node, entry):
    if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.func.id != entry:
        raise ValueError("example is not a call to the target function")
    for arg in node.args:
        literal(arg)
    for arg in node.keywords:
        if arg.arg is None:
            raise ValueError("example uses dynamic arguments")
        literal(arg.value)
    return node


def visible_examples(prompt, entry):
    """Extract only literal target calls and visible equality examples."""
    comparisons = []
    try:
        doctests = doctest.DocTestParser().get_examples(prompt)
    except ValueError:
        doctests = []
    for example in doctests:
        try:
            call = target_call(ast.parse(example.source.strip(), mode="eval").body, entry)
            expected = literal(ast.parse(example.want.strip(), mode="eval").body)
            comparisons.append(f"{ast.unparse(call)} == {expected!r}")
        except (SyntaxError, ValueError):
            continue
    for expression in re.findall(r"^\s*assert ([^\n]+)", prompt, re.MULTILINE):
        try:
            test = ast.parse(expression, mode="eval").body
            if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)):
                continue
            ac, ex = test.left, test.comparators[0]
            if isinstance(ac, ast.Call) and isinstance(ac.func, ast.Name) and ac.func.id in ("set", "list", "tuple"):
                if len(ac.args) != 1 or ac.keywords or not (isinstance(ex, ast.Call)
                    and isinstance(ex.func, ast.Name) and ex.func.id == ac.func.id and len(ex.args) == 1 and not ex.keywords):
                    continue
                target_call(ac.args[0], entry)
                literal(ex.args[0])
            else:
                target_call(ac, entry)
                literal(ex)
            comparisons.append(ast.unparse(test))
        except (SyntaxError, ValueError):
            continue
    return list(dict.fromkeys(comparisons))[:5]


def observe(source, tests):
    results = []
    for expression in tests:
        test_code = f"{source}\n\ndef __visible_check(unused):\n    return bool({expression})\n"
        status, _ = untrusted_check("humaneval", test_code, [[None]], "__visible_check", [True],
                                    0.0, [0.001], fast_check=True)
        results.append({"expression": expression, "passes": status == PASS})
    return results


def grader(task, dataset, row, reference):
    if row["error"] or not row["content"]:
        checks = {"base": False, "plus": False}
    else:
        checks = score(task, dataset, sanitize(row["content"], entrypoint=task["entry_point"]), reference)
    return {**row, **checks, "passes": checks["base"] and checks["plus"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="robit/inkling-2-mini:iq3-xs")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--excluded", type=Path, required=True, help="Manifest JSONL from the fixed skill trial")
    parser.add_argument("--per-suite", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=384)
    parser.add_argument("--think", default="low", choices=("off", "low", "medium", "high"))
    parser.add_argument("--seed", type=int, default=64372)
    args = parser.parse_args()
    multiprocessing.set_start_method("fork")
    with args.excluded.open() as stream:
        exclude = set(json.loads(stream.readline())["manifest"]["tasks"])
    think = False if args.think == "off" else args.think
    client = Chat(args.model, args.url, args.tokens, think, 100)
    all_tasks = []
    for suite, getter in (("humaneval", get_human_eval_plus), ("mbpp", get_mbpp_plus)):
        tasks = sorted((x for x in getter().values() if x["task_id"] not in exclude), key=lambda x: x["task_id"])
        all_tasks.extend((suite, task) for task in random.Random(args.seed).sample(tasks, args.per_suite))
    groups = defaultdict(list)
    manifest = {"model": args.model, "digest": client.digest(), "version": client.version(),
                "seed": args.seed, "tokens_per_call": args.tokens, "think": think,
                "tasks": [task["task_id"] for _, task in all_tasks]}
    with args.output.open("x") as stream:
        print(json.dumps({"manifest": manifest}), file=stream, flush=True)
        for index, (suite, task) in enumerate(all_tasks):
            user = "Complete the Python function below. Return the full function as Python code.\n\n" + task["prompt"]
            first = client.ask(user)
            source = sanitize(first["content"], entrypoint=task["entry_point"]) if first["content"] else ""
            tests = visible_examples(task["prompt"], task["entry_point"])
            observations = observe(source, tests) if source else []
            guide = (user + "\n\nDraft implementation:\n" + source +
                     "\n\nReview this draft against the original contract. Return the complete corrected Python function.")
            feedback = "\n".join(f"{row['expression']}: {'passed' if row['passes'] else 'failed'}"
                                 for row in observations)
            prompts = {"revision": guide, "observed": guide}
            if observations:
                prompts["observed"] += "\nVisible example execution results for the draft:\n" + feedback
            revisions = {arm: client.ask(prompts[arm]) for arm in (
                ("revision", "observed") if index % 2 == 0 else ("observed", "revision"))}
            # The hidden oracle is first evaluated after both candidates have committed.
            reference = oracle(task, suite)
            rows = {arm: grader(task, suite, row, reference) for arm, row in {"first": first, **revisions}.items()}
            for arm, row in rows.items():
                groups[arm].append(row)
            item = {"id": task["task_id"], "suite": suite, "visible": observations, "scores": rows}
            print(json.dumps(item), file=stream, flush=True)
            print(json.dumps({"id": item["id"], "examples": len(observations),
                              "scores": {arm: row["passes"] for arm, row in rows.items()}}), flush=True)
    summary = {"manifest": manifest, "scores": {
        arm: {"n": len(rows), "pass": sum(row["passes"] for row in rows),
              "length_stops": sum(row["done"] == "length" for row in rows),
              "errors": sum(bool(row["error"]) for row in rows),
              "generated_tokens": sum(row["generated_tokens"] or 0 for row in rows)}
        for arm, rows in groups.items()}}
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
