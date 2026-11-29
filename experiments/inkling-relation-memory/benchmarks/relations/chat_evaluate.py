"""Compare stock and named relation modes through normal Ollama chat."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import random
import re
import statistics
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from endpoint import datasets


TOOL = {
    "type": "function",
    "function": {
        "name": "describe_component",
        "description": "Look up the named component in the read-only inventory.",
        "parameters": {
            "type": "object",
            "properties": {"component": {"type": "string"}},
            "required": ["component"],
        },
    },
}


@dataclass(frozen=True)
class Trial:
    ident: str
    group: str
    prompt: str
    expected: object
    tools: tuple = ()


def names(args):
    if args.updated_holdout:
        from endpoint_update import groups

        data = groups()
        splits = ("fresh-new", "fresh-retention")
    else:
        data = datasets(0)
        splits = ("familiar", "longer", "unseen", "negative")
    return [
        Trial(case.ident, split, case.text, case.expected)
        for split in splits
        for case in data[split][: args.limit]
    ]


def tools(_args):
    return [
        Trial(
            f"tool-{index}",
            "tool-call",
            f"Use describe_component to look up {name}. Only call the tool.",
            name,
            (TOOL,),
        )
        for index, name in enumerate(
            (
                "amber camera controller",
                "cedar event bridge",
                "lilac temperature sensor",
                "silver delivery crate",
            )
        )
    ]


def arc(args):
    files = sorted((args.dataset / "data" / "evaluation").glob("*.json"))
    if len(files) != 120:
        raise ValueError("Expected the official ARC-AGI-2 public evaluation split")
    rng = random.Random(46830)
    ordered = rng.sample(files, args.limit) if args.limit else files
    records = []
    for file in ordered:
        data = json.loads(file.read_text())
        if args.arc_encoding == "digits":

            def rows(grid):
                return ["".join(map(str, line)) for line in grid]

            grids = {
                "examples": [
                    {"input": rows(task["input"]), "output": rows(task["output"])}
                    for task in data["train"]
                ],
                "tests": [rows(task["input"]) for task in data["test"]],
            }
            req = (
                "Infer the grid rule from the examples and apply it to each test input. "
                "Each string is one grid row and each digit is a color. "
                "Return only a JSON array containing one list of row strings per test case, "
                "in the given order.\n" + json.dumps(grids, separators=(",", ":"))
            )
        else:
            grids = {
                "examples": data["train"],
                "tests": [row["input"] for row in data["test"]],
            }
            req = (
                "Infer the rule from the examples. Apply it to each test input. "
                "Return only a JSON array with one output grid for each test input in the given order.\n"
                + json.dumps(grids, separators=(",", ":"))
            )
        records.append(
            Trial(
                file.stem, "arc-agi-2-public", req, [t["output"] for t in data["test"]]
            )
        )
    return records


def evalplus(args):
    from evalplus.data import get_human_eval_plus, get_mbpp_plus

    sources = {"humaneval": get_human_eval_plus, "mbpp": get_mbpp_plus}
    records = []
    for name in sources:
        values = list(sources[name]().values())
        rng = random.Random(36891)
        subset = rng.sample(values, args.limit) if args.limit else values
        for item in subset:
            req = (
                "Complete the Python function below. Return the full function as Python code.\n\n"
                + item["prompt"]
            )
            records.append(Trial(item["task_id"], name, req, item["entry_point"]))
    return records


def answer(trial, model, url, enabled, budget):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": trial.prompt}],
        "stream": False,
        "think": False,
        "options": {
            "seed": 42,
            "temperature": 0.0,
            "num_ctx": 8192,
            "num_predict": budget,
            "loop_profile": True,
            "loop_relation_names": enabled,
        },
    }
    if trial.tools:
        payload["tools"] = trial.tools
    req = Request(
        url.rstrip("/") + "/api/chat",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    try:
        with urlopen(req, timeout=250) as response:
            code, result = response.status, json.load(response)
    except HTTPError as error:
        with error:
            code, result = error.code, json.load(error)
    profile = result.get("recurrence") or {}
    message = result.get("message") or {}
    return {
        "id": trial.ident,
        "suite": trial.group,
        "arm": "adapted" if enabled else "stock",
        "expected": trial.expected,
        "content": message.get("content", "").strip(),
        "calls": message.get("tool_calls", []),
        "status": profile.get("relation_status"),
        "why_done": result.get("done_reason"),
        "error": result.get("error"),
        "http": code,
        "wall_ms": round((time.perf_counter() - started) * 1000, 3),
        "first_token_ms": profile.get("time_to_first_token_ms"),
        "duration_ns": result.get("total_duration"),
        "load_ns": result.get("load_duration"),
        "generated_tokens": result.get("eval_count"),
        "prompt_eval": result.get("prompt_eval_count"),
        "gpu_layers": profile.get("gpu_layers"),
    }


def grade(row, suite):
    if row["error"]:
        return False
    if suite == "names":
        if row["expected"] is None:
            return (
                row["status"] in ("abstained", "skipped")
                if row["arm"] == "adapted"
                else None
            )
        return row["content"].lower().rstrip(".") == row["expected"]
    if suite == "tools":
        return len(row["calls"]) == 1 and all(
            call["function"]["name"] == "describe_component"
            and call["function"]["arguments"] == {"component": row["expected"]}
            for call in row["calls"]
        )
    if suite == "arc":
        contents = row["content"]
        fence = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", contents, flags=re.S)
        try:
            produced = json.loads(fence[1] if fence else contents)
            if not isinstance(produced, list) or any(
                not isinstance(grid, list) for grid in produced
            ):
                return False
            decoded = [
                [
                    [int(digit) for digit in line] if isinstance(line, str) else line
                    for line in grid
                ]
                for grid in produced
            ]
            if any(
                not isinstance(line, list)
                or any(type(pixel) is not int or not 0 <= pixel <= 9 for pixel in line)
                for grid in decoded
                for line in grid
            ):
                return False
            return decoded == row["expected"]
        except ValueError:
            return False
    return None  # The official EvalPlus execution harness grades these separately.


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("suite", choices=("names", "tools", "arc", "evalplus"))
    p.add_argument("--url", default="http://127.0.0.1:11479")
    p.add_argument("--model", default="robit/inkling-2-mini:iq3-xs")
    p.add_argument("--dataset", type=Path)
    p.add_argument("--arc-encoding", choices=("digits", "json"), default="digits")
    p.add_argument("--limit", type=int)
    p.add_argument("--updated-holdout", action="store_true")
    p.add_argument("--budget", type=int, default=256)
    p.add_argument("--arm", choices=("stock", "adapted", "both"), default="both")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    trials = {"names": names, "tools": tools, "arc": arc, "evalplus": evalplus}[
        args.suite
    ](args)
    arms = ("stock", "adapted") if args.arm == "both" else (args.arm,)
    stats = defaultdict(list)
    with args.output.open("x") as stream:
        for arm in arms:
            warm = Trial("warm", "warmup", "Reply with the number 4.", "4")
            ready = answer(warm, args.model, args.url, arm == "adapted", 12)
            if ready["http"] != 200:
                raise RuntimeError(f"warmup failed for {arm}: {ready}")
            for trial in trials:
                row = answer(trial, args.model, args.url, arm == "adapted", args.budget)
                row["correct"] = grade(row, args.suite)
                stats[f"{row['arm']}/{row['suite']}"].append(row)
                stream.write(json.dumps(row) + "\n")
                stream.flush()
    report = {}
    for group, rows in stats.items():
        report[group] = {
            "n": len(rows),
            "errors": sum(r["http"] != 200 for r in rows),
            "graded": sum(r["correct"] is not None for r in rows),
            "correct": sum(r["correct"] is True for r in rows),
            "copied": sum(r["status"] == "copied" for r in rows),
            "median_wall_ms": round(statistics.median(r["wall_ms"] for r in rows), 1),
        }
    args.output.with_suffix(".summary.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
