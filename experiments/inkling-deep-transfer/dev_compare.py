"""Check native adapted behavior on APPS and ARC development fixtures."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import sys

from corpus import simple_python, verifies

BENCH = Path(__file__).resolve().parents[1] / "inkling-evidence-state"
sys.path.insert(0, str(BENCH))
from inference import Chat  # noqa: E402


def read_grid(text):
    if text.lstrip().startswith("```"):
        text = text.strip().split("\n", 1)[-1].rsplit("```", 1)[0]
    try:
        return json.loads(text)
    except ValueError:
        return None


def read_code(text):
    code = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL)
    return (code.group(1) if code else text).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("development", type=Path)
    parser.add_argument("apps", type=Path)
    parser.add_argument("stock_url")
    parser.add_argument("candidate_url")
    parser.add_argument("candidate")
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=8, help="Each development domain")
    parser.add_argument("--skip-per-domain", type=int, default=0)
    parser.add_argument("--reuse-stock", type=Path)
    args = parser.parse_args()
    rows = list(map(json.loads, args.development.read_text().splitlines()))
    rows = [item for name in ("code", "grid") for item in
            sorted((row for row in rows if row["kind"] == name), key=lambda row: row["id"])[
                args.skip_per_domain:args.skip_per_domain + args.limit]]
    codes = {int(item["id"].removeprefix("apps-")) for item in rows if item["kind"] == "code"}
    with args.apps.open() as file:
        checks = {row["id"]: json.loads(row["input_output"]) for row in map(json.loads, file) if row["id"] in codes}
    controls = {"stock": Chat("robit/inkling-2-mini:iq3-xs", args.stock_url, 1024, "low", 160),
                "adapted": Chat(args.candidate, args.candidate_url, 1024, "low", 160)}
    score = Counter()
    trials = []
    evaluated = Counter(row["kind"] for row in rows)
    identity = {"stock_digest": controls["stock"].digest(), "stock_version": controls["stock"].version(),
                "prompt_sha256": hashlib.sha256(json.dumps(
                    [(row["kind"], row["id"], row["messages"][-2]["content"]) for row in rows]
                ).encode()).hexdigest(), "max_tokens": 1024, "thinking": "low"}
    reused = {}
    if args.reuse_stock:
        previous = json.loads(args.reuse_stock.read_text())
        if previous["identity"] != identity:
            raise ValueError("stock development receipt has a different protocol or cohort")
        reused = {row["id"]: row for row in previous["trials"] if row["arm"] == "stock"}
        if set(reused) != {row["id"] for row in rows}:
            raise ValueError("incomplete stock development receipt")
    with ThreadPoolExecutor(max_workers=2) as workers:
        for index, row in enumerate(rows):
            prompt = row["messages"][-2]["content"]
            pending = {label: workers.submit(chat.ask, prompt, include_thinking=True)
                       for label, chat in controls.items() if label != "stock" or not reused}
            for label in controls:
                if label not in pending:
                    trial = reused[row["id"]]
                else:
                    response = pending[label].result()
                    thought_chars = len(response.pop("thinking"))
                    passed = False
                    if response["content"] and not response["error"]:
                        if row["kind"] == "grid":
                            passed = read_grid(response["content"]) == json.loads(row["messages"][-1]["content"])
                        else:
                            program = read_code(response["content"])
                            cases = checks[int(row["id"].removeprefix("apps-"))]
                            passed = simple_python(program) and verifies(program, cases)
                    trial = {"id": row["id"], "kind": row["kind"], "arm": label, "pass": passed,
                             "reasoning_chars": thought_chars, **response}
                trials.append(trial)
                score[f"{label}/{row['kind']}"] += trial["pass"]
            print(json.dumps({"event": "development-trial", "completed": index + 1,
                              "tasks": len(rows), "pass_counts": dict(score)}), flush=True)
    reasoning = {f"{arm}/{kind}": median(trial["reasoning_chars"] for trial in trials
                                          if trial["arm"] == arm and trial["kind"] == kind)
                 for arm in controls for kind in evaluated}
    with args.output.open("x") as file:
        print(json.dumps({"pass_counts": dict(score), "tasks_by_domain": dict(evaluated),
                          "median_reasoning_chars": reasoning, "trials": trials, "identity": identity,
                          "candidate_digest": controls["adapted"].digest()}, indent=2), file=file)


if __name__ == "__main__":
    main()
