"""Check native adapted behavior on APPS and ARC development fixtures."""

import argparse
from collections import Counter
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
    args = parser.parse_args()
    rows = list(map(json.loads, args.development.read_text().splitlines()))
    rows = [item for name in ("code", "grid") for item in
            sorted((row for row in rows if row["kind"] == name), key=lambda row: row["id"])[:args.limit]]
    codes = {int(item["id"].removeprefix("apps-")) for item in rows if item["kind"] == "code"}
    with args.apps.open() as file:
        checks = {row["id"]: json.loads(row["input_output"]) for row in map(json.loads, file) if row["id"] in codes}
    controls = {"stock": Chat("robit/inkling-2-mini:iq3-xs", args.stock_url, 1024, "low", 160),
                "adapted": Chat(args.candidate, args.candidate_url, 1024, "low", 160)}
    score = Counter()
    trials = []
    evaluated = Counter(row["kind"] for row in rows)
    for index, row in enumerate(rows):
        prompt = row["messages"][-2]["content"]
        for label in (("stock", "adapted") if index % 2 == 0 else ("adapted", "stock")):
            response = controls[label].ask(prompt, include_thinking=True)
            thought_chars = len(response.pop("thinking"))
            passed = False
            if response["content"] and not response["error"]:
                if row["kind"] == "grid":
                    passed = read_grid(response["content"]) == json.loads(row["messages"][-1]["content"])
                else:
                    program = read_code(response["content"])
                    passed = simple_python(program) and verifies(program, checks[int(row["id"].removeprefix("apps-"))])
            trials.append({"id": row["id"], "kind": row["kind"], "arm": label, "pass": passed,
                           "reasoning_chars": thought_chars, **response})
            score[f"{label}/{row['kind']}"] += passed
    reasoning = {f"{arm}/{kind}": median(trial["reasoning_chars"] for trial in trials
                                          if trial["arm"] == arm and trial["kind"] == kind)
                 for arm in controls for kind in evaluated}
    with args.output.open("x") as file:
        print(json.dumps({"pass_counts": dict(score), "tasks_by_domain": dict(evaluated),
                          "median_reasoning_chars": reasoning, "trials": trials}, indent=2), file=file)


if __name__ == "__main__":
    main()
