"""Turn collected training episodes into supervised rounds and preference pairs for the attention adapter.

  python build_dataset.py --collect DIR --trace DIR/rounds.jsonl --out dataset.jsonl

Rows (one JSON object per line):
  {"kind": "sft", "episode", "messages", "tools", "audio_index", "wav", "target"}
  {"kind": "pair", "episode", "messages", "tools", "audio_index", "wav", "chosen", "rejected"}

Sources, all from the model's own runs on randomized training worlds (never the frozen eval):
  * every round of an episode that passed the strict checks becomes supervised;
  * when one attempt of a seed passed and another failed, their first rounds (same state) form a pair;
  * a failed file episode whose only fault was writing the spoken name literally ("notes_dot_t_x_t.txt")
    gets that one round corrected to the real file name, which the task defines, and supervised.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

LITERAL = re.compile(r"(?i)[\w-]*_?dot_?[\w-]*")


def rounds_of(trace: Path) -> list[dict]:
    return [json.loads(line) for line in trace.read_text().splitlines() if line.strip()]


def decision(raw: str) -> str:
    """The part of a round that matters for a preference: which tool and arguments, or a plain reply."""
    body = re.sub(r"(?s)<think>.*?</think>", "", raw).strip()
    calls = re.findall(r"(?s)<function=([\w.-]+)>(.*?)</function>", body)
    return json.dumps(calls) if calls else "reply"


def expected_files(case: dict) -> list[str]:
    return [check[1] for check in case["checks"] if check[0] in ("file_has", "file_absent")]


def corrected(raw: str, case: dict) -> str | None:
    """Replace a literally spelled spoken file name with the one the task asked for."""
    names = expected_files(case)
    if not names or "dot" not in raw.casefold():
        return None
    stem = names[0].rsplit("/", 1)[-1].split(".")[0]
    fixed, count = re.subn(rf"(?i){re.escape(stem)}[\w-]*?_?dot_?[\w-]*(\.\w+)?", names[0].rsplit("/", 1)[-1], raw)
    return fixed if count else None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--collect", type=Path, required=True)
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rounds = rounds_of(args.trace)
    by_seed = defaultdict(list)
    for path in sorted(args.collect.glob("train-*-*.json")):
        receipt = json.loads(path.read_text())
        first, last = receipt["rounds"]
        receipt["traced"] = rounds[first:last]
        by_seed[receipt["case"]["id"]].append(receipt)
    rows, counts = [], defaultdict(int)

    def base(receipt, traced):
        return {"episode": receipt["case"]["id"], "messages": traced["messages"], "tools": traced["tools"],
                "audio_index": traced["audio_index"], "wav": receipt["wav"]}

    for seed, attempts in by_seed.items():
        passed = [a for a in attempts if a["outcome"]["passed"] and a["traced"]]
        failed = [a for a in attempts if not a["outcome"]["passed"] and a["traced"]]
        for receipt in passed[:1]:
            for traced in receipt["traced"]:
                if traced["finished"]:
                    rows.append({"kind": "sft", **base(receipt, traced), "target": traced["raw"]})
                    counts[f"sft_{receipt['case']['kind']}"] += 1
        if passed and failed:
            good, bad = passed[0]["traced"][0], failed[0]["traced"][0]
            if good["messages"] == bad["messages"] and decision(good["raw"]) != decision(bad["raw"]):
                rows.append({"kind": "pair", **base(passed[0], good), "chosen": good["raw"], "rejected": bad["raw"]})
                counts[f"pair_{passed[0]['case']['kind']}"] += 1
        if not passed and failed and failed[0]["case"]["kind"] == "file":
            receipt = failed[0]
            for traced in receipt["traced"]:
                fix = corrected(traced["raw"], receipt["case"])
                if fix is not None and fix != traced["raw"]:
                    rows.append({"kind": "sft", **base(receipt, traced), "target": fix, "corrected": True})
                    rows.append({"kind": "pair", **base(receipt, traced), "chosen": fix, "rejected": traced["raw"]})
                    counts["file_name_correction"] += 1
                    break
    args.out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(json.dumps({"episodes": len(by_seed), "rows": len(rows), **counts}))


if __name__ == "__main__":
    main()
