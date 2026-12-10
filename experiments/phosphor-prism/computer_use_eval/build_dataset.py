"""Turn collected training episodes into supervised rounds and preference pairs for the attention adapter.

  python build_dataset.py --collect DIR --trace DIR/rounds.jsonl --out dataset.jsonl

Rows (one JSON object per line):
  {"kind": "sft", "episode", "task_kind", "messages", "tools", "audio_index", "wav", "target"}
  {"kind": "pair", "episode", "task_kind", "messages", "tools", "audio_index", "wav", "chosen", "rejected"}

Sources, all from the model's own runs on randomized training worlds (never the frozen eval):
  * every round of an episode that passed the strict checks becomes supervised;
  * when one attempt of a seed passed and another failed, their first rounds (same state) form a pair;
  * a failed file episode whose only fault was writing the spoken name literally ("notes_dot_t_x_t.txt")
    gets that one round corrected to the real file name, which the task defines, and supervised;
  * a passing teacher demonstration (teacher_serve.py) gives every round whose text is exactly the scripted
    step for that state (a round the model decoded after a failed screen read is left out);
  * when a seed has a passing demonstration and a failed model attempt, their first rounds (same state) form a
    pair preferring the demonstration's step;
  * a failed form episode that typed a misheard value ("Filik Whitlock" for Felix Whitlock) gets that
    round's typed text replaced by the value the spoken request named, as a supervised row and as a
    pair preferring the correction over the original at the identical state.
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


TYPED = re.compile(r"(?s)(<function=computer>.*?<parameter=action>\s*type\s*</parameter>.*?<parameter=text>\n)(.*?)(\n</parameter>)")


def spoken_values(case: dict) -> list[str]:
    """Form values the request spoke, in the prompt's own casing (a check value the prompt does not contain is skipped)."""
    values = []
    for check in case["checks"]:
        if check[0] != "post":
            continue
        for value in check[2].values():
            found = re.search(re.escape(str(value)), case["prompt"], re.IGNORECASE)
            if found:
                values.append(found.group(0))
    return values


def corrected_typing(raw: str, case: dict) -> str | None:
    """Replace typed text that misheard a spoken form value with that value."""
    from difflib import SequenceMatcher

    values = spoken_values(case)
    if not values:
        return None

    def fix(match):
        typed = match.group(2)
        if any(value.casefold() in typed.casefold() for value in values):
            return match.group(0)
        best = max(values, key=lambda value: SequenceMatcher(None, typed.casefold(), value.casefold()).ratio())
        if SequenceMatcher(None, typed.casefold(), best.casefold()).ratio() < 0.6:
            return match.group(0)
        return match.group(1) + best + match.group(3)

    fixed = TYPED.sub(fix, raw)
    return fixed if fixed != raw else None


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
        case = receipt["case"]
        return {"episode": case["id"], "task_kind": case["kind"],
                "messages": traced["messages"], "tools": traced["tools"],
                "audio_index": traced["audio_index"], "wav": receipt["wav"]}

    from teacher import next_raw
    from train_tasks import episode

    for seed, every in by_seed.items():
        demos = [a for a in every if a.get("teacher") and a["outcome"]["passed"] and a["traced"]]
        attempts = [a for a in every if not a.get("teacher")]
        full = episode(int(seed.rsplit("-", 1)[1])) if demos else None
        for receipt in demos[:1]:
            for traced in receipt["traced"]:
                if traced["finished"] and traced["raw"] == next_raw(full, traced["messages"]):
                    rows.append({"kind": "sft", **base(receipt, traced), "target": traced["raw"], "teacher": True})
                    counts[f"teacher_{receipt['case']['kind']}"] += 1
        model_failed = [a for a in attempts if not a["outcome"]["passed"] and a["traced"]]
        if demos and model_failed:
            good, bad = demos[0]["traced"][0], model_failed[0]["traced"][0]
            if good["messages"] == bad["messages"] and decision(good["raw"]) != decision(bad["raw"]):
                rows.append({"kind": "pair", **base(demos[0], good), "chosen": good["raw"], "rejected": bad["raw"],
                             "teacher": True})
                counts[f"teacher_pair_{demos[0]['case']['kind']}"] += 1
            elif good["messages"] != bad["messages"]:
                counts["teacher_pair_state_differs"] += 1
        passed = [a for a in attempts if a["outcome"]["passed"] and a["traced"]]
        failed = model_failed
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
        if not passed and failed and failed[0]["case"]["kind"] == "browser":
            receipt = failed[0]
            for traced in receipt["traced"]:
                fix = corrected_typing(traced["raw"], receipt["case"])
                if fix is not None:
                    rows.append({"kind": "sft", **base(receipt, traced), "target": fix, "corrected": True})
                    rows.append({"kind": "pair", **base(receipt, traced), "chosen": fix, "rejected": traced["raw"]})
                    counts["typed_value_correction"] += 1
                    break
    args.out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    print(json.dumps({"episodes": len(by_seed), "rows": len(rows), **counts}))


if __name__ == "__main__":
    main()
