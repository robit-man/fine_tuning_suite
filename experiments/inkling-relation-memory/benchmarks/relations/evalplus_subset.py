"""Score a declared subset with EvalPlus's oracle and execution functions."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import multiprocessing
from pathlib import Path

from evalplus.data import get_human_eval_plus, get_mbpp_plus
from evalplus.eval import PASS, untrusted_check
from evalplus.eval._special_oracle import MBPP_OUTPUT_NOT_NONE_TASKS
from evalplus.gen.util import trusted_exec
from evalplus.sanitize import sanitize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("responses", nargs="+", type=Path)
    args = parser.parse_args()
    # Match the EvalPlus 0.3.1 Linux worker model on Python 3.13+.
    multiprocessing.set_start_method("fork")
    datasets = {"humaneval": get_human_eval_plus(), "mbpp": get_mbpp_plus()}
    oracle = {}
    summary = defaultdict(lambda: {"n": 0, "base": 0, "plus": 0})
    for file in args.responses:
        for line in file.read_text().splitlines():
            row = json.loads(line)
            dataset, ident = row["suite"], row["id"]
            task = datasets[dataset][ident]
            entry = task["entry_point"]
            group = f"{row['arm']}/{dataset}"
            summary[group]["n"] += 1
            if row["http"] != 200:
                print(
                    json.dumps(
                        {
                            "id": ident,
                            "arm": row["arm"],
                            "benchmark_error": row["error"],
                        }
                    ),
                    flush=True,
                )
                continue
            source = sanitize(row["content"], entrypoint=entry)
            result = {}
            for split in ("base", "plus"):
                inputs = task[f"{split}_input"]
                key = dataset, ident, split
                if key not in oracle:
                    oracle[key] = trusted_exec(
                        task["prompt"] + task["canonical_solution"],
                        inputs,
                        entry,
                        record_time=True,
                        output_not_none=dataset == "mbpp"
                        and entry in MBPP_OUTPUT_NOT_NONE_TASKS,
                    )
                expected, timings = oracle[key]
                status, _ = untrusted_check(
                    dataset,
                    source,
                    inputs,
                    entry,
                    expected,
                    task["atol"],
                    timings,
                    fast_check=True,
                )
                result[split] = status
            summary[group]["base"] += result["base"] == PASS
            summary[group]["plus"] += result["base"] == PASS and result["plus"] == PASS
            print(json.dumps({"id": ident, "arm": row["arm"], **result}), flush=True)
    print(json.dumps({"summary": dict(summary)}), flush=True)


if __name__ == "__main__":
    main()
