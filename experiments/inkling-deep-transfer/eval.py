"""Seal and execute matched, held-out IQ3_XS benchmark cohorts."""

import argparse
import hashlib
import json
import math
import multiprocessing
from pathlib import Path
import random
import sys

BENCH = Path(__file__).resolve().parents[1] / "inkling-evidence-state"
sys.path.insert(0, str(BENCH))
from coding_bench import get_human_eval_plus, get_mbpp_plus, oracle, sanitize, score  # noqa: E402
from inference import Chat  # noqa: E402


SEED = 288401
TERMINAL = (
    "adaptive-rejection-sampler", "build-cython-ext", "build-pmars", "build-pov-ray",
    "chess-best-move", "circuit-fibsqrt", "cobol-modernization", "compile-compcert",
    "constraints-scheduling", "count-dataset-tokens", "db-wal-recovery", "distribution-search",
    "extract-moves-from-video", "financial-document-processor", "gcode-to-text", "git-multibranch",
    "gpt2-codegolf", "headless-terminal", "kv-store-grpc", "large-scale-text-editing",
    "largest-eigenval", "llm-inference-batching-scheduler", "log-summary-date-ranges",
    "merge-diff-arc-agi-task", "multi-source-data-merger", "overfull-hbox",
    "polyglot-c-py", "polyglot-rust-c", "portfolio-optimization", "query-optimize",
    "regex-chess", "regex-log", "sqlite-db-truncate", "sqlite-with-gcov",
    "torch-pipeline-parallelism", "write-compressor",
)


def sources():
    return {"humaneval": get_human_eval_plus(), "mbpp": get_mbpp_plus()}


def freeze(args):
    holdouts = {
        name: random.Random(SEED).sample(sorted(set(items) - set(args.exclude)), args.per_coding)
        for name, items in sources().items()
    }
    arc = sorted(path.stem for path in (args.arc / "data/evaluation").glob("*.json"))
    holdouts["arc"] = random.Random(SEED).sample([ident for ident in arc if ident not in set(args.exclude)], args.per_arc)
    holdouts["terminal"] = list(TERMINAL)
    packed = {"seed": SEED, "context": 8192, "tokens": 1024, "thinking": "low", "temperature": 0,
              "min_gain_pp": 5, "confidence": 0.95, "cohorts": holdouts}
    with args.manifest.open("x", encoding="utf-8") as out:
        json.dump(packed, out, indent=2)
        out.write("\n")
    print(json.dumps({"frozen": {name: len(items) for name, items in holdouts.items()},
                      "sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest()}))


def work_items(args, manifest):
    if args.suite == "arc":
        for ident in manifest["cohorts"]["arc"]:
            case = json.loads((args.arc / "data/evaluation" / f"{ident}.json").read_text())

            def rows(grid):
                return ["".join(str(value) for value in row) for row in grid]

            example = [{"input": rows(x["input"]), "output": rows(x["output"])} for x in case["train"]]
            inputs = [rows(x["input"]) for x in case["test"]]
            prompt = ("Infer the transformation from the example pairs. Digits are colors. "
                      "Return only a JSON array of output grids, one grid per test input, with one string per row.\n"
                      + json.dumps({"examples": example, "tests": inputs}, separators=(",", ":")))
            expected = [rows(x["output"]) for x in case["test"]]
            yield "arc", ident, prompt, expected
    else:
        for suite, cases in sources().items():
            for ident in manifest["cohorts"][suite]:
                case = cases[ident]
                prompt = "Complete the Python function below. Return the full function as Python code.\n\n" + case["prompt"]
                yield suite, ident, prompt, case


def arc_score(text, expected):
    try:
        if text.strip().startswith("```"):
            text = text.strip().split("\n", 1)[-1].rsplit("```", 1)[0]
        return json.loads(text) == expected
    except (ValueError, TypeError):
        return False


def run(args):
    multiprocessing.set_start_method("fork")
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    digest = hashlib.sha256(raw).hexdigest()
    chat = Chat(args.model, args.url, manifest["tokens"], manifest["thinking"], 160)
    seen = set()
    if args.output.exists():
        with args.output.open() as source:
            head = json.loads(source.readline())["manifest"]
            if head["cohort_sha256"] != digest or head["model_digest"] != chat.digest():
                raise ValueError("resume would mix model or benchmark identities")
            seen.update(row["id"] for row in map(json.loads, source))
    with args.output.open("a") as out:
        if not seen and out.tell() == 0:
            print(json.dumps({"manifest": {"cohort_sha256": digest, "model": args.model,
                                          "model_digest": chat.digest(), "server": chat.version()}}),
                  file=out, flush=True)
        for suite, ident, prompt, case in work_items(args, manifest):
            if ident in seen:
                continue
            row = chat.ask(prompt)
            passed = False
            if row["content"] and not row["error"]:
                if suite == "arc":
                    passed = arc_score(row["content"], case)
                else:
                    entry = case["entry_point"]
                    checks = score(case, suite, sanitize(row["content"], entrypoint=entry), oracle(case, suite))
                    passed = all(checks.values())
            item = {"suite": suite, "id": ident, **row, "passes": passed}
            print(json.dumps(item), file=out, flush=True)
            print(json.dumps({key: item[key] for key in ("suite", "id", "passes", "http", "wall_ms")}), flush=True)


def proportion_interval(prop, n, z=1.959963984540054):
    residual = z * math.sqrt(prop * (1 - prop) / n + z * z / (4 * n * n))
    return ((prop + z * z / (2 * n) - residual) / (1 + z * z / n),
            (prop + z * z / (2 * n) + residual) / (1 + z * z / n))


def paired(stock, adapted):
    n = len(stock)
    wins = sum(a and not b for a, b in zip(adapted, stock, strict=True))
    losses = sum(b and not a for a, b in zip(adapted, stock, strict=True))
    changes = wins + losses
    low, high = proportion_interval(wins / changes, changes) if changes else (0.5, 0.5)
    return {"n": n, "stock": sum(stock), "adapted": sum(adapted), "wins": wins, "losses": losses,
            "delta_pp": 100 * (wins - losses) / n,
            "conditional_directional_interval_pp": [100 * (2 * low - 1) * changes / n,
                                                    100 * (2 * high - 1) * changes / n],
            "exact_two_sided": min(1, 2 * sum(math.comb(changes, k) for k in range(min(wins, losses) + 1))
                                   / 2 ** changes)}


def compare(args):
    manifest = json.loads(args.manifest.read_text())
    digest = hashlib.sha256(args.manifest.read_bytes()).hexdigest()

    def read(path):
        with path.open() as file:
            header = json.loads(file.readline())["manifest"]
            if header["cohort_sha256"] != digest:
                raise ValueError("different benchmark cohorts")
            rows = list(map(json.loads, file))
        unique = {row["id"]: row for row in rows}
        if len(unique) != len(rows):
            raise ValueError(f"duplicate rows in {path}")
        return unique

    stock, adapted = read(args.stock), read(args.adapted)
    report = {}
    for name, ids in manifest["cohorts"].items():
        if not set(ids).intersection(stock.keys() | adapted.keys()):
            continue
        if not set(ids) <= stock.keys() & adapted.keys():
            report[name] = {"state": "incomplete", "stock_n": len(stock.keys() & set(ids)),
                            "adapted_n": len(adapted.keys() & set(ids)), "expected": len(ids)}
            continue
        info = paired([stock[i]["passes"] for i in ids], [adapted[i]["passes"] for i in ids])
        complete = [i for i in ids if stock[i]["http"] == 200 == adapted[i]["http"]]
        clean = paired([stock[i]["passes"] for i in complete], [adapted[i]["passes"] for i in complete]) if complete else None
        report[name] = {**info, "both_requests_succeeded": clean,
                        "gate": bool(info["delta_pp"] >= 5 and info["exact_two_sided"] <= 0.05
                                     and clean and clean["delta_pp"] >= 5
                                     and clean["exact_two_sided"] <= 0.05)}
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(required=True)
    p = actions.add_parser("freeze")
    p.set_defaults(fn=freeze)
    p.add_argument("manifest", type=Path)
    p.add_argument("--arc", type=Path, required=True)
    p.add_argument("--per-coding", type=int, default=96)
    p.add_argument("--per-arc", type=int, default=64)
    p.add_argument("--exclude", nargs="*", default=[])
    p = actions.add_parser("run")
    p.set_defaults(fn=run)
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--suite", choices=("coding", "arc"), default="coding")
    p.add_argument("--arc", type=Path)
    p.add_argument("--url", default="http://127.0.0.1:11469")
    p.add_argument("--model", default="robit/inkling-2-mini:iq3-xs")
    p = actions.add_parser("compare")
    p.set_defaults(fn=compare)
    p.add_argument("manifest", type=Path)
    p.add_argument("stock", type=Path)
    p.add_argument("adapted", type=Path)
    args = parser.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
