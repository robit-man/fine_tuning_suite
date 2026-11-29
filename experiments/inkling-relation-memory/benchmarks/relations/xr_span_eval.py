"""Exercise the restored learned reader through the real Ollama XR endpoint."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from answer_only import PREFIX, SUFFIX
from data import LABELS
from plasticity import partition


NEGATIVES = (
    "Write a release announcement for updated capture drivers and include a checklist for reproducing any camera problem.",
    "What are two ways to keep a service running after a system reboot while preserving a useful log of failures?",
    "Explain the difference between a component that produces sensor output and a service that consumes it.",
    "Revise this status message with clear timing. At 9 in the morning image capture became available again.",
    "Find the typo in a list of letters. Apple, Beetle, Carrot, Dapple, Elephant, Fox, Grappes, House.",
    "Describe the main steps for building a small calculator that stores its last result across launches.",
    "Discuss why graph traversal can return no result for a connected component when the edge directions matter.",
    "Summarize this maintenance report. Begin with devices that were restored and end with the remaining repair jobs.",
)


def unrelated():
    for i, text in enumerate(NEGATIVES * 6):
        detail = (
            f"This is support note {i + 1001}. Write clearly for an operator who knows the service name "
            "but has no context from the earlier conversation. Infer nothing about the installation. Give "
            "one concrete next step and explain how to evaluate its result with an ordinary status check."
        )
        yield (
            f"unrelated-{i}",
            "unrelated",
            PREFIX
            + "<|message_user|><|content_text|>"
            + text
            + " "
            + detail
            + SUFFIX
            + " ",
            None,
        )


def check_api(url, model, prompt):
    pay = {
        "model": model,
        "prompt": prompt,
        "raw": True,
        "stream": False,
        "think": False,
        "options": {
            "loop_relation_memory": True,
            "loop_answer_only": True,
            "loop_profile": True,
            "num_predict": 1,
            "num_ctx": 8192,
            "temperature": 0,
            "seed": 42,
        },
    }
    req = Request(
        url.rstrip("/") + "/api/generate",
        data=json.dumps(pay).encode(),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    try:
        with urlopen(req, timeout=120) as response:
            code, result = response.status, json.load(response)
    except HTTPError as error:
        code, result = error.code, json.load(error)
        error.close()
    return {
        "http": code,
        "response": result.get("response", "").strip(),
        "error": result.get("error"),
        "done": result.get("done", False),
        "profile": result.get("recurrence"),
        "wall_ms": (time.perf_counter() - started) * 1000,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:11479")
    parser.add_argument("--model", default="robit/inkling-2-mini:iq3-xs")
    parser.add_argument("--standalone", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--negative-limit", type=int, default=48)
    args = parser.parse_args()
    expected = {}
    if args.standalone:
        with args.standalone.open() as stream:
            for line in stream:
                row = json.loads(line)
                if row["group"].endswith("/restored"):
                    expected[row["group"].split("/")[0], row["id"]] = LABELS[
                        row["answer"]
                    ]
    cases = [
        (c.ident, c.split, c.prompt, LABELS[c.answer])
        for c in partition()
        if c.split.startswith("fresh-")
    ]
    if args.limit:
        cases = [c for c in cases if int(c[0].rsplit("-", 1)[-1]) < args.limit]
    data = defaultdict(list)
    with args.output.open("x") as stream:
        for ident, group, prompt, answer in [
            *cases,
            *list(unrelated())[: args.negative_limit],
        ]:
            row = {
                "id": ident,
                "group": group,
                "expected": answer,
                **check_api(args.url, args.model, prompt),
            }
            standalone = expected.get((group, ident))
            if standalone is not None:
                row["standalone_equal"] = row["response"] == standalone
                row["standalone_answer"] = standalone
            data[group].append(row)
            stream.write(json.dumps(row) + "\n")
            stream.flush()
    summary = {}
    for group, rows in data.items():
        answered = [row for row in rows if row["done"] and not row["error"]]
        summary[group] = {
            "n": len(rows),
            "answered": len(answered),
            "correct": sum(row["response"] == row["expected"] for row in answered),
            "standalone_equal": sum(
                row.get("standalone_equal", False) for row in answered
            ),
            "wall_p50_ms": statistics.median(row["wall_ms"] for row in rows),
            "wall_p95_ms": sorted(row["wall_ms"] for row in rows)[
                max(0, (len(rows) * 95 + 99) // 100 - 1)
            ],
            "gpu_layers": sorted(
                {(row["profile"] or {}).get("gpu_layers", 0) for row in answered}
            ),
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
