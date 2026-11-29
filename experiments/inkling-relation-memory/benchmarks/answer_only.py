#!/usr/bin/env python3
"""Score one native output token on randomized pointer-following tasks."""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import string
import time
from collections import defaultdict
from pathlib import Path

from run import post

DEPTHS = (3, 4, 5, 6, 8, 16)
PREFIX = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
SUFFIX = "<|end_message|><|message_model|><|content_text|>Answer:"


def cases(seed, per_hop):
    rng = random.Random(seed)
    trials = []
    for hops in range(2, 13):
        for repeat in range(per_hop):
            nodes = list(string.ascii_uppercase)
            rng.shuffle(nodes)
            distractors = nodes[17:]
            chain = nodes[:17]
            edges = {left: right for cycle in (chain, distractors)
                     for left, right in zip(cycle, cycle[1:] + cycle[:1])}
            start = rng.choice(chain)
            expected = start
            for _ in range(hops):
                expected = edges[expected]
            ordering = list(nodes)
            rng.shuffle(ordering)
            table = "\n".join(f"{node} -> {edges[node]}" for node in ordering)
            prompt = ("Each line of the lookup table maps its left letter to its right letter. "
                      f"Start at {start}. Follow exactly {hops} mappings, taking the right letter at each step. "
                      "Return the final letter only.\n\nLookup table\n" + table)
            trials.append({"id": f"h{hops:02}-{repeat:02}", "hops": hops, "expected": expected,
                           "prompt": PREFIX + "<|message_user|><|content_text|>" + prompt + SUFFIX + " "})
    rng.shuffle(trials)
    return trials


def answer_hops(dataset):
    positions = {}
    for item in dataset:
        edges = dict(re.findall(r"(?m)^([A-Z]) -> ([A-Z])", item["prompt"]))
        node = re.search(r"Start at ([A-Z])", item["prompt"])[1]
        route = {}
        while node not in route:
            route[node] = len(route)
            node = edges[node]
        positions[item["id"]] = route
    return positions


def summarize(path, csv_path, dataset=None):
    import csv
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    positions = answer_hops(dataset) if dataset is not None else {}
    groups = defaultdict(list)
    for row in rows:
        groups[(row["model"], row["loops"], row.get("message_scale", 1.0),
                row.get("scale_from_pass", 0))].append(row)
    with csv_path.open("w", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "passes", "message_scale", "scale_from_pass", "hops",
                         "trials", "errors", "valid_labels", "correct", "accuracy", "mean_prefill_ms",
                         "copies_start", "selects_one_hop", "selects_two_hops", "distractor_outputs"])
        for key, group in sorted(groups.items()):
            for hops in ("all", *range(2, 13)):
                selected = [row for row in group if hops == "all" or row["hops"] == hops]
                if not selected:
                    continue
                counted = [row for row in selected if row.get("status") == "ok"]
                correct = sum(row["correct"] for row in counted)
                prefill = [row["prompt_eval_ms"] for row in counted]
                distances = [positions[row["trial"]].get(row["answer"]) for row in counted] if positions else []
                writer.writerow([*key, hops, len(selected), len(selected)-len(counted),
                                 sum(row["valid_label"] for row in counted), correct,
                                 f"{correct/len(counted):.6f}" if counted else "",
                                 f"{sum(prefill)/len(prefill):.3f}" if prefill else "",
                                 *(distances.count(step) if positions else "" for step in (0, 1, 2, None))])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:11469")
    parser.add_argument("--model", required=True)
    parser.add_argument("--loops", type=int, nargs="+", default=DEPTHS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cases-per-hop", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--message-scale", type=float, nargs="+", default=[1.0])
    parser.add_argument("--scale-from-pass", type=int)
    args = parser.parse_args()
    if args.cases_per_hop < 1:
        parser.error("cases-per-hop must be positive")
    if args.message_scale != [1.0] and args.scale_from_pass is None:
        parser.error("supply the first affected pass for the damping trials")
    dataset = cases(args.seed, args.cases_per_hop)
    digest = hashlib.sha256(json.dumps(dataset, sort_keys=True).encode()).hexdigest()
    errors = 0
    with args.output.open("x", encoding="utf-8") as output:
        for loops in args.loops:
            for scale in args.message_scale:
                opts = {"num_loops": loops, "loop_experimental": True, "loop_profile": True,
                        "num_predict": 1, "seed": args.seed, "temperature": 0, "loop_answer_only": True,
                        "num_ctx": 8192, "num_batch": 128}
                if args.scale_from_pass is not None:
                    opts.update(loop_message_scale=scale, loop_scale_from_pass=args.scale_from_pass)
                common = {"model": args.model, "raw": True, "stream": False,
                          "keep_alive": "15m", "options": opts}
                run = {"model": args.model, "loops": loops, "message_scale": scale,
                       "scale_from_pass": args.scale_from_pass or 0, "dataset_sha256": digest}
                for item in dataset:
                    row = {**run, "trial": item["id"], "hops": item["hops"], "expected": item["expected"]}
                    started = time.monotonic()
                    try:
                        reply = post(args.base, "/api/generate", {**common, "prompt": item["prompt"],
                                     "logprobs": True, "top_logprobs": 5}, 160)
                        profile = reply["recurrence"]
                        if profile["effective_loops"] != loops or not (profile["gpu_layers"] > 0 and
                                profile["gpu_layers"] == profile["total_offload_layers"]):
                            raise ValueError("unexpected runtime depth or partial offload")
                        if args.scale_from_pass is not None and (
                            profile.get("loop_scale_from_pass") != args.scale_from_pass
                            or abs(profile.get("controller_scales", {}).get("message", 1.0) - scale) > 1e-6
                        ):
                            raise ValueError("the loaded profile did not apply the requested late-pass damping")
                        if reply.get("eval_count") != 1 or len(reply.get("logprobs", [])) != 1:
                            raise ValueError("the runtime did not produce exactly one auditable token")
                        answer = reply["response"].strip()
                        row.update(status="ok", answer=answer,
                                   correct=answer == item["expected"],
                                   valid_label=len(answer) == 1 and answer in string.ascii_uppercase,
                                   token=reply["logprobs"][0],
                                   prompt_eval_ms=reply.get("prompt_eval_duration", 0)/1e6,
                                   runner_pid=profile["runner_pid"])
                    except (KeyError, OSError, RuntimeError, ValueError) as error:
                        row.update(status="error", error=str(error))
                        errors += 1
                    output.write(json.dumps({**row, "wall_ms": (time.monotonic()-started)*1000}) + "\n")
                    output.flush()
                print(f"{args.model} passes={loops} scale={scale} trials={len(dataset)}", flush=True)
                post(args.base, "/api/generate", {"model": args.model, "stream": False, "keep_alive": 0}, 30)
    summarize(args.output, args.output.with_suffix(".csv"), dataset)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
