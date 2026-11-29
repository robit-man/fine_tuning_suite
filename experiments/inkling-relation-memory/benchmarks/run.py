#!/usr/bin/env python3
"""Run exact-answer controls against the native Ollama chat API."""
from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import re
import time
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from gpu_meter import GPUTrial

ROOT = Path(__file__).resolve().parent


def post(base, route, data, timeout):
    request = Request(base + route, json.dumps(data).encode(), {"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as error:
        raise RuntimeError(f"HTTP {error.code}: {error.read(2000).decode(errors='replace')}") from error


def normalized_answer(text):
    return re.sub(r"^[\s`*]+|[\s`*.]+$", "", text).casefold()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", default="http://127.0.0.1:11469")
    parser.add_argument("--group", choices=("comparison", "production", "control"), default="comparison")
    parser.add_argument("--model", action="append", help="Override the matrix with an exact model tag; repeatable")
    parser.add_argument("--loops", type=int, nargs="+")
    parser.add_argument("--think", choices=("off", "low", "medium", "high"), nargs="+", default=["low"])
    parser.add_argument("--suite", type=Path, default=ROOT / "suites/diagnostic.json")
    parser.add_argument("--ctx", type=int, default=8192)
    parser.add_argument("--max-output", type=int, default=256)
    parser.add_argument("--matched-layer-budget", action="store_true")
    parser.add_argument("--load-only", action="store_true")
    parser.add_argument("--adaptive-bounds", type=int, nargs=2, metavar=("MIN", "MAX"))
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--meter-gpu", help="Sample board power and resident VRAM on this exact NVIDIA UUID")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.adaptive_bounds and (args.load_only or args.meter_gpu):
        parser.error("adaptive trials require generation and use a potentially different runner for each task")
    args.base = args.base.rstrip("/")
    matrix = json.loads((ROOT / "configurations/matrix.json").read_text())[args.group]
    if args.model:
        matrix = {model: matrix.get(model, [3]) for model in args.model}
    suite = json.loads(args.suite.read_text()) if not args.load_only else []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    failures = 0
    with args.output.open("x", encoding="utf-8") as output:
        def write(row):
            nonlocal failures
            failures += row["status"] == "error"
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
        for model, model_depths in matrix.items():
            for loops in args.loops or model_depths:
                ident = {"group": args.group, "model": model, "requested_loops": loops,
                         "num_ctx": args.ctx}
                options = {"num_ctx": args.ctx, "num_loops": loops, "temperature": 0,
                           "seed": 42, "num_batch": 128, "loop_profile": True,
                           "loop_experimental": True}
                try:
                    warm = post(args.base, "/api/generate", {"model": model, "stream": False,
                                "keep_alive": "10m", "options": options}, args.timeout)
                    profile = warm["recurrence"]
                    if profile["effective_loops"] != loops or not (profile["gpu_layers"] > 0 and
                            profile["gpu_layers"] == profile["total_offload_layers"]):
                        raise ValueError("requested recurrence and full GPU residency were not verified")
                except (KeyError, OSError, RuntimeError, ValueError) as error:
                    write({**ident, "task": "allocation", "status": "error", "error": str(error)})
                    continue
                if args.load_only:
                    write({**ident, "task": "allocation", "status": "ok", "recurrence": profile})
                for thinking in args.think:
                    for item in suite:
                        # This matches the maximum decode-layer budget. Prefill work
                        # is measured separately because its share is prompt-dependent.
                        budget = args.max_output
                        expected_loops = loops
                        request_options = options
                        if args.adaptive_bounds:
                            minimum, maximum = args.adaptive_bounds
                            size = len(item["prompt"].encode())
                            expected_loops = minimum if size <= 256 else maximum if size >= 2048 else loops
                            request_options = {**options, "adaptive_loops": True,
                                               "min_loops": minimum, "max_loops": maximum}
                        step_layers = (profile["effective_layers"] - profile["physical_layers"]) // max(1, loops - 1)
                        expected_layers = profile["physical_layers"] + (expected_loops - 1) * step_layers
                        if args.matched_layer_budget:
                            budget = max(1, (budget * 48) // expected_layers)
                        before = time.monotonic()
                        row = {**ident, "task": item["id"], "category": item["category"],
                               "think": thinking, "max_output": budget,
                               "policy": "adaptive" if args.adaptive_bounds else "fixed",
                               "budget": "matched-decode-layer-budget" if args.matched_layer_budget else "fixed-output"}
                        try:
                            meter = GPUTrial(args.meter_gpu, profile["runner_pid"]) if args.meter_gpu else None
                            with meter if meter is not None else nullcontext():
                                reply = post(args.base, "/api/chat", {"model": model, "stream": False,
                                             "keep_alive": "10m", "think": False if thinking == "off" else thinking,
                                             "options": {**request_options, "num_predict": budget},
                                             "messages": [{"role": "user", "content": item["prompt"]}]}, args.timeout)
                            if meter is not None:
                                row["gpu_meter"] = meter.result()
                            response = reply["message"]
                            telemetry = reply["recurrence"]
                            if telemetry["effective_loops"] != expected_loops or not telemetry["observed_forward_passes"]:
                                raise ValueError("a matching native forward pass did not complete")
                            text = response["content"]
                            row.update(status="ok", answer=text, expected=item["expected"],
                                       correct=normalized_answer(text) == normalized_answer(item["expected"]),
                                       reasoning_characters=len(response.get("thinking") or ""),
                                       reason=reply.get("done_reason"), recurrence=telemetry)
                        except (KeyError, OSError, RuntimeError, ValueError) as error:
                            row.update(status="error", error=str(error))
                        write({**row, "wall_seconds": round(time.monotonic() - before, 4)})
                try:
                    post(args.base, "/api/generate", {"model": model, "keep_alive": 0, "stream": False}, 30)
                except (OSError, RuntimeError):
                    pass
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
