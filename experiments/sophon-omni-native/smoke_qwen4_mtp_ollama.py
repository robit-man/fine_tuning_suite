"""Compare Ollama's existing native checks with an explicitly selected draft budget."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from smoke_qwen4_ollama import LocalOllama, qualify, save


class ScopedOllama(LocalOllama):
    def __init__(self, args, draft_tokens):
        super().__init__(args.url, args.model, args.out)
        self.options = {"num_gpu": args.gpu_layers, "num_thread": args.cpu_threads,
                        "draft_num_predict": draft_tokens}

    def send(self, route, value=None):
        if route not in ("/api/chat", "/api/generate"):
            return super().send(route, value)
        value = {**value, "keep_alive": "8m", "options": {**value.get("options", {}), **self.options}}
        req = Request(self.url + route, data=json.dumps(value).encode(), headers={"Content-Type": "application/json"})
        with build_opener(ProxyHandler({})).open(req, timeout=360) as response:
            return [json.loads(line) for line in response if line.strip()] if value.get("stream") else json.load(response)


def timings(api):
    prompts = (
        "Complete the sequence with ten more integers, separated by commas: 2, 4, 6, 8,",
        "Write a numbered list of five common fruits, one per line.\n1.",
        "Translate to French: The train arrives at nine in the morning.\nFrench:",
    )
    responses = []
    for prompt in prompts:
        responses.append(api.send("/api/generate", {
            "model": api.model, "prompt": prompt, "raw": True, "stream": False,
            "options": {"num_ctx": 4096, "num_predict": 48, "temperature": 0, "seed": 1},
        }))
    if any(not row.get("done") or row.get("eval_count", 0) <= 0 or row.get("eval_duration", 0) <= 0 for row in responses):
        raise ValueError("an A/B continuation did not complete on the selected runner")
    return responses


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--url", required=True)
    cli.add_argument("--model", required=True)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--gpu-layers", required=True, type=int)
    cli.add_argument("--cpu-threads", type=int, default=12)
    cli.add_argument("--draft-tokens", type=int, choices=(0, 1, 2, 3), required=True)
    cli.add_argument("--compare-draft", action="store_true")
    args = cli.parse_args()
    if args.gpu_layers <= 0 or args.cpu_threads <= 0 or (args.compare_draft and not args.draft_tokens):
        cli.error("request positive GPU and CPU scopes with an explicit draft mode")
    args.out.mkdir(mode=0o700)
    api = ScopedOllama(args, args.draft_tokens)
    result = qualify(api)
    save(args.out / "residency.json", api.send("/api/ps"))
    if args.compare_draft:
        control = timings(ScopedOllama(args, 0))
        draft = timings(api)
        save(args.out / "continuations.json", {"off": control, "on": draft})
        result["speed_tokens_per_s"] = {
            arm: [row["eval_count"] * 1e9 / row["eval_duration"] for row in rows]
            for arm, rows in (("off", control), ("on", draft))
        }
    result.update(gpu_layers=args.gpu_layers, requested_draft_tokens=args.draft_tokens)
    save(args.out / "summary.json", result)
    if not result["qualified"]:
        raise SystemExit("one or more native completion, tool, thought, or vision checks failed")


if __name__ == "__main__":
    main()
