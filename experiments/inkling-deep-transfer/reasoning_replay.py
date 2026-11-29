"""Collect stock reasoning only from verified training problems."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import sys

from corpus import simple_python, verifies

BENCH = Path(__file__).resolve().parents[1] / "inkling-evidence-state"
sys.path.insert(0, str(BENCH))
from inference import Chat  # noqa: E402


def code_from(text):
    fenced = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL)
    return (fenced.group(1) if fenced else text).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("apps", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:11476")
    parser.add_argument("--limit", type=int, default=112)
    args = parser.parse_args()
    samples = [row for row in map(json.loads, args.train.read_text().splitlines()) if row["kind"] == "code"]
    random.Random(981217).shuffle(samples)
    samples = samples[:args.limit]
    ids = {int(row["id"].removeprefix("apps-")) for row in samples}
    with args.apps.open() as raw:
        tests = {row["id"]: json.loads(row["input_output"]) for row in map(json.loads, raw) if row["id"] in ids}
    chat = Chat("robit/inkling-2-mini:iq3-xs", args.url, 1024, "low", 160)
    done = set()
    if args.output.exists() and args.output.stat().st_size:
        with args.output.open() as previous:
            manifest = json.loads(previous.readline())["manifest"]
            if manifest["train_sha256"] != hashlib.sha256(args.train.read_bytes()).hexdigest():
                raise ValueError("resume would mix corpus identities")
            done.update(row["id"] for row in map(json.loads, previous))
    with args.output.open("a") as out:
        if out.tell() == 0:
            manifest = {"train_sha256": hashlib.sha256(args.train.read_bytes()).hexdigest(),
                        "seed": 981217, "model_sha256": chat.digest(), "sample": [c["id"] for c in samples]}
            print(json.dumps({"manifest": manifest}), file=out, flush=True)
        for row in samples:
            if row["id"] in done:
                continue
            response = chat.ask(row["messages"][0]["content"], include_thinking=True)
            program = code_from(response["content"])
            ident = int(row["id"].removeprefix("apps-"))
            verified = bool(program and simple_python(program) and verifies(program, tests[ident]))
            reasoning = response.get("thinking", "")
            accepted = bool(verified and reasoning.strip())
            result = {"id": row["id"], "verified": verified, "accepted": accepted,
                      "generated_tokens": response["generated_tokens"], "http": response["http"],
                      "reasoning_chars": len(reasoning)}
            if accepted:
                result["completion"] = {"role": "assistant", "content": program, "reasoning_content": reasoning}
            print(json.dumps(result), file=out, flush=True)
            print(json.dumps({key: value for key, value in result.items() if key != "completion"}), flush=True)


if __name__ == "__main__":
    main()
