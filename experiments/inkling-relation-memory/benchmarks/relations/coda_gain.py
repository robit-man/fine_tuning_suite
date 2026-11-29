"""Calibrate the binary coda write on separate examples, then measure frozen readout."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

from safetensors.torch import load_file
from tokenizers import Tokenizer
import torch

from entity_slots import EntityReader, encode, evaluate, generate
from learned_reader import HIDDEN
from memory import RelationMemory
from native import Native


@torch.no_grad()
def choose_gain(runtime, tokenizer, ids, memory, examples, device):
    gains = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
    scores = defaultdict(int)
    rows = []
    # Calibrate only the coda write with a verified decision. Extraction and
    # composition still have to work from learned spans on the held-out split.
    for item in examples:
        prompt, _ = encode(item, tokenizer)
        code = torch.tensor(int(not item.truth), device=device)
        vector = (
            memory.write(torch.nn.functional.one_hot(code, 26).float()).cpu().numpy()
        )
        for gain in gains:
            result, _ = runtime.forward(prompt, ids, lambda hidden: gain * vector)
            correct = int(result.argmax()) == int(not item.truth)
            scores[gain] += correct
            rows.append(
                {
                    "id": item.ident,
                    "gain": gain,
                    "expected": item.truth,
                    "correct": correct,
                }
            )
    winner = max(gains, key=scores.__getitem__)
    return winner, dict(scores), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "library",
        "gguf",
        "cuda",
        "cpu",
        "tokenizer",
        "weights",
        "reader",
        "output",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    torch.set_num_threads(4)
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    binary_ids = [tokenizer.encode(t, add_special_tokens=False).ids[0] for t in "AB"]
    memory = RelationMemory(HIDDEN).to(args.device).eval()
    memory.load_state_dict(load_file(args.weights))
    reader = EntityReader().to(args.device).eval()
    reader.load_state_dict(load_file(args.reader))
    cases = generate(64051, 24, "development", max_depth=4)
    heldout = (
        generate(87011, 32, "fresh-names", max_depth=4)
        + generate(
            87012, 32, "composition-only", max_depth=4, combo=True, wording=False
        )
        + generate(72909, 48, "longer", max_depth=8)
    )
    runtime = Native(args.library, args.gguf, args.cuda, args.cpu, 8192)
    try:
        gain, results, rows = choose_gain(
            runtime, tokenizer, binary_ids, memory, cases, args.device
        )
        report = {"selected": gain, "n": len(cases), "correct_by_gain": results}
        (args.output / "calibration.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )
        (args.output / "calibration-trials.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows)
        )
        print(json.dumps(report), flush=True)
        evaluate(
            runtime,
            tokenizer,
            binary_ids,
            memory,
            reader,
            heldout,
            args.device,
            args.output / "trials.jsonl",
            gain=gain,
        )
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
