"""Capture request-local evidence from the frozen IQ3_XS pre-coda boundary."""

import argparse
import json
from pathlib import Path
from statistics import median
import sys

import numpy as np
from tokenizers import Tokenizer
import torch

from cases import fingerprint, inputs, make


BENCHMARKS = Path(__file__).resolve().parents[1] / "inkling-relation-memory" / "benchmarks"
sys.path[:0] = [str(BENCHMARKS / "relations"), str(BENCHMARKS)]


def frames(case):
    raw, spans = inputs(case)
    start = "<|start_header|>user<|end_header|>\n\n"
    end = "<|end_message|>\n<|start_header|>assistant<|end_header|>\n\n"
    return start + raw + end, [(a + len(start), b + len(start)) for a, b in spans]


def encodes(case, tokenizer):
    prompt, spans = frames(case)
    batch = tokenizer.encode(prompt, add_special_tokens=False)
    if len(batch.ids) > 512:
        raise ValueError(f"pilot prompt exceeds the native batch limit: {case.key}")
    positions = [[i for i, (left, right) in enumerate(batch.offsets)
                  if left < end and right > start and right > left]
                 for start, end in spans]
    if any(not indices for indices in positions):
        raise RuntimeError(f"empty event span: {case.key}")
    return batch.ids, positions


def capture(runtime, tokenizer, cases):
    all_events, contexts, labels, observations, elapsed = [], [], [], [], []
    for case in cases:
        ids, ranges = encodes(case, tokenizer)
        span_states = []
        context = []

        def read(hidden):
            tensor = hidden[0]
            # Four evenly sized regions expose event content without oracle token positions.
            for positions in ranges:
                segments = np.array_split(positions, 4)
                span_states.append(torch.stack([tensor[s.tolist()].mean(dim=0) for s in segments]))
            context.append(tensor[-1].clone())

        logits, timings = runtime.forward(ids, [ids[-1]], read)
        if not np.isfinite(logits).all():
            raise RuntimeError(f"nonfinite stock inference: {case.key}")
        train_targets = case.trace()
        if len(span_states) != len(train_targets):
            raise RuntimeError(f"incomplete activation capture: {case.key}")
        all_events.append(torch.stack(span_states))
        contexts.append(context[0])
        labels.append(torch.tensor([state for state, _ in train_targets]))
        observations.append(torch.tensor([value for _, value in train_targets]))
        elapsed.append(timings[0])
    return {
        "ids": [case.key for case in cases], "fingerprint": fingerprint(cases), "captured_ms": median(elapsed),
        "events": torch.nn.utils.rnn.pad_sequence(all_events, batch_first=True).half(),
        "context": torch.stack(contexts).half(),
        "state": torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100),
        "observation": torch.nn.utils.rnn.pad_sequence(observations, batch_first=True, padding_value=-100),
        "families": [case.family for case in cases],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("library", "gguf", "cuda", "cpu", "tokenizer", "output", "ready"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", default=("train", "development", "test"),
                        choices=("train", "development", "test", "audit"))
    parser.add_argument("--pairs", type=int, nargs="+", default=(144, 24, 48))
    args = parser.parse_args()
    if len(args.splits) != len(args.pairs) or any(count < 1 for count in args.pairs):
        parser.error("provide one positive pair count for each split")
    torch.set_num_threads(2)
    from native import Native
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    runtime = Native(args.library, args.gguf, args.cuda, args.cpu, 1024)
    try:
        items = make("train", 1)
        ids, _ = encodes(items[0], tokenizer)
        runtime.forward(ids, [ids[-1]])
        args.ready.touch(exist_ok=False)
        for split, pairs in zip(args.splits, args.pairs):
            receipt = capture(runtime, tokenizer, make(split, pairs))
            print(json.dumps({"split": split, "cases": len(receipt["ids"]),
                              "median_capture_ms": receipt["captured_ms"],
                              "fingerprint": receipt["fingerprint"]}), flush=True)
            file = args.output / f"{split}.pt"
            with file.open("xb") as stream:
                torch.save(receipt, stream)
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
