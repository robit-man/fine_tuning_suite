#!/usr/bin/env python3
"""Measure the trained relation memory inside the actual pinned GGUF coda."""
from __future__ import annotations

import argparse
import ctypes as C
import json
from pathlib import Path
import statistics
import time

import numpy as np
import torch
from tokenizers import Tokenizer

from data import LABELS, splits, token_positions
from memory import RelationMemory

Callback = C.CFUNCTYPE(C.c_int, C.POINTER(C.c_float), C.c_int, C.c_int, C.POINTER(C.c_float))


class Native:
    def __init__(self, library, model, backend, cpu, context):
        self.lib = C.CDLL(str(library))
        self.lib.inkling_relation_load.argtypes = [C.c_char_p, C.c_char_p, C.c_char_p, C.c_int, C.c_char_p, C.c_int]
        self.lib.inkling_relation_load.restype = C.c_void_p
        self.lib.inkling_relation_run.argtypes = [
            C.c_void_p, C.POINTER(C.c_int32), C.c_int, C.POINTER(C.c_int32), C.c_int, Callback,
            C.POINTER(C.c_float), C.POINTER(C.c_double), C.c_char_p, C.c_int,
        ]
        self.lib.inkling_relation_run.restype = C.c_int
        self.lib.inkling_relation_free.argtypes = [C.c_void_p]
        self.lib.inkling_relation_free.restype = None
        error = C.create_string_buffer(1024)
        self.handle = self.lib.inkling_relation_load(
            bytes(model), bytes(cpu), bytes(backend), context, error, len(error))
        if not self.handle:
            raise RuntimeError(error.value.decode())

    def close(self):
        self.lib.inkling_relation_free(self.handle)
        self.handle = None

    def forward(self, ids, label_ids, function=None):
        status = {}
        err = C.create_string_buffer(1024)
        logits = (C.c_float * len(label_ids))()
        timing = (C.c_double * 2)()

        def capture(source, count, width, delta):
            try:
                hidden = np.ctypeslib.as_array(source, shape=(count * width,)).reshape(1, count, width)
                values = function(torch.from_numpy(hidden))
                if values is None:
                    return 0
                np.copyto(np.ctypeslib.as_array(delta, shape=(width,)), values)
                return 1
            except Exception as error:
                status["exception"] = error
                return -1

        cb = Callback(capture) if function is not None else Callback()
        result = self.lib.inkling_relation_run(
            self.handle, (C.c_int32 * len(ids))(*ids), len(ids),
            (C.c_int32 * len(label_ids))(*label_ids), len(label_ids),
            cb, logits, timing, err, len(err))
        if result:
            raise RuntimeError(err.value.decode()) from status.get("exception")
        return np.array(logits, dtype=np.float32), list(timing)


def prepare(item, tokenizer):
    encoded = tokenizer.encode(item.prompt, add_special_tokens=False)
    start, hops, source, destination = token_positions(item.prompt, encoded.offsets)
    return encoded.ids, {key: torch.tensor(value) for key, value in {
        "sources": [source], "destinations": [destination], "start": [start], "hop_positions": [hops],
    }.items()}


def evaluate(runtime, tokenizer, output, files, seeds, limit, selected_splits):
    datasets = splits(12, seeds, test_only=True)
    if selected_splits:
        datasets = {name: datasets[name] for name in selected_splits}
    labels = [tokenizer.encode(letter, add_special_tokens=False).ids for letter in LABELS]
    if any(len(ids) != 1 for ids in labels) or len({ids[0] for ids in labels}) != len(LABELS):
        raise RuntimeError("native evaluation requires 26 distinct single-token labels")
    label_ids = [ids[0] for ids in labels]
    first, _ = prepare(next(iter(datasets.values()))[0], tokenizer)
    initial, _ = runtime.forward(first, label_ids)
    dry, _ = runtime.forward(first, label_ids, lambda hidden: None)
    zero, _ = runtime.forward(first, label_ids, lambda hidden: np.zeros(hidden.shape[-1], np.float32))
    if not np.isfinite(initial).all() or not np.allclose(initial, dry, rtol=1e-5, atol=1e-4) or not np.allclose(initial, zero, rtol=1e-5, atol=1e-4):
        raise RuntimeError("boundary reads or zero-write perturbed the normal Inkling output")
    # An intervention must reach the coda and its existing vocabulary head.
    generator = np.random.default_rng(8719)
    modified, _ = runtime.forward(first, label_ids,
                                  lambda hidden: generator.normal(0, 4, hidden.shape[-1]).astype(np.float32))
    if np.max(np.abs(initial - modified)) < 1e-3:
        raise RuntimeError("the native coda ignored a strong pre-coda intervention")
    print(json.dumps({"native_zero_write_max_delta": np.max(np.abs(initial - zero)).item(),
                      "native_intervention_max_delta": np.max(np.abs(initial - modified)).item()}), flush=True)
    arms = {"stock": None}
    for name, path in files:
        memory = RelationMemory(2304)
        if Path(path).suffix == ".safetensors":
            from safetensors.torch import load_file
            state = load_file(path, device="cpu")
        else:
            state = torch.load(path, weights_only=True, map_location="cpu")
        memory.load_state_dict(state)
        memory.eval()
        arms[name] = memory
    settings = [(arm, mode, memory) for arm, memory in arms.items()
                for mode in (("serial", "jump") if arm == "memory" else ("serial",))]
    with output.open("x", encoding="utf-8") as stream, torch.no_grad():
        for split, items in datasets.items():
            if limit:
                items = items[:limit]
            for index, item in enumerate(items):
                ids, batch = prepare(item, tokenizer)
                start = index % len(settings)
                for arm, mode, memory in settings[start:] + settings[:start]:
                    timing = {}

                    def reader(hidden):
                        before = time.perf_counter()
                        result = memory(hidden, batch, mode)
                        timing["memory_answer"] = int(result["prediction"].argmax())
                        timing["budget"] = int(result["budget"].argmax()) + 1
                        timing["memory_ms"] = (time.perf_counter() - before) * 1000
                        return result["residual"].reshape(-1).numpy()

                    before = time.perf_counter()
                    logits, (forward_ms, addon_ms) = runtime.forward(ids, label_ids, reader if memory is not None else None)
                    latency = (time.perf_counter() - before) * 1000
                    chosen = int(logits.argmax())
                    row = {"arm": arm, "mode": mode, "split": split, "id": item.ident,
                           "hops": item.hops, "pair": item.pair_group, "answer": chosen, "expected": item.answer,
                           "correct": chosen == item.answer, "ms": latency, "forward_ms": forward_ms,
                           "addon_ms": addon_ms, **timing}
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
            print(json.dumps({"split": split, "cases": len(items)}), flush=True)


def summarize(path):
    groups = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        key = f'{row["arm"]}/{row["mode"]}/{row["split"]}'
        groups.setdefault(key, []).append(row)
    output = {}
    for key, rows in groups.items():
        long = [row for row in rows if row["hops"] >= 8]
        paired = {}
        for row in rows:
            if row["pair"]:
                paired.setdefault(row["pair"], []).append(row)
        times = sorted(row["ms"] for row in rows)
        output[key] = {"n": len(rows), "correct": sum(row["correct"] for row in rows),
                       "long_n": len(long), "long_correct": sum(row["correct"] for row in long),
                       "both_counterfactuals_correct": sum(len(pair) == 2 and all(row["correct"] for row in pair)
                                                           for pair in paired.values()),
                       "median_ms": statistics.median(times), "p95_ms": times[int((len(times) - 1) * 0.95)],
                       "addon_median_ms": statistics.median(row["addon_ms"] for row in rows),
                       "compute_median_ms": statistics.median(row.get("memory_ms", 0) for row in rows),
                       "hop_accuracy": {hop: [sum(row["correct"] for row in rows if row["hops"] == hop),
                                              sum(row["hops"] == hop for row in rows)] for hop in range(1, 13)}}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--cuda", type=Path, required=True)
    parser.add_argument("--cpu", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--head", action="append", default=[], nargs=2, metavar=("ARM", "WEIGHTS"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--holdouts", type=int, nargs="+", default=(1843, 2687, 4793))
    parser.add_argument("--split", action="append", help="Limit the run to a named split")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    torch.set_num_threads(4)
    runtime = Native(args.library, args.gguf, args.cuda, args.cpu, args.context)
    try:
        evaluate(runtime, Tokenizer.from_file(str(args.tokenizer)), args.output, args.head,
                 args.holdouts, args.limit, args.split)
    finally:
        runtime.close()
    args.output.with_suffix(".summary.json").write_text(json.dumps(summarize(args.output), indent=2) + "\n")


if __name__ == "__main__":
    main()
