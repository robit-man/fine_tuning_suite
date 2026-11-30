"""Call the original learned relation module without writing a coda residual."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from statistics import median
import sys
from threading import Lock
from time import perf_counter

from safetensors.torch import load_file
from tokenizers import Tokenizer
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parents[1])]
from data import LABELS, counterfactual, original, token_positions  # noqa: E402
from memory import RelationMemory  # noqa: E402
from native import Native  # noqa: E402
from training_suite.working_memory import Edge, TaskMemory  # noqa: E402


@dataclass(frozen=True)
class Proposal:
    edges: tuple[Edge, ...]
    start: str
    hops: int
    endpoint: str
    trajectory: tuple[str, ...]


class ReadOnlyRelationAdapter:
    """Propose a path and evidence from a prompt in the original aligned grammar."""

    def __init__(self, runtime, tokenizer, weights):
        self.runtime = runtime
        self.tokenizer = tokenizer
        self.memory = RelationMemory(2304).eval()
        self.memory.load_state_dict(load_file(str(weights), device="cpu"))
        labels = [tokenizer.encode(label, add_special_tokens=False).ids for label in LABELS]
        if any(len(tokens) != 1 for tokens in labels) or len({tokens[0] for tokens in labels}) != len(LABELS):
            raise ValueError("relation reader requires distinct single-token labels")
        self.label_ids = [tokens[0] for tokens in labels]
        self._context_lock = Lock()

    @torch.no_grad()
    def propose(self, prompt):
        encoded = self.tokenizer.encode(prompt, add_special_tokens=False)
        if len(encoded.ids) > 512:
            raise ValueError("relation reader requires one prefill batch of at most 512 tokens")
        start, hops, sources, destinations = token_positions(prompt, encoded.offsets)
        batch = {key: torch.tensor([value]) for key, value in {
            "start": start, "hop_positions": hops, "sources": sources, "destinations": destinations,
        }.items()}
        prediction = {}

        def read(hidden):
            prediction.update(self.memory(hidden, batch))
            return None

        with self._context_lock:
            self.runtime.forward(encoded.ids, self.label_ids, read)
        src = prediction["source"][0].argmax(-1).tolist()
        dst = prediction["destination"][0].argmax(-1).tolist()
        source_digest = hashlib.sha256(prompt.encode()).hexdigest()
        edges = tuple(Edge(f"row-{i+1}", LABELS[left], "next", LABELS[right],
                           f"sha256:{source_digest}#chars={encoded.offsets[a][0]}-{encoded.offsets[b][1]}")
                      for i, (left, right, a, b) in enumerate(zip(src, dst, sources, destinations, strict=True)))
        return Proposal(edges, LABELS[int(prediction["start"].argmax())], int(prediction["budget"].argmax()) + 1,
                        LABELS[int(prediction["prediction"].argmax())],
                        tuple(LABELS[i] for i in prediction["trajectory"][0].argmax(-1).tolist()))


def evaluate(adapter, output):
    cases = original(87231, 2) + counterfactual(781921, 24)
    rows = []
    memory = None
    revision = 0
    with output.open("x") as sink:
        for item in cases:
            if not item.pair_group or item.ident.endswith("-base"):
                if memory is not None:
                    memory.close()
                memory, revision = TaskMemory(), 0
            before = perf_counter()
            proposed = adapter.propose(item.prompt)
            read_ms = (perf_counter() - before) * 1000
            expected_edges = tuple((LABELS[a], LABELS[b]) for a, b in item.edges)
            edges_exact = tuple((edge.source, edge.target) for edge in proposed.edges) == expected_edges
            expected_steps = tuple(LABELS[i] for i in item.steps)
            query_exact = (proposed.start, proposed.hops) == (expected_steps[0], item.hops)
            accurate = proposed.endpoint == expected_steps[-1]
            accepted = edges_exact and query_exact
            resolved = None
            if accepted:
                # The synthetic source verifier accepts or rejects the whole
                # proposal. It never repairs a prediction using reference labels.
                revision = memory.replace(proposed.edges, expected_revision=revision)
                resolved = memory.lookup(proposed.start, ["next"] * proposed.hops)
            row = {"id": item.ident, "pair": item.pair_group, "edges_exact": edges_exact, "query_exact": query_exact,
                   "learned_endpoint_correct": accurate, "learned_trace_correct": proposed.trajectory == expected_steps,
                   "accepted": accepted, "revision": revision, "read_ms": read_ms,
                   "working_memory_correct": bool(resolved and resolved.get("endpoint") == expected_steps[-1])}
            rows.append(row)
            print(json.dumps(row), file=sink, flush=True)
    memory.close()
    groups = {key: [r for r in rows if r["pair"] == key] for key in {r["pair"] for r in rows if r["pair"]}}
    summary = {"n": len(rows), **{key: sum(r[key] for r in rows) for key in (
        "edges_exact", "query_exact", "learned_endpoint_correct", "learned_trace_correct", "accepted",
        "working_memory_correct")}, "changed_pairs": len(groups),
        "changed_pairs_both_learned_correct": sum(len(group) == 2 and all(r["learned_endpoint_correct"] for r in group)
                                                  for group in groups.values()),
        "changed_pairs_both_verified": sum(len(group) == 2 and [r["revision"] for r in group] == [1, 2]
                                           and all(r["working_memory_correct"] for r in group) for group in groups.values()),
        "median_read_ms": round(median(r["read_ms"] for r in rows), 3)}
    output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("library", "gguf", "cuda", "cpu", "tokenizer", "weights", "output", "ready"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    runtime = Native(args.library, args.gguf, args.cuda, args.cpu, 8192)
    try:
        adapter = ReadOnlyRelationAdapter(runtime, Tokenizer.from_file(str(args.tokenizer)), args.weights)
        args.ready.touch(exist_ok=False)
        evaluate(adapter, args.output)
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
