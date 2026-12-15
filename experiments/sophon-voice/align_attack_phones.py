"""Align independent phone peaks by full-script CTC paths, without using word times."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import align_native_pause_phones as ctc
import capture_attack_phones as capture
import numpy as np
from audit_opening_breath import digest, read_pinned, words, write_json
from label_transition_context import PHONE_CLASS
from safetensors.numpy import load_file


def align(tokens, post, dictionary, spec):
    vocab = spec["vocabulary"]
    if (
        post.ndim != 2
        or post.shape[1] != len(vocab)
        or not np.isfinite(post).all()
        or (post < 0).any()
        or not np.allclose(post.sum(axis=1), 1.0, rtol=1e-5)
    ):
        raise ValueError("Invalid phone probabilities")
    pronunciations = [dictionary.get(token) for token in tokens]
    if not tokens or not all(pronunciations):
        return [], "unmapped"
    sequence = sum(pronunciations, ())
    indices = {p: [vocab[v] for v in ctc.ALIASES.get(p, "").split() if v in vocab] for p in set(sequence)}
    if not all(indices.values()):
        return [], "inventory"
    lattice = np.column_stack([post[:, indices[p]].sum(axis=1) for p in sequence])
    path = ctc.best_phone_path(post[:, vocab["<pad>"]], lattice, sequence)
    if path is None:
        return [], "unreachable"
    frames = (np.arange(len(post)) * spec["stride"] + (spec["field"] - 1) / 2) / spec["rate"]
    spans = []
    j = 0
    for i, (word, phones) in enumerate(zip(tokens, pronunciations, strict=True)):
        entries = []
        for symbol in phones:
            candidates = np.flatnonzero(path == 2 * j + 1)
            if not len(candidates):
                return [], "incomplete"
            peak = int(candidates[lattice[candidates, j].argmax()])
            entries.append(
                {
                    "symbol": symbol,
                    "category": PHONE_CLASS[symbol],
                    "peak_frame": peak,
                    "sample_24k": round(float(frames[peak]) * 24000),
                    "posterior": float(lattice[peak, j]),
                    "frames": len(candidates),
                }
            )
            j += 1
        spans.append({"word": word, "index": i, "phones": entries})
    return spans, "aligned"


def evidence(root, sha):
    spec = read_pinned(root / "capture/summary.json", sha)
    plan = read_pinned(root / "plan.json", spec["plan_sha256"])
    if (
        spec["code_sha256"] != digest(Path(capture.__file__))
        or spec["counts"] != plan["scripts"]
        or spec["device"] != "cpu"
    ):
        raise ValueError("Changed training capture")
    items = capture.inventory(plan)
    for item, row in zip(items, spec["rows"], strict=True):
        if any(row[k] != v for k, v in item.items()):
            raise ValueError("Training membership changed")
    return plan, spec


def run(args):
    plan, spec = evidence(args.root, args.capture_sha256)
    path = Path(plan["dictionary"])
    if digest(path) != plan["dictionary_sha256"]:
        raise ValueError("Changed pronunciation dictionary")
    dictionary = ctc.pronunciation_dictionary(path)
    data = []
    for i, row in enumerate(spec["rows"], 1):
        file = args.root / "capture" / (row["sha256"] + ".safetensors")
        if digest(file) != row["posterior_sha256"]:
            raise ValueError("Changed phone file")
        post = load_file(file)["posterior"]
        if len(post) != row["frames"]:
            raise ValueError("Changed frame count")
        tokens = words(row["text"])
        spans, status = align(tokens, post, dictionary, spec)
        data.append(
            {
                "key": row["key"],
                "role": row["role"],
                "sha256": row["sha256"],
                "status": status,
                "words": spans,
                "tokens": len(tokens),
                "unmapped": [t for t in tokens if t not in dictionary],
            }
        )
        if i % 25 == 0:
            print(f"{i}/{len(spec['rows'])}", flush=True)
    summary = {}
    for role in spec["counts"]:
        group = [x for x in data if x["role"] == role]
        initial = [w["phones"][0]["posterior"] for x in group for w in x["words"]]
        summary[role] = {
            "status": dict(Counter(x["status"] for x in group)),
            "total": sum(x["tokens"] for x in group),
            "aligned": len(initial),
            "supported": sum(v >= plan["minimum_posterior"] for v in initial),
        }
    write_json(
        args.out,
        {
            "code_sha256": digest(Path(__file__)),
            "alignment_code_sha256": digest(Path(ctc.__file__)),
            "capture_sha256": args.capture_sha256,
            "summary": summary,
            "rows": data,
            "scope": "Training data. Full transcript and first dictionary pronunciation constrain the path. Peak emissions are model observations on the encoder stride, not physical phone boundaries.",
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--capture-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
