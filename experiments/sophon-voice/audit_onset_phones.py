"""Compare an independent phone alignment on unmodified stock and trained opening audio."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from align_attack_phones import evidence
from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, write_json
from score_paired_mel import encoder

from training_suite.sophon_speech import MARKUP


def comparison(rows, key):
    pairs = [
        (r["stock"], r[key])
        for r in rows
        if not r["protected"] and r["stock"]["phones"] and r[key]["phones"]
    ]
    if not pairs:
        raise ValueError("No comparable first phones")
    a, b = ([take[j]["phones"][0] for take in pairs] for j in (0, 1))
    if any(x["symbol"] != y["symbol"] for x, y in zip(a, b, strict=True)):
        raise ValueError("Different expected speech sounds")
    change = np.array(
        [y["posterior"] - x["posterior"] for x, y in zip(a, b, strict=True)]
    )
    shifts = np.array(
        [y["peak_frame"] - x["peak_frame"] for x, y in zip(a, b, strict=True)]
    )
    eligible = np.array([x["posterior"] >= 0.5 for x in a])
    candidate = np.array([x["posterior"] >= 0.5 for x in b])
    return {
        "compared": len(pairs),
        "source_supported": int(eligible.sum()),
        "candidate_supported": int(candidate.sum()),
        "lost": int((eligible & ~candidate).sum()),
        "gained": int((~eligible & candidate).sum()),
        "same_peak": int((shifts == 0).sum()),
        "changed_over_20ms": int((np.abs(shifts) > 1).sum()),
        "median_posterior_change": float(np.median(change)),
    }


@torch.no_grad()
def run(args):
    torch.set_num_threads(2)
    panel = read_pinned(args.root / "replay/renders.json", args.renders_sha256)
    plan, spec = evidence(args.reference, args.capture_sha256)
    if spec["stride"] * 50 != spec["rate"] or panel["arms"] != [
        "stock",
        "zero",
        "level",
        "joint",
    ]:
        raise ValueError("Changed phone grid or experiment arms")
    measure = encoder(plan, spec)
    rows, cache = [], {}
    arms = ("stock", "level", "joint")
    for i, r in enumerate(panel["rows"]):
        text = " ".join(MARKUP.sub("", r["text"]).split())
        out = {"id": r["id"], "protected": r["protected"], "text": text}
        for j, k in enumerate(arms):
            take = r["arms"][k]
            path = Path(take["file"])
            if path.name != take["file"]:
                raise ValueError("Unregistered audio path")
            x = pcm16(args.root / "replay" / path, take["sha256"])
            if len(x) != r["samples"]:
                raise ValueError("Changed recording length")
            source = take["sha256"], text
            if source not in cache:
                labels, status = measure(x, text)
                cache[source] = {
                    "status": status,
                    "sha256": take["sha256"],
                    "phones": labels[0]["phones"] if labels else [],
                }
            out[k] = cache[source]
            print(
                f"{i * len(arms) + j + 1}/{len(panel['rows']) * len(arms)} {r['id']} {k}",
                flush=True,
            )
        rows.append(out)
    if not rows or len(rows) != len({r["id"] for r in rows}):
        raise ValueError("Empty or duplicate comparison")
    write_json(
        args.out,
        {
            "scope": "First word alignment on original-level full recordings. The aligner uses the reference text. Posterior and peak changes are diagnostic only. Counts include variants.",
            "renders_sha256": args.renders_sha256,
            "capture_sha256": args.capture_sha256,
            "code_sha256": digest(Path(__file__)),
            "alignments": len(cache),
            "protected": sum(r["protected"] for r in rows),
            "counts": {k: dict(Counter(r[k]["status"] for r in rows)) for k in arms},
            "comparison": {k: comparison(rows, k) for k in arms[1:]},
            "rows": rows,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("root", "reference", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--capture-sha256", required=True)
    cli.add_argument("--renders-sha256", required=True)
    run(cli.parse_args())
