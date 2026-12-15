"""Compare localized high-frequency bursts on training-only, independently timed speech pairs."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
import package_eleven_bursts as bursts
from audit_opening_breath import digest, write_json
from compare_eleven_word_boundaries import read_rows
from label_transition_context import checked_audio


def summarize(rows):
    if not rows:
        raise ValueError("No timed comparisons")
    result = {
        "observations": len(rows),
        "positions": len({(r["family"], r["index"]) for r in rows}),
        "families": len({r["family"] for r in rows}),
    }
    for metric in ("fraction_5ms", "isolation_db", "peak_dbfs"):
        groups = defaultdict(list)
        for row in rows:
            a, b = (row[k][metric] for k in ("provider", "native"))
            groups[row["family"]].append((a, b, b - a))
        medians = np.array([np.median(v, axis=0) for v in groups.values()])
        result[metric] = {
            "provider_native_paired_delta": np.median(medians, axis=0).tolist(),
            "native_higher_families": int((medians[:, 2] > 0).sum()),
        }
    return result


def run(args):
    def read(name):
        rows = read_rows(args.corpus, name + ".jsonl", args.manifest_sha256)
        table = {(r["id"], r["index"]): r for r in rows}
        if len(table) != len(rows):
            raise ValueError("Duplicate training word")
        return table

    labels, words, context = read("bursts"), read("words"), read("transitions")
    if words.keys() != labels.keys():
        raise ValueError("Incomplete burst labels")
    pairs = read_rows(args.paired, "paired.jsonl", args.paired_manifest_sha256)
    if len({p["id"] for p in pairs}) != len(pairs):
        raise ValueError("Duplicate pair")
    rows, missing = [], []
    for i, pair in enumerate(pairs, 1):
        provider, native = pair["provider"], pair["native"]
        if pair["split"] != "train" or provider["split"] != "train" or not provider["synthetic"]:
            raise ValueError("Training pairs only")
        features = bursts.high_power(checked_audio(args.paired, native["file"], native["sha256"]))
        for j, item in enumerate(pair["words"]):
            key = (provider["id"], j)
            word = words[key]
            label = labels[key]
            if (
                item["index"] != j
                or item["word"] != word["word"]
                or label["word"] != word["word"]
                or label["sha256"] != provider["sha256"]
                or label["family"] != pair["family"]
                or item["provider_span"] != word["alignment"]
            ):
                raise ValueError("Training pairs do not match corpus")
            if not item["lexical_eligible"]:
                continue
            if (
                not native["lexical_exact_both"]
                or not provider["lexical_exact_both"]
                or word["training_weight"] <= 0
            ):
                raise ValueError("Ineligible paired word")
            event, issue = bursts.locate(features, item["native_span"])
            row = {
                "pair": pair["id"],
                "family": pair["family"],
                "word": word["word"],
                "index": j,
                "initial": context[key]["context"]["initial"],
            }
            if not event or not label["burst_weight"]:
                missing.append({**row, "provider": label["missing"], "native": issue})
                continue
            rows.append({**row, "provider": label["event"], "native": event})
        print(f"{i}/{len(pairs)} {pair['id']}", flush=True)
    internal = [r for r in rows if r["index"]]
    write_json(
        args.out,
        {
            "code_sha256": digest(Path(__file__)),
            "labels_code_sha256": digest(Path(bursts.__file__)),
            "manifest_sha256": args.manifest_sha256,
            "paired_manifest_sha256": args.paired_manifest_sha256,
            "scope": "Training only. Median by script family then across families. Each source uses its own CTC interval. Native and provider PCM retain their original levels. Initial sound categories come from a dictionary.",
            "takes": len(pairs),
            "first": summarize([r for r in rows if not r["index"]]),
            "internal": summarize(internal),
            "internal_by_initial": {
                k: summarize([r for r in internal if r["initial"] == k])
                for k in sorted({r["initial"] for r in internal})
            },
            "missing": missing,
            "observations": rows,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for k in ("corpus", "paired", "out"):
        cli.add_argument("--" + k, type=Path, required=True)
    cli.add_argument("--manifest-sha256", required=True)
    cli.add_argument("--paired-manifest-sha256", required=True)
    run(cli.parse_args())
