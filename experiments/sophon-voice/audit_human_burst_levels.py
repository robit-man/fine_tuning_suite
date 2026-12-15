"""Test the direction of the vowel-start contrast using separate human training scripts."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import audit_burst_levels
import label_transition_context as context
import numpy as np
import package_eleven_bursts as bursts
from audit_opening_breath import digest, read_pinned, words, write_json

METRICS = ("peak_relative_db", "profile_relative_db")


def paired_summary(rows):
    # Use the same paired summary as for synthetic references, with the human side as reference.
    stats = audit_burst_levels.summarize([{**r, "provider": r["human"]} for r in rows])
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["family"]].append([r["native"][k] - r["human"][k] for k in METRICS])
    medians = {k: np.median(v, axis=0).tolist() for k, v in grouped.items()}
    both = sum(min(v) > 0 for v in medians.values())
    return {**stats, "by_family": medians, "both_higher": both, "both_majority": both > len(medians) / 2}


def run(args):
    root = args.context
    parent = read_pinned(root / "labels.json", args.labels_sha256)
    if parent["code_sha256"] != digest(Path(context.__file__)):
        raise ValueError("Changed word admission code")
    spec = read_pinned(root / "plan.json", parent["plan_sha256"])
    inputs = read_pinned(root / "inputs.json", spec["inputs_sha256"])

    def load(name):
        source = inputs[name]
        return read_pinned(Path(source["path"]), source["sha256"])

    plan = load("plan")["references"]
    ctc = {k: context.index_by(load(k + "_ctc")["rows"], "parent") for k in ("native", "human")}
    asr = {
        "native": context.index_by([r for r in load("native_whisper")["rows"] if r["role"] == "ordinary"], "id"),
        "human": context.index_by(load("human_whisper")["rows"], "parent"),
    }
    cache, seen, results, missing = {}, set(), [], []
    for n, row in enumerate(parent["human"], 1):
        family = row["family"]
        text = plan[family]["text"]
        i = row["position"]
        key = (row["pair"], i)
        allowed = {
            v[side]
            for v in plan[family]["contrast_rows"]
            if v["split"] == "train"
            for side in ("neutral", "directed")
        }
        if (
            key in seen
            or not 0 < i < len(words(text))
            or words(text)[i] != row["word"]
            or row["pair"] not in allowed
        ):
            raise ValueError("Invalid human training pair")
        seen.add(key)
        result = {
            "family": family,
            "index": i,
            "word": row["word"],
            "pair": row["pair"],
            "initial": row["context"]["initial"],
        }
        for role, take in (("human", row["pair"]), ("native", family)):
            if (role, take) not in cache:
                entry = ctc[role][take]
                spans = context.admitted(text, entry, asr[role][take])
                audio, _ = context.from_clock(inputs, role, entry)
                cache[role, take] = audio, bursts.high_power(audio), spans
            audio, features, spans = cache[role, take]
            event, issue = bursts.locate(features, spans[i])
            if issue:
                missing.append({**result, "role": role, "reason": issue})
                break
            result[role] = audit_burst_levels.level(audio, event, spans[i])
        else:
            results.append(result)
        if n % 50 == 0 or n == len(parent["human"]):
            print(f"{n}/{len(parent['human'])}", flush=True)
    vowels = [r for r in results if r["initial"] == "vowel"]
    write_json(
        args.out,
        {
            "code_sha256": digest(Path(__file__)),
            "labels_sha256": args.labels_sha256,
            "dependencies": {m.__name__: digest(Path(m.__file__)) for m in (context, bursts, audit_burst_levels)},
            "scope": "Training pairs only. Dictionary initials are proxies. Family medians ordered as peak and profile. A positive result for both in a majority of vowel-bearing families supports further diagnostics.",
            "recordings": parent["recordings"],
            "all": paired_summary(results),
            "vowels": paired_summary(vowels),
            "missing": missing,
            "observations": results,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--context", type=Path, required=True)
    cli.add_argument("--labels-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
