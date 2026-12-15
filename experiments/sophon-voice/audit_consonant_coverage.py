"""Compare the original native speech clock with independent phone evidence by split."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import torch
from align_attack_phones import evidence
from audit_opening_breath import digest, read_pinned, words, write_json
from compare_eleven_word_boundaries import read_rows
from label_transition_context import checked_audio, index_by
from package_eleven_consonants import transition
from score_paired_mel import encoder

from training_suite.sophon_speech import MARKUP


def coverage(rows):
    aligned = [r for r in rows if r["path"] and r["path"][0]["posterior"] >= 0.5]
    valid = [r for r in rows if r["transition_weight"]]
    return {
        "total": len(rows),
        "first_phone_supported": len(aligned),
        "first_symbols": dict(Counter(r["path"][0]["symbol"] for r in aligned)),
        "eligible": len(valid),
        "eligible_symbols": dict(Counter(r["path"][0]["symbol"] for r in valid)),
    }


@torch.no_grad()
def audit(args):
    torch.set_num_threads(2)
    fit = read_pinned(args.fit, args.fit_sha256)
    plan = read_pinned(args.plan, fit["plan_sha256"])
    root = Path(plan["train"]["path"])
    native = index_by(
        read_pinned(root / "summary.json", plan["train"]["summary"])["rows"], "id"
    )
    targets = read_pinned(root.parent / "registered-word-targets.json", plan["cadence"])
    labels = read_rows(args.corpus, "consonants.jsonl", args.manifest_sha256)
    refs = {
        r["native_reference"]: r["anchors"][0]
        for r in targets["qualified"]
        if r["anchors"][0]["word_index"] == 0
    }
    groups = fit["reference_ids"]
    keys = groups["train"] + groups["validation"]
    if set(keys) != refs.keys() or len(keys) != len(refs):
        raise ValueError("Changed training or validation inventory")
    setup, spec = evidence(args.reference, args.capture_sha256)
    measure = encoder(setup, spec)
    rows = []
    stats = {"provider_initial": coverage([r for r in labels if r["index"] == 0])}
    for group, items in groups.items():
        current = []
        for k in items:
            item = native[k]
            text = " ".join(MARKUP.sub("", item["tagged_text"]).split())
            first = words(text)[0]
            if (
                first != refs[k]["word"]
                or not item["native_replay_exact"]
                or item["replay_sha256"] != item["waveform_sha256"]
            ):
                raise ValueError("Changed first word or native recording")
            audio = checked_audio(root, k + ".wav", item["waveform_sha256"])
            observed, status = measure(audio, text)
            path = observed[0]["phones"] if observed else []
            onset = dict(
                id=k,
                index=0,
                word=first,
                family=k,
                sha256=item["waveform_sha256"],
                first_phone=path[0] if path else None,
                excluded=[] if path else [status],
                speech_weight=float(bool(path)),
            )
            row = transition(audio, path, onset)
            anchor = round(24000 * refs[k]["native"]["start_s"])
            row.update(split=group, word_start=anchor, alignment=status)
            if path:
                row["phone_offset_samples"] = path[0]["sample_24k"] - anchor
            rows.append(row)
            current.append(row)
            print(f"{len(rows)}/{len(keys)} {group} {k} {status}", flush=True)
        offsets = [
            r["phone_offset_samples"]
            for r in current
            if r["path"] and r["path"][0]["posterior"] >= 0.5
        ]
        valid = [r for r in current if r["transition_weight"]]
        stats[group] = {
            **coverage(current),
            "peak_earlier_than_start": sum(s < 0 for s in offsets),
            "peak_at_or_after_60ms": sum(s >= 1440 for s in offsets),
            "whole_transition_in_60ms": sum(
                r["curve"]["start_sample_24k"] >= r["word_start"]
                and r["path"][-1]["sample_24k"] + 240 <= r["word_start"] + 1440
                for r in valid
            ),
        }
    write_json(
        args.out,
        {
            "scope": "Native first words only. Support uses a transcript-guided phone aligner. Times are emission centers. Keep the validation group separate. Provider labels are training-only.",
            "fit_sha256": args.fit_sha256,
            "capture_sha256": args.capture_sha256,
            "manifest_sha256": args.manifest_sha256,
            "code_sha256": digest(Path(__file__)),
            "summary": stats,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("plan", "fit", "reference", "corpus", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    for key in ("capture", "fit", "manifest"):
        cli.add_argument("--" + key + "-sha256", required=True)
    audit(cli.parse_args())
