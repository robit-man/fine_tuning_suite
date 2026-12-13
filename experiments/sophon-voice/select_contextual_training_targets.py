"""Admit complete training pairs from measured native pronunciation targets."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from score_contextual_shared_eval import pinned


CLOCKS = ("ctc", "whisper")


def target_checks(row, stock):
    return {
        "expected_pronunciation": row["consensus"] == "target",
        "exact_local_words": all(row["lexical"][clock]["exact_local_words"] for clock in CLOCKS),
        "retained_words": all(row["lexical"][clock]["word_edits"] <= stock["lexical"][clock]["word_edits"]
                              for clock in CLOCKS),
    }


def select(args):
    work = args.measurement.resolve()
    replay = read_pinned(args.replay, args.replay_sha256)
    render_path = work / "render" / "manifest.json"
    render = pinned(render_path, work / "results.sha256")
    comparison_path = work / "comparison.json"
    comparison = read_pinned(comparison_path, args.comparison_sha256)
    capture = work / "catalog" / "acoustic-capture.sha256"
    catalog = pinned(capture.parent / "registration.json", capture)
    recordings = replay["planned_recordings"]
    if (not recordings or len(set(recordings)) != len(recordings)
            or render["conditioning_control"] != "word-codes"
            or "word-codes" not in replay["conditions"] or replay.get("preserve_edge_codes", 0) != 0
            or render["control_manifest_sha256"] != args.replay_sha256
            or render["fit_summary_sha256"] != comparison["fit_sha256"]
            or catalog["render_manifest_sha256"] != digest(render_path)
            or comparison["recognition_sha256"] != digest(capture)
            or any([row["id"] for row in source["rows"]] != recordings for source in (replay, render))):
        raise ValueError("Training target sources must be the same measured, original-clock code-only render")

    scored = {row["id"]: row for row in comparison["records"]}
    waveforms = {row["case"]: row for row in catalog["cases"]}
    expected = {f"{key}-{arm}" for key in recordings for arm in ("stock", "word-local")}
    if (scored.keys() != expected or waveforms.keys() != expected
            or len(comparison["records"]) != len(expected) or len(catalog["cases"]) != len(expected)):
        raise ValueError("Target admission requires both measured arms for every training case")

    decisions = {}
    for original, measured in zip(replay["rows"], render["rows"], strict=True):
        key = original["id"]
        stock = scored[f"{key}-stock"]
        selected = None
        verdicts = {}
        for name, arm in (("stock", "stock"), ("word-codes", "word-local")):
            score = scored[f"{key}-{arm}"]
            catalog_row = waveforms[score["id"]]
            audio = measured["arms"][arm]
            if (score["anchor_case"] != key or score["arm"] != arm or catalog_row["anchor_case"] != key
                    or audio["sha256"] != original["arms"][name]["sha256"]
                    or audio["sha256"] != catalog_row["sha256"]
                    or audio["samples"] != original["arms"][name]["samples"]):
                raise ValueError(f"Training PCM and recognition evidence disagree for {key}/{name}")
            verdicts[name] = target_checks(score, stock)
            if selected is None and all(verdicts[name].values()):
                selected = {"arm": name, "waveform_sha256": audio["sha256"], "samples": audio["samples"]}
        decisions[key] = {"id": key, "selected": selected, "verdicts": verdicts}

    pairs = [pair for pair in comparison["pair_results"] if pair["arm"] == "stock"]
    covered = [case for pair in pairs for case in pair["cases"]]
    if (any(len(pair["cases"]) != 2 for pair in pairs) or len(covered) != len(recordings)
            or set(covered) != {f"{key}-stock" for key in recordings}):
        raise ValueError("The target comparison does not preserve the complete registered training pairs")
    pair_decisions = []
    admitted = set()
    for pair in pairs:
        keys = [scored[case]["anchor_case"] for case in pair["cases"]]
        usable = all(decisions[key]["selected"] for key in keys)
        if usable:
            admitted.update(keys)
        pair_decisions.append({"ids": keys, "admitted": usable})
    rows = [{"id": key, **decisions[key]["selected"]} for key in recordings if key in admitted]
    write_json(args.out, {
        "scope": "Training-only target admission. Every retained pair has both pronunciation roles. No model evaluation.",
        "replay_sha256": args.replay_sha256, "comparison_sha256": args.comparison_sha256,
        "planned_recordings": recordings, "pairs": pair_decisions, "decisions": list(decisions.values()),
        "counts": {"planned_pairs": len(pairs), "admitted_pairs": len(rows) // 2,
                   "by_arm": dict(Counter(row["arm"] for row in rows))},
        "rows": rows,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("measurement", "replay", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("replay-sha256", "comparison-sha256"):
        cli.add_argument(f"--{name}", required=True)
    select(cli.parse_args())
