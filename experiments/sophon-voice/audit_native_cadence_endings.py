"""Attribute free-generation ending changes to native cursor and audio traces."""

from argparse import ArgumentParser
from collections import Counter
import json
from pathlib import Path
from statistics import median

from audit_opening_breath import digest, read_pinned, words, write_json
from prepare_talker_word_alignment import anchors_on_reference
from probe_native_cadence import RATE


def captures(manifest, directory, arm):
    source = read_pinned(directory / arm / "summary.json", manifest["capture_receipts"][arm]["summary_sha256"])
    data = {row["id"]: row for row in source["rows"]}
    if data.keys() != manifest["cases"].keys() or not all(row["native_replay_exact"] for row in data.values()):
        raise ValueError("Ending comparison must include the same exact native speech panel")
    return data


def compare_case(reference, original, candidate, recognized):
    if original["text_alignment"]["token_ids"] != candidate["text_alignment"]["token_ids"]:
        raise ValueError("Ending evidence changed the original compiled prompt")
    cursors = [row["text_alignment"]["pre_step_cursors"] for row in (original, candidate)]
    first = next((i for i, (before, after) in enumerate(zip(*cursors)) if before != after), None)
    if first is None and len(cursors[0]) != len(cursors[1]):
        first = min(map(len, cursors))
    terminal = len(original["text_alignment"]["token_ids"]) - 1
    seconds, tails = [], []
    lexical = words(reference["text"])
    for row, clock in zip((original, candidate), recognized, strict=True):
        if row["waveform_sha256"] != clock["hash"]:
            raise ValueError("CTC does not refer to the original native waveform")
        span = anchors_on_reference(lexical, clock).get(len(lexical) - 1)
        duration = row["replay_samples"] / RATE
        seconds.append(duration)
        tails.append(duration - span["end_s"] if span is not None else None)
    changed = original["waveform_sha256"] != candidate["waveform_sha256"]
    different_latent = original["latent_sha256"] != candidate["latent_sha256"]
    different_schedule = any(original[field] != candidate[field]
                             for field in ("native_adapter_plans", "native_decoder_batches"))
    source = ("advance_trace" if first is not None else "latent" if different_latent else
              "decoder_schedule" if changed and different_schedule else "unattributed" if changed else "byte_exact")
    return {"mode": source, "first_difference_frame": first,
            "stock_preterminal_frames": cursors[0].count(terminal - 1),
            "candidate_preterminal_frames": cursors[1].count(terminal - 1),
            "duration_delta_s": seconds[1] - seconds[0],
            "tail_delta_s": tails[1] - tails[0] if None not in tails else None}


def run(args):
    manifest = read_pinned(args.renders, args.renders_sha256)
    ctc_file = args.ctc / "ctc/summary.json"
    clock = read_pinned(ctc_file, args.ctc_sha256)
    mapping_file = args.ctc / "mapping.json"
    mapping = json.loads(mapping_file.read_bytes())
    ctc_inputs = args.ctc / "ctc-input.json"
    if clock["input_sha256"] != digest(ctc_inputs) or mapping.keys() != manifest["cases"].keys():
        raise ValueError("Ending comparison requires the matching independent alignment inventory")
    ctc_rows = {row["parent"]: row for row in clock["rows"]}
    baseline = captures(manifest, args.renders.parent, "stock")
    results = {}
    for arm in next(iter(manifest["cases"].values()))["arms"]:
        if arm == "stock":
            continue
        items = captures(manifest, args.renders.parent, arm)
        rows = []
        for key, item in manifest["cases"].items():
            observations = [ctc_rows[mapping[key][name]] for name in ("stock", arm)]
            result = compare_case(item, baseline[key], items[key], observations)
            rows.append({"case": key, "script": item["script"], "style": item["style"], **result})
        longer = [row for row in rows if row["duration_delta_s"] > .1]
        tails = [row["tail_delta_s"] for row in longer if row["tail_delta_s"] is not None]
        results[arm] = {"pairs": len(rows), "mode_counts": Counter(row["mode"] for row in rows),
                        "over_100_ms_longer": len(longer), "longer_tail_measurable": len(tails),
                        "median_added_tail_s": median(tails) if tails else None,
                        "tails_over_one_second": sum(row["tail_delta_s"] is not None and row["tail_delta_s"] > 1. for row in rows),
                        "rows": rows}
    write_json(args.out, {"scope": "Paired native ending and acoustic schedule audit at frozen CTC word offsets.",
                          "renders_sha256": args.renders_sha256, "ctc_sha256": args.ctc_sha256,
                          "mapping_sha256": digest(mapping_file), "arms": results})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("renders", "ctc", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("renders", "ctc"):
        cli.add_argument(f"--{name}-sha256", required=True)
    run(cli.parse_args())
