"""Attribute native cadence timing drift to the exact mel map or the word clock."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median, mean

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_cadence_mask import HOP_S, classify
from score_native_cadence_mask import key, match


ARMS = ("50", "100", "150", "matched-uniform")
UNMOVED_SECONDS = 1. / 24000


def paired_intervals(stock, changed):
    common = sorted(stock.keys() & changed.keys())
    for index in common:
        yield "word", index, stock[index], changed[index]
    for left, right in zip(common, common[1:]):
        if right == left + 1 and stock[left][1] <= stock[right][0] and changed[left][1] <= changed[right][0]:
            yield "gap", right, (stock[left][1], stock[right][0]), (changed[left][1], changed[right][0])


def duration_attribution(stock, observed, edges):
    mapped = np.interp(np.asarray(stock, dtype=np.float64) / HOP_S, np.arange(len(edges)), edges) * HOP_S
    source = stock[1] - stock[0]
    measured = observed[1] - observed[0]
    represented = float(mapped[1] - mapped[0])
    return {"stock_s": source, "observed_s": measured, "mapped_s": represented,
            "mapped_change_s": represented - source, "observed_change_s": measured - source,
            "clock_disagreement_s": measured - represented}


def summarize(rows):
    if not rows:
        return {"count": 0}
    untouched = [row for row in rows if abs(row["mapped_change_s"]) <= UNMOVED_SECONDS]
    return {"count": len(rows), "unmoved_intervals": len(untouched),
            "mean_abs_mapped_change_s": mean(abs(row["mapped_change_s"]) for row in rows),
            "mean_abs_observed_change_s": mean(abs(row["observed_change_s"]) for row in rows),
            "mean_abs_clock_disagreement_s": mean(abs(row["clock_disagreement_s"]) for row in rows),
            "median_mapped_change_s": median(row["mapped_change_s"] for row in rows),
            "unmoved_mean_abs_observed_change_s": mean(abs(row["observed_change_s"]) for row in untouched) if untouched else None}


def audit(args):
    summary = read_pinned(args.render, args.render_sha256)
    mask = read_pinned(args.mask, summary["mask_fit_sha256"])
    timing = read_pinned(args.timing, summary["timing_fit_sha256"])
    captured = read_pinned(args.anchors / "mels/summary.json", mask["mel_sha256"])
    source = read_pinned(args.catalog, args.catalog_sha256)
    record = read_pinned(args.clock, args.clock_sha256)
    id_field, pcm_field, parent_field = (("parent", "hash", "input_sha256") if args.recognizer == "ctc"
                                        else ("id", "input_sha256", "catalog_sha256"))
    if source["replay_sha256"] != args.render_sha256 or record[parent_field] != args.catalog_sha256 or record["device"] != "cpu":
        raise ValueError("The word-clock audit must use the same pinned replay and CPU recognition")
    observations = {row[id_field]: row for row in record["rows"]}
    originals = {row["id"]: row for row in captured["rows"]}
    comparisons = []
    for case in summary["rows"]:
        known = originals[case["anchor"]]
        mel_path = args.anchors / "mels" / known["mel"]
        if (known["waveform_sha256"] != case["arms"]["stock"]["sha256"] or digest(mel_path) != known["mel_sha256"]):
            raise ValueError("The word-clock audit needs the original neutral mel")
        weights = classify(np.load(mel_path, allow_pickle=False).astype(np.float64), mask["profile"])
        original_frames = len(weights)
        stock = observations[key(case, "stock")]
        if stock[pcm_field] != case["arms"]["stock"]["sha256"] or case["arms"]["stock"]["samples"] != original_frames * 480:
            raise ValueError("The original word clock did not score the original native PCM")
        stock_words = match(case, stock, args.recognizer)
        for arm in ARMS:
            observed = observations[key(case, arm)]
            if observed[pcm_field] != case["arms"][arm]["sha256"]:
                raise ValueError("Recognition used another native waveform")
            if arm == "matched-uniform":
                ratio = case["arms"][arm]["samples"] / (480 * original_frames)
                edges = np.arange(original_frames + 1, dtype=np.float64) * ratio
            else:
                ratio = timing["styles"][case["style"]]["graded_duration_ratios"][arm]
                edges = np.r_[0., np.cumsum(1. + (ratio - 1.) * weights)]
            if round(edges[-1]) * 480 != case["arms"][arm]["samples"]:
                raise ValueError(f"The native output and calculated retiming differ for {case['id']}/{arm}")
            spans = match(case, observed, args.recognizer)
            for kind, index, before, after in paired_intervals(stock_words, spans):
                comparisons.append({"case": case["id"], "arm": arm, "kind": kind, "word_index": index,
                                    **duration_attribution(before, after, edges)})
    result = {arm: {kind: summarize([row for row in comparisons if row["arm"] == arm and row["kind"] == kind])
                   for kind in ("word", "gap")} for arm in ARMS}
    write_json(args.out, {"scope": "Diagnostic native mel-clock map with independently recognized endpoints",
                          "render_sha256": args.render_sha256, "word_clock_sha256": args.clock_sha256,
                          "recognizer": args.recognizer, "cases": summary["cases"], "by_arm": result, "rows": comparisons})


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("render", "mask", "timing", "anchors", "catalog", "clock", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("render", "catalog", "clock"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--recognizer", choices=("ctc", "whisper"), required=True)
    audit(parser.parse_args())


if __name__ == "__main__":
    main()
