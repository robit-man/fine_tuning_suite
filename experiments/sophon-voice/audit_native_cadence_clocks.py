"""Separate known PCM timing changes from movement in recognized speech boundaries."""

from argparse import ArgumentParser
from collections import defaultdict
from math import isclose, log
from pathlib import Path
from statistics import mean, median

from audit_opening_breath import digest, read_pinned, words, write_json
from probe_native_cadence import gap_clock, MIN_POSTERIOR, RATE, timing_intervals
from training_suite.sophon_speech import MARKUP


def transport_endpoint(seconds, edits, original_samples):
    """Locate a copied sample without assigning a clock inside resynthesized audio."""
    index = round(seconds * RATE)
    if not 0 <= index <= original_samples:
        return None, "outside_waveform"
    offset = 0
    for edit in edits:
        start, stop = edit["source"]
        if index <= start:
            break
        if index < stop:
            return None, "endpoint_inside_edit"
        offset += edit["applied_delta_samples"]
    return seconds + offset / RATE, None


def compare_interval(axis, spans, edits, original_samples):
    clock = log if axis == "word" else gap_clock
    durations = {arm: end - start for arm, (start, end) in spans.items()}
    stock, local, human_neutral, human_directed = (durations[name] for name in
                                                    ("stock", "local", "human_neutral", "human_directed"))
    human = clock(human_directed) - clock(human_neutral)
    stock_error = abs(clock(stock) - clock(durations["matched"]) - human)
    local_error = abs(clock(local) - clock(durations["matched"]) - human)
    result = {"stock_error": stock_error, "recognized_error": local_error}
    endpoints = [transport_endpoint(t, edits, original_samples) for t in spans["stock"]]
    unavailable = next((reason for _, reason in endpoints if reason), None)
    if unavailable:
        return {**result, "category": unavailable}
    start, end = (position for position, _ in endpoints)
    if end < start or (axis == "word" and end == start):
        return {**result, "category": "collapsed_interval"}
    found_start, found_end = spans["local"]
    stock_start, stock_end = (round(seconds * RATE) for seconds in spans["stock"])
    crosses_edit = any(stock_start < edit["source"][1] and edit["source"][0] < stock_end for edit in edits)
    category = "retimed_interval" if crosses_edit else "protected_interval" if edits else "unchanged_waveform"
    return {**result, "category": category,
            "transported_error": abs(clock(end - start) - clock(durations["matched"]) - human),
            "start_difference_ms": (found_start - start) * 1000., "end_difference_ms": (found_end - end) * 1000.,
            "duration_difference_ms": (local - (end - start)) * 1000.}


def summarize(rows):
    measured = [row for row in rows if "transported_error" in row]
    result = {"intervals": len(rows), "stock_mean_error": mean(row["stock_error"] for row in rows),
              "recognized_mean_error": mean(row["recognized_error"] for row in rows)}
    if measured:
        result["transportable"] = {"intervals": len(measured),
                                    "stock_mean_error": mean(row["stock_error"] for row in measured),
                                    "recognized_mean_error": mean(row["recognized_error"] for row in measured),
                                    "transported_mean_error": mean(row["transported_error"] for row in measured),
                                    "median_absolute_duration_difference_ms": median(abs(row["duration_difference_ms"]) for row in measured),
                                    "duration_differences_above_20ms": sum(abs(row["duration_difference_ms"]) > 20.00001 for row in measured)}
    return result


def run(args):
    renders = read_pinned(args.renders, args.renders_sha256)
    whisper = read_pinned(args.whisper, args.whisper_sha256)
    pcm = read_pinned(args.pcm, args.pcm_sha256)
    ctc = read_pinned(args.ctc / "audit.json", args.ctc_audit_sha256)
    if not renders["word_interiors_only"] or not pcm["exact_stock"] or pcm["pairs"] != len(renders["cases"]):
        raise ValueError("Clock audit requires verified protected PCM from the complete panel")
    if not args.renders_sha256 == pcm["renders_sha256"] == whisper["renders_sha256"] == ctc["render_sha256"]:
        raise ValueError("Recognizer timing and PCM verification must refer to the same renders")
    mapping = read_pinned(args.ctc / "mapping.json", ctc["mapping_sha256"])
    summary = read_pinned(args.ctc / "ctc/summary.json", ctc["ctc_sha256"])
    if summary["input_sha256"] != ctc["ctc_input_sha256"]:
        raise ValueError("CTC clock changed its input provenance")
    clocks = {row["parent"]: row for row in summary["rows"]}
    cases = renders["cases"]
    if not cases.keys() == mapping.keys() == ctc["rows"].keys() == whisper["rows"].keys():
        raise ValueError("Clock audit requires every registered waveform and score")

    observed = {"whisper": defaultdict(list), "ctc": defaultdict(list)}
    for done, (case_id, case) in enumerate(cases.items(), 1):
        edits = case["word_interior_edits"]["local"]
        original = case["arms"]["stock"]["samples"]
        whisper_spans = whisper["rows"][case_id]["speech"]
        ctc_spans = {}
        for arm, asset in case["arms"].items():
            readout = clocks[mapping[case_id][arm]]
            if not asset["sha256"] == whisper_spans[arm]["waveform_sha256"] == readout["hash"]:
                raise ValueError(f"Recognizer clock has a waveform mismatch for {case_id}/{arm}")
            ctc_spans[arm] = {"words": [row for row in readout["word_spans"] if row["posterior_mean"] >= MIN_POSTERIOR]}
        inputs = {"whisper": (whisper_spans, words(MARKUP.sub("", case["text"]))), "ctc": (ctc_spans, words(case["text"]))}
        for recognizer, (spans, reference) in inputs.items():
            for axis, index, intervals in timing_intervals(case, spans, reference):
                row = compare_interval(axis, intervals, edits, original)
                observed[recognizer][axis].append({"case": case_id, "word_index": index, **row})
        print(f"progress {done}/{len(cases)} {case_id}", flush=True)

    results = {}
    for recognizer, evidence in (("whisper", whisper), ("ctc", ctc)):
        results[recognizer] = {}
        for axis, rows in observed[recognizer].items():
            actual = summarize(rows)
            prior = evidence["timing"][axis]
            if (actual["intervals"] != prior["common"]
                    or not isclose(actual["stock_mean_error"], prior["mean_error"]["stock"], abs_tol=1e-12)
                    or not isclose(actual["recognized_mean_error"], prior["mean_error"]["local"], abs_tol=1e-12)):
                raise ValueError(f"Clock audit did not reproduce the {recognizer} {axis} qualification score")
            categories = defaultdict(list)
            for row in rows:
                categories[row["category"]].append(row)
            results[recognizer][axis] = {**actual, "categories": {name: summarize(group) for name, group in categories.items()}}
    write_json(args.out, {"scope": "Diagnostic projection of original recognized boundaries through verified PCM offsets. Published gates reproduce exactly.",
                          "renders_sha256": args.renders_sha256, "pcm_sha256": args.pcm_sha256,
                          "whisper_sha256": args.whisper_sha256, "ctc_audit_sha256": args.ctc_audit_sha256,
                          "source_sha256": digest(Path(__file__)), "results": results, "rows": observed})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("renders", "whisper", "ctc", "pcm", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("renders", "whisper", "ctc-audit", "pcm"):
        cli.add_argument(f"--{name}-sha256", required=True)
    run(cli.parse_args())
