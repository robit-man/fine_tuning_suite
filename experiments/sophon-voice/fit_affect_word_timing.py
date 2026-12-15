"""Fit graded spoken-word timing targets against two independent fitting clocks."""

from argparse import ArgumentParser
from collections import defaultdict
from math import exp, isfinite, log
from pathlib import Path
from statistics import mean, median

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import read_pinned, words, write_json


CLOCKS = ("ctc", "whisper")
MAX_LOG_STRETCH = log(1.25)


def paired_seconds(neutral, directed):
    matched = sorted(neutral.keys() & directed.keys())
    changes = {}
    for clock in CLOCKS:
        durations = []
        for arm in (neutral, directed):
            if clock == "ctc":
                intervals = [(arm[i][clock]["start_s"], arm[i][clock]["end_s"]) for i in matched]
            else:
                intervals = [arm[i][clock] for i in matched]
            durations.append(sum(end - start for start, end in intervals))
        if any(seconds <= 0 or not isfinite(seconds) for seconds in durations):
            return None
        changes[clock] = log(durations[1] / durations[0])
    return changes


def estimate(rows):
    actors = defaultdict(list)
    for row in rows:
        actors[row["actor"]].append(mean(row["ratios"].values()))
    raw = median(median(values) for values in actors.values())
    return min(MAX_LOG_STRETCH, max(-MAX_LOG_STRETCH, raw))


def evaluate(rows, expected_actors):
    folds = {}
    if {row["actor"] for row in rows} != expected_actors:
        return {"fit_passed": False, "reason": "One or more readers have insufficient dual-clock timing support"}
    for actor in sorted(expected_actors):
        check = [row for row in rows if row["actor"] == actor]
        scripts = {row["script_sha256"] for row in check}
        fitting = [row for row in rows if row["actor"] != actor and row["script_sha256"] not in scripts]
        if not fitting:
            return {"fit_passed": False, "reason": "No script-disjoint fitting examples for one or more readers"}
        ratio = estimate(fitting)
        scores = {}
        for clock in CLOCKS:
            gold = [row["ratios"][clock] for row in check]
            scores[clock] = {"neutral_mae": mean(abs(value) for value in gold),
                             "fit_mae": mean(abs(ratio - value) for value in gold),
                             "median_observed_ratio": exp(median(gold))}
        folds[actor] = {"matched_pairs": len(check), "fit_pairs": len(fitting), "fit_ratio": exp(ratio), "clocks": scores}
    accepted = all(scores["fit_mae"] < scores["neutral_mae"]
                   for row in folds.values() for scores in row["clocks"].values())
    return {"fit_passed": accepted, "folds": folds,
            "graded_duration_ratios": {str(grade): exp(estimate(rows) * grade / 100.) for grade in (0, 50, 100, 150)}
                                      if accepted else None}


def run(args):
    plan = read_pinned(args.source / "registration.json", args.registration_sha256)
    catalog = read_pinned(args.source / "ctc-input.json", plan["ctc_input_sha256"])["review"]
    align = read_pinned(args.ctc, args.ctc_sha256)
    if align["input_sha256"] != plan["ctc_input_sha256"] or align["aligner_sha256"] != args.aligner_sha256 or align["device"] != "cpu":
        raise ValueError("The pinned CPU CTC evidence must use the registered fitting waveforms")
    records = {row["parent"]: row for row in align["rows"]}
    if records.keys() != {row["parent"] for row in catalog} or len(records) != len(align["rows"]):
        raise ValueError("Every CTC receipt must correspond to one registered source")
    whisper = {}
    for path, pin in args.whisper:
        report = read_pinned(Path(path), pin)
        if (report["asr_model_sha256"] != args.asr_sha256 or report["device"] != "cpu" or report["temperature_fallback"]):
            raise ValueError("Use the archived fitting receipts from the frozen independent recognizer")
        for row in report["rows"]:
            key = row["input_sha256"], tuple(words(row["reference"]))
            original = whisper.setdefault(key, row)
            if original["words"] != row["words"] or original["transcript"] != row["transcript"]:
                raise ValueError("Archived word clocks disagree on identical evidence")
    entries = {entry["parent"]: entry for entry in catalog}
    by_style, admissions = defaultdict(list), []
    for pair in plan["pairs"]:
        row = {key: pair[key] for key in ("id", "style", "actor", "script_sha256")}
        spans, expected = [], ()
        for role in ("neutral", "directed"):
            key = pair[role]
            entry, clock = entries[key], records[key]
            expected = tuple(words(entry["annotation"]))
            waveform_hash = entry["playback"]["sha256"]
            if waveform_hash != clock["hash"]:
                raise ValueError("The fitting word clock used different PCM")
            reference = whisper.get((waveform_hash, expected))
            spans.append(supported_words(entry["annotation"], clock, reference) if reference else {})
        common = len(spans[0].keys() & spans[1].keys())
        ratios = paired_seconds(*spans) if common >= max(2, len(expected) / 2) else None
        admissions.append({**row, "paired_words": common, "registered_words": len(expected), "admitted": ratios is not None})
        if ratios is not None:
            by_style[pair["style"]].append({**row, "ratios": ratios})
    results = {style: evaluate(by_style[style], set(plan["voices"])) for style in plan["styles"]}
    write_json(args.out, {"registration_sha256": args.registration_sha256, "ctc_sha256": args.ctc_sha256,
                          "whisper_sha256": [pin for _, pin in args.whisper], "styles": results,
                          "admission": admissions, "timing_pairs": dict(by_style)})


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("source", "ctc", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("registration", "ctc", "aligner", "asr"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--whisper", nargs=2, action="append", metavar=("PATH", "SHA256"), required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
