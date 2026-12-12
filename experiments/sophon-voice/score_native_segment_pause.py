"""Check word retention and observed timing in a frozen segment-gap comparison."""

from argparse import ArgumentParser
from collections import defaultdict
from os.path import relpath
from pathlib import Path
from statistics import mean, median
import wave

from audit_opening_breath import digest, read_pinned, words, write_json
from fit_native_segment_pause import CLOCKS, gap_at, keyed_word_spans
from render_native_segment_pause import RATE
from training_suite.evals.transcription import word_error_rate


ARMS = ("stock", "unit")


def stage(args):
    timing = read_pinned(args.timing, args.timing_sha256)
    plan = read_pinned(args.plan, timing["plan_sha256"])
    fit = read_pinned(args.fit, plan["fit_sha256"])
    review, pairs = [], []
    dev = [row for row in fit["rows"] if row["split"] == "dev"]
    for planned, rendered, human in zip(plan["examples"], timing["examples"], dev, strict=True):
        if (any(rendered[key] != value for key, value in planned.items())
                or (human["script_sha256"], human["style"], human["boundary"]["number"])
                != (planned["script_sha256"], planned["style"], planned["boundary"])):
            raise ValueError("The original comparison and timing reference do not match")
        keys = {arm: f"{planned['id']}-{arm}" for arm in ARMS}
        for arm, key in keys.items():
            path = args.timing.parent.resolve() / f"{key}.wav"
            sha = rendered["renders"][arm]["sha256"]
            if digest(path) != sha:
                raise ValueError(f"Frozen comparison audio has changed: {path}")
            with wave.open(str(path), "rb") as wav:
                if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (RATE, 1, 2):
                    raise ValueError(f"Unexpected comparison audio format: {path}")
                seconds = wav.getnframes() / RATE
            review.append({"parent": key, "speaker": "original-talker-clone", "review_stratum": arm,
                           "annotation": planned["text"], "seconds": seconds,
                           "playback": {"file": str(path), "sha256": sha}})
        pairs.append({"id": planned["id"], "script_sha256": planned["script_sha256"], "style": planned["style"],
                      "arms": keys, "right_word": human["boundary"]["right_word"],
                      "targets_s": {clock: human["target"][clock]["delta_s"] for clock in CLOCKS},
                      "insert_delta_s": (rendered["renders"]["unit"]["gap_samples"]
                                         - rendered["renders"]["stock"]["gap_samples"]) / RATE,
                      **({"evaluation_corpus": human["evaluation_corpus"], "reader": human["speaker"]}
                         if "evaluation_corpus" in human else {})})
    write_json(args.out, {"scope": "Frozen stock and unit strength original Talker replay",
                          "audio_origin": "original Talker narration",
                          "timing_sha256": args.timing_sha256, "review": review, "pairs": pairs})


def script_macro_errors(grouped):
    return {arm: (mean(mean(abs((delta if arm == "unit" else 0.) - target)
                            for delta, target in items) for items in grouped.values()) if grouped else None)
            for arm in ARMS}


def summarize_clock(rows, clock):
    grouped = defaultdict(list)
    for pair in rows:
        if pair["delta_s"] is not None:
            grouped[pair["script_sha256"]].append((pair["delta_s"], pair["targets_s"][clock]))
    return {"measured_pairs": sum(map(len, grouped.values())), "registered_pairs": len(rows),
            "measured_scripts": len(grouped), "script_macro_mae_s": script_macro_errors(grouped),
            "word_edits": {arm: sum(pair["word_edits"][arm] for pair in rows) for arm in ARMS},
            "missing_transcripts": {arm: sum(pair["missing_transcripts"][arm] for pair in rows) for arm in ARMS},
            "worsened_transcripts": sum(pair["word_edits"]["unit"] > pair["word_edits"]["stock"] for pair in rows),
            "reference_words": sum(pair["reference_words"] for pair in rows)}


def score(args):
    corpus = read_pinned(args.manifest, args.manifest_sha256)
    ctc = read_pinned(args.ctc, args.ctc_sha256)
    whisper = read_pinned(args.whisper, args.whisper_sha256)
    plan = read_pinned(args.whisper_plan, args.whisper_plan_sha256)
    if (ctc["input_sha256"] != args.manifest_sha256 or plan["manifest_sha256"] != args.manifest_sha256
            or plan["inputs"]["ctc"] != args.ctc_sha256 or whisper["ctc_sha256"] != args.ctc_sha256
            or whisper["plan_sha256"] != args.whisper_plan_sha256):
        raise ValueError("Both clocks must bind the frozen generated audio")
    spans = keyed_word_spans(corpus, ctc, whisper)
    references = {row["parent"]: words(row["annotation"]) for row in corpus["review"]}
    summary, measurements, cohorts = {}, [], defaultdict(dict)
    for clock, receipt, transcript in (("ctc", ctc, "decoded"), ("whisper", whisper, "transcript")):
        decoded = {row["parent"]: row.get(transcript) for row in receipt["rows"]}
        readings = []
        for pair in corpus["pairs"]:
            gaps, pair_edits, missing_transcripts = {}, {}, {}
            for arm, key in pair["arms"].items():
                gaps[arm] = gap_at(spans[key][clock], pair["right_word"])
                reference = references[key]
                result = decoded[key]
                missing_transcripts[arm] = result is None
                pair_edits[arm] = round(len(reference) * word_error_rate(" ".join(reference),
                                                                         " ".join(words(result or ""))))
            delta = gaps["unit"] - gaps["stock"] if all(value is not None for value in gaps.values()) else None
            readings.append({**pair, "clock": clock, "gap_s": gaps, "delta_s": delta, "word_edits": pair_edits,
                             "missing_transcripts": missing_transcripts,
                             "reference_words": len(references[pair["arms"]["stock"]])})
        summary[clock] = summarize_clock(readings, clock)
        for source in sorted({reading["evaluation_corpus"] for reading in readings if "evaluation_corpus" in reading}):
            cohorts[source][clock] = summarize_clock([row for row in readings if row["evaluation_corpus"] == source], clock)
        measurements.extend(readings)
    write_json(args.out, {"scope": "Generated-seam comparison on offline clocks",
                          "manifest_sha256": args.manifest_sha256, "ctc_sha256": args.ctc_sha256,
                          "whisper_sha256": args.whisper_sha256, "timing_sha256": corpus["timing_sha256"],
                          "clocks": summary, "cohorts": cohorts, "rows": measurements})


def audit_boundaries(args):
    scored = read_pinned(args.score, args.score_sha256)
    timing = read_pinned(args.timing, scored["timing_sha256"])
    plan = read_pinned(args.plan, timing["plan_sha256"])
    fit = read_pinned(args.fit, plan["fit_sha256"])
    corpus = read_pinned(args.human, fit["manifest_sha256"])
    if not fit["evaluation_only"]:
        raise ValueError("The boundary audit requires a frozen independent human evaluation")

    def key(row, reader, number):
        return row["evaluation_corpus"], row["script_sha256"], reader, row["style"], number

    registered = [key(pair, pair["speaker"], cut["number"])
                  for pair in corpus["pairs"] for cut in pair["boundaries"]]
    measured = {key(row, row["speaker"], row["boundary"]["number"]): row for row in fit["rows"]}
    omitted = {key(row, row["speaker"], row["boundary"]["number"]) for row in fit["omitted_boundaries"]}
    if (len(registered) != len(set(registered)) or len(measured) != len(fit["rows"])
            or len(omitted) != len(fit["omitted_boundaries"]) or measured.keys() & omitted
            or set(registered) != measured.keys() | omitted):
        raise ValueError("The human evaluation must account for each registered boundary exactly once")

    rendered = {row["id"]: key(row, row["reader"], row["boundary"]) for row in plan["examples"]}
    if len(rendered) != len(plan["examples"]) or set(rendered.values()) != measured.keys() or len(rendered) != len(measured):
        raise ValueError("The render plan must cover each measured independent human boundary exactly once")
    inserted = {}
    for planned, actual in zip(plan["examples"], timing["examples"], strict=True):
        if any(actual[field] != value for field, value in planned.items()):
            raise ValueError("Rendered boundary metadata must match the original plan")
        gaps = actual["renders"]
        inserted[planned["id"]] = (gaps["unit"]["gap_samples"] - gaps["stock"]["gap_samples"]) / RATE
    rows = {(row["id"], row["clock"]): row for row in scored["rows"]}
    if len(rows) != len(scored["rows"]) or rows.keys() != {(name, clock) for name in rendered for clock in CLOCKS}:
        raise ValueError("Both recognizers must account for every rendered boundary exactly once")
    for (name, _), row in rows.items():
        source = rendered[name]
        human = measured[source]
        if (key(row, row["reader"], source[-1]) != source or row["right_word"] != human["boundary"]["right_word"]
                or row["insert_delta_s"] != inserted[name]
                or row["targets_s"] != {clock: human["target"][clock]["delta_s"] for clock in CLOCKS}):
            raise ValueError(f"The generated score does not match the registered human target for {name}")

    coverage = {}
    for source in sorted({item[0] for item in registered}):
        coverage[source] = {}
        for label, first in (("first", True), ("later", False)):
            reserved = {item for item in registered if item[0] == source and (item[-1] == 0) == first}
            admitted = [measured[item] for item in sorted(reserved & measured.keys())]
            names = [name for name, item in rendered.items() if item in reserved]
            common = [name for name in names if all(rows[name, clock]["delta_s"] is not None for clock in CLOCKS)]
            human_scores, generated_scores, replay_discrepancy = {}, {}, {}
            for clock in CLOCKS:
                grouped = defaultdict(list)
                for row in admitted:
                    offset = row["speaker_script_disjoint"]["context"]
                    grouped[row["script_sha256"]].append((offset, row["target"][clock]["delta_s"]))
                human_scores[clock] = script_macro_errors(grouped)
                generated_scores[clock] = summarize_clock([rows[name, clock] for name in names], clock)
                shifts = [abs(rows[name, clock]["delta_s"] - rows[name, clock]["insert_delta_s"]) for name in common]
                replay_discrepancy[clock] = median(shifts) if shifts else None
            coverage[source][label] = {"registered_human_boundaries": len(reserved),
                                       "admitted_human_boundaries": len(admitted),
                                       "omitted_human_boundaries": len(reserved) - len(admitted),
                                       "admitted_human_scripts": len({row["script_sha256"] for row in admitted}),
                                       "generated_pairs_timed_by_both_clocks": len(common),
                                       "median_observed_minus_inserted_abs_s": replay_discrepancy,
                                       "human_target_mae_s": human_scores, "generated": generated_scores}
    write_json(args.out, {"scope": "Descriptive boundary-position audit of the frozen human and generated pacing panels",
                          "score_sha256": args.score_sha256, "timing_sha256": scored["timing_sha256"],
                          "human_manifest_sha256": fit["manifest_sha256"], "fit_sha256": plan["fit_sha256"],
                          "source_sha256": digest(Path(__file__)), "coverage": coverage})


def presentation(args):
    report = read_pinned(args.render_manifest, args.render_manifest_sha256)
    scored = read_pinned(args.score, args.score_sha256)
    if report["sources"]["timing"]["sha256"] != scored["timing_sha256"]:
        raise ValueError("The score must cover the audio from this render manifest")
    report["sources"]["recognition"] = {
        "label": "CTC and Whisper comparison on frozen original Talker audio",
        "path": relpath(args.score.resolve(), args.render_manifest.parent.resolve()),
        "sha256": args.score_sha256,
    }
    report["arms"]["candidate"] = "Unit strength"
    cohort_labels = {"ears": "EARS whisper", "expresso": "Expresso"}
    scopes = [(f"/cohorts/{key}", cohort_labels[key], data) for key, data in scored.get("cohorts", {}).items()]
    for prefix, cohort, clocks in scopes or [("/clocks", "", scored["clocks"])]:
        for clock, label in (("ctc", "CTC"), ("whisper", "Whisper")):
            root = f"{prefix}/{clock}"
            results = clocks[clock]
            for name, field, denominator, detail, unit in (
                ("Observed gap timing error", "script_macro_mae_s", None,
                 f"Mean absolute error against the human timing change, averaged by script. "
                 f"Measured {results['measured_pairs']}/{results['registered_pairs']} pairs "
                 f"across {results['measured_scripts']} scripts.", "s"),
                ("Transcript word edits", "word_edits", "reference_words",
                 f"{results['worsened_transcripts']} unit-strength transcripts had more edits than stock.", ""),
            ):
                metric = {"group": f"{cohort} {label} diagnostic".strip(), "name": name, "unit": unit, "detail": detail}
                for arm, key in zip(ARMS, ("baseline", "candidate"), strict=True):
                    if results[field][arm] is None:
                        continue
                    metric[key] = {"value": {"source": "recognition", "pointer": f"{root}/{field}/{arm}"}}
                    if denominator:
                        metric[key]["denominator"] = {"source": "recognition", "pointer": f"{root}/{denominator}"}
                report["metrics"].append(metric)
    write_json(args.out, report)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, function, pinned, paths in (
        ("stage", stage, ("timing",), ("fit", "plan")),
        ("score", score, ("manifest", "ctc", "whisper", "whisper-plan"), ()),
        ("audit-boundaries", audit_boundaries, ("score",), ("timing", "plan", "fit", "human")),
        ("presentation", presentation, ("render-manifest", "score"), ()),
    ):
        command = commands.add_parser(name)
        for path in (*pinned, *paths, "out"):
            command.add_argument(f"--{path}", required=True, type=Path)
        for path in pinned:
            command.add_argument(f"--{path}-sha256", required=True)
        command.set_defaults(run=function)
    args = parser.parse_args()
    args.run(args)
