"""Measure native packet cadence, lexical retention, and default-clone identity."""

from argparse import ArgumentParser
from math import log
from pathlib import Path
from statistics import mean, median

from audit_opening_breath import digest, read_pinned, words, write_json
from fit_whisper_native_word_clock import matched_words
from prepare_talker_word_alignment import anchors_on_reference
from training_suite.evals.transcription import word_error_counts


GRADED = ("50", "100", "150")
SCORED = ("stock", *GRADED, "matched-uniform")
MIN_TIMING_COVERAGE = .65
MIN_ORDERED = .75
MIN_CLONE_DELTA = -.01


def key(case, arm):
    return f"{case['id']}-{arm}"


def catalog(root, replay_pin):
    replay = read_pinned(root / "render/summary.json", replay_pin)
    examples, review, speakers = [], [], []
    for case in replay["rows"]:
        arms = case["arms"]
        if arms["stock"]["sha256"] != arms["zero"]["sha256"] or arms["100"]["samples"] != arms["matched-uniform"]["samples"]:
            raise ValueError("The exact-zero or duration-matched replay changed")
        for arm in SCORED:
            track = arms[arm]
            name = key(case, arm)
            filepath = f"render/{track['file']}"
            if digest(root / filepath) != track["sha256"]:
                raise ValueError(f"The frozen native cadence audio changed: {name}")
            examples.append({"id": name, "text": case["text"], "language": case["language"], "file": filepath,
                             "samples": track["samples"], "sample_rate_hz": 24000, "waveform_sha256": track["sha256"],
                             "max_arrival_gap_ms": None})
            review.append({"parent": name, "annotation": case["text"], "speaker": "phosphor-default",
                           "review_stratum": arm, "playback": {"file": filepath, "sha256": track["sha256"]}})
            speakers.append({"id": name, "arm": arm, "file": filepath, "waveform_sha256": track["sha256"]})
    for name, data in (("whisper-catalog.json", {"cases": examples}), ("ctc-input.json", {"review": review}),
                       ("speaker-catalog.json", {"cases": speakers})):
        write_json(root / name, {"replay_sha256": replay_pin, **data})


def match(case, row, clock):
    if clock == "ctc":
        return {index: (word["start_s"], word["end_s"])
                for index, word in anchors_on_reference(words(case["text"]), row).items() if word["posterior_mean"] >= .70}
    return matched_words(case["text"], {**row, "audio_seconds": row["duration_s"]})[1]


def cadence(case, records, clock, target):
    spans = {arm: match(case, records[key(case, arm)], clock) for arm in SCORED}
    common = sorted(set.intersection(*(set(value) for value in spans.values())))
    if len(common) < max(2, MIN_TIMING_COVERAGE * len(words(case["text"]))):
        return None
    seconds = {arm: sum(times[index][1] - times[index][0] for index in common) for arm, times in spans.items()}
    if any(value <= 0. for value in seconds.values()):
        return None
    shifted = {arm: log(value / seconds["stock"]) for arm, value in seconds.items()}
    ordered = sum(shifted[left] < shifted[right] for left, right in zip(("stock", *GRADED[:-1]), GRADED, strict=True))
    boundaries = [(left, right) for left, right in zip(common, common[1:]) if right == left + 1
                  and all(value[right][0] >= value[left][1] for value in spans.values())]
    gaps = {}
    if boundaries:
        values = {arm: [times[right][0] - times[left][1] for left, right in boundaries] for arm, times in spans.items()}
        gaps = {arm: mean(abs(a - b) for a, b in zip(gaps_at_arm, values["stock"], strict=True))
                for arm, gaps_at_arm in values.items()}
    return {"paired_words": len(common), "ordered": ordered, "gaps": len(boundaries), "gap_change_s": gaps,
            "log_duration_ratios": shifted, "error": {arm: abs(value - target) for arm, value in shifted.items()}}


def score(args):
    root = args.root
    render = read_pinned(root / "render/summary.json", args.render_sha256)
    timing = read_pinned(args.timing, render["timing_fit_sha256"])
    human = {row["id"]: row["ratios"] for rows in timing["timing_pairs"].values() for row in rows}
    evidence = {name: read_pinned(getattr(args, name), getattr(args, f"{name}_sha256")) for name in ("ctc", "whisper", "speaker")}
    for name, file, attribute in (("ctc", "ctc-input.json", "input_sha256"), ("whisper", "whisper-catalog.json", "catalog_sha256"),
                                  ("speaker", "speaker-catalog.json", "catalog_sha256")):
        path = root / file
        pin = digest(path)
        if (evidence[name][attribute] != pin or read_pinned(path, pin)["replay_sha256"] != args.render_sha256):
            raise ValueError("Independent scores do not bind the exact native replay")
    ctc, whisper, speaker = (evidence[name] for name in ("ctc", "whisper", "speaker"))
    if (ctc["aligner_sha256"] != args.aligner_sha256 or whisper["asr_model_sha256"] != args.asr_sha256
            or speaker["speaker_model_sha256"] != args.speaker_model_sha256 or speaker["voice_sha256"] != render["voice_sha256"]
            or ctc["device"] != "cpu" or whisper["device"] != "cpu" or whisper["temperature_fallback"]):
        raise ValueError("The independent word or voice score has different pinned settings")
    by_clock = {name: {row[field]: row for row in evidence[name]["rows"]}
                for name, field in (("ctc", "parent"), ("whisper", "id"), ("speaker", "id"))}
    expected = {key(case, arm) for case in render["rows"] for arm in SCORED}
    for name, rows_by_id in by_clock.items():
        if rows_by_id.keys() != expected or len(evidence[name]["rows"]) != len(expected):
            raise ValueError(f"Scoring omitted or repeated a registered audio file on {name}")
    rows = []
    for case in render["rows"]:
        row = {"id": case["id"], "style": case["style"], "actor": case["actor"], "timing": {}, "words": {}, "clone": {}}
        for name in ("ctc", "whisper", "speaker"):
            records = by_clock[name]
            for arm in SCORED:
                result = records[key(case, arm)]
                data_hash = {"ctc": "hash", "whisper": "input_sha256", "speaker": "waveform_sha256"}[name]
                if result[data_hash] != case["arms"][arm]["sha256"]:
                    raise ValueError("The scorer used different native cadence audio")
            if name == "speaker":
                row["clone"] = {arm: records[key(case, arm)]["enrollment_cosine"] for arm in SCORED}
                continue
            transcript = "decoded" if name == "ctc" else "transcript"
            row["words"][name] = {arm: word_error_counts(case["text"], records[key(case, arm)][transcript]) for arm in SCORED}
            row["timing"][name] = cadence(case, records, name, human[case["id"]][name]) if case["id"] in human else None
        rows.append(row)
    lexical, timing_summary = {}, {}
    for clock in ("ctc", "whisper"):
        lexical[clock] = {arm: {"errors": sum(case["words"][clock][arm][0] for case in rows),
                                "words": sum(case["words"][clock][arm][1] for case in rows)} for arm in SCORED}
        available = [case["timing"][clock] for case in rows if case["timing"][clock] is not None]
        gaps = [row for row in available if row["gaps"]]
        timing_summary[clock] = {"assessed_pairs": len(available), "total_pairs": len(rows), "gap_pairs": len(gaps),
                                 "ordered_steps": sum(row["ordered"] for row in available), "planned_steps": 3 * len(rows),
                                 "word_mae": {arm: mean(row["error"][arm] for row in available) if available else None for arm in SCORED},
                                 "gap_change_s": {arm: mean(row["gap_change_s"][arm] for row in gaps) if gaps else None for arm in SCORED}}
    clone = {arm: median(case["clone"][arm] - case["clone"]["stock"] for case in rows) for arm in SCORED}
    gates = {}
    for clock, table in lexical.items():
        gates[f"{clock}_lexical"] = all(table[arm]["errors"] <= table["stock"]["errors"] for arm in GRADED)
        state = timing_summary[clock]
        word, gap = state["word_mae"], state["gap_change_s"]
        gates[f"{clock}_word_timing"] = (state["assessed_pairs"] >= MIN_TIMING_COVERAGE * len(rows) and
                                         word["100"] < min(word["stock"], word["matched-uniform"]) and
                                         state["ordered_steps"] >= MIN_ORDERED * state["planned_steps"])
        gates[f"{clock}_pause_protection"] = (state["gap_pairs"] >= MIN_TIMING_COVERAGE * len(rows) and
                                               gap["100"] <= gap["matched-uniform"])
    gates["clone"] = all(clone[arm] >= MIN_CLONE_DELTA for arm in GRADED)
    write_json(args.out, {"render_sha256": args.render_sha256, "clock_sha256": {name: getattr(args, f"{name}_sha256") for name in evidence},
                          "lexical": lexical, "timing": timing_summary, "median_clone_delta": clone,
                          "gates": gates, "passed": all(gates.values()), "rows": rows})


def main():
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    register, scoring = commands.add_parser("catalog"), commands.add_parser("score")
    for command in (register, scoring):
        command.add_argument("--root", type=Path, required=True)
        command.add_argument("--render-sha256", required=True)
    register.set_defaults(run=lambda args: catalog(args.root, args.render_sha256))
    for name in ("timing", "ctc", "whisper", "speaker", "out"):
        scoring.add_argument(f"--{name}", type=Path, required=True)
    for name in ("ctc", "whisper", "speaker", "aligner", "asr", "speaker-model"):
        scoring.add_argument(f"--{name}-sha256", required=True)
    scoring.set_defaults(run=score)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
