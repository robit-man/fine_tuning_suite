"""Score the sealed Phosphor and provider captures with the same word and timing clocks."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import median
import wave

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, write_json
from confirm_four_affect_strength import clock_transcripts, word_change
from training_suite.evals.transcription import word_error_counts
from voice_parity_requests import directed_line


ROUTES = {"Phosphor directed lab baseline": "phosphor", "Eleven v4": "eleven-v4",
          "Eleven v4 Turbo": "eleven-v4-turbo"}


def catalog(args):
    report = read_pinned(args.report, args.report_sha256)
    registration = read_pinned(args.registration, args.registration_sha256)
    selection = read_pinned(args.selection, args.selection_sha256)
    selected = selection["cases"]
    if (selection["registration_sha256"] != args.registration_sha256
            or report["sources"]["selection"]["sha256"] != args.selection_sha256
            or [row["id"] for row in report["examples"]] != selected
            or len(set(selected)) != len(selected)):
        raise ValueError("The archived report must account for every selected case once")

    source = args.report.resolve().parent
    args.root.mkdir(mode=0o700)
    (args.root / "audio").mkdir(mode=0o700)
    clips, cases = [], []
    for example in report["examples"]:
        item = registration["cases"][example["id"]]
        reference, _ = directed_line(item)
        if example["reference"] != reference:
            raise ValueError(f"The reported spoken text differs from the registration for {example['id']}")
        captured = {}
        for track in example["tracks"]:
            route = ROUTES[track["label"]]
            origin = (source / track["file"]).resolve(strict=True)
            if not origin.is_relative_to(source) or digest(origin) != track["sha256"] or route in captured:
                raise ValueError("The original PCM changed or a route has duplicate captures")
            with wave.open(str(origin), "rb") as stream:
                if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (24000, 1, 2):
                    raise ValueError("Use the original 24 kHz mono PCM16 capture")
                samples = stream.getnframes()
            ident = f"take-{len(clips) + 1:03}"
            relative = f"audio/{ident}.wav"
            (args.root / relative).hardlink_to(origin)
            clips.append({"id": ident, "file": relative, "waveform_sha256": track["sha256"],
                          "text": reference, "samples": samples, "language": "en", "max_arrival_gap_ms": None})
            captured[route] = ident
        cases.append({"id": example["id"], "family": item["family"], "text": reference, "arms": captured})

    pins = {"report_sha256": args.report_sha256, "registration_sha256": args.registration_sha256,
            "selection_sha256": args.selection_sha256}
    write_json(args.root / "whisper-input.json", {**pins, "cases": clips})
    write_json(args.root / "ctc-input.json", {**pins, "review": [
        {"parent": item["id"], "annotation": item["text"], "review_stratum": "registered-provider",
         "speaker": "not-pooled", "playback": {"file": item["file"], "sha256": item["waveform_sha256"]}}
        for item in clips]})
    write_json(args.root / "plan.json", {**pins, "registered": len(registration["cases"]),
                                      "cases": cases, "clips": len(clips),
                                      "ctc_input_sha256": digest(args.root / "ctc-input.json"),
                                      "whisper_input_sha256": digest(args.root / "whisper-input.json")})


def acoustic_timing(intervals, words, recording_s):
    pairs = [(intervals[left], intervals[left + 1]) for left in intervals if left + 1 in intervals]
    gaps = [max(0., right["start_s"] - left["end_s"]) for left, right in pairs]
    return {"recording_s": recording_s, "words_with_independent_timing": len(intervals), "reference_words": words,
            "adjacent_gaps": len(gaps), "median_gap_s": median(gaps) if gaps else None,
            "median_word_s": median(span["end_s"] - span["start_s"] for span in intervals.values()) if intervals else None}


def score(args):
    plan = read_pinned(args.root / "plan.json", args.plan_sha256)
    catalog = read_pinned(args.root / "whisper-input.json", plan["whisper_input_sha256"])
    read_pinned(args.root / "ctc-input.json", plan["ctc_input_sha256"])
    clips = {row["id"]: row for row in catalog["cases"]}
    ctc = read_pinned(args.ctc, args.ctc_sha256)
    whisper = read_pinned(args.whisper, args.whisper_sha256)
    if (ctc["input_sha256"] != plan["ctc_input_sha256"] or ctc["aligner_sha256"] != args.aligner_sha256
            or whisper["catalog_sha256"] != plan["whisper_input_sha256"] or whisper["asr_model_sha256"] != args.asr_sha256
            or ctc["device"] != "cpu" or whisper["device"] != "cpu" or whisper["temperature_fallback"]):
        raise ValueError("Use the same original PCM and frozen CPU recognizers for every route")
    clocks = {"ctc": clock_transcripts(ctc, clips, "ctc"), "whisper": clock_transcripts(whisper, clips, "whisper")}
    ctc_rows = {row["parent"]: row for row in ctc["rows"]}
    whisper_rows = {row["id"]: row for row in whisper["rows"]}
    rows = []
    for case in plan["cases"]:
        arms = {}
        for route, ident in case["arms"].items():
            clip = clips[ident]
            if digest(args.root / clip["file"]) != clip["waveform_sha256"]:
                raise ValueError("An audio file changed between detection and scoring")
            recognized = {clock: values[ident] for clock, values in clocks.items()}
            measured = {clock: word_error_counts(case["text"], transcript) for clock, transcript in recognized.items()}
            spans = supported_words(case["text"], ctc_rows[ident], whisper_rows[ident])
            arms[route] = {"transcripts": recognized, "words": measured,
                           "timing": acoustic_timing(spans, measured["ctc"][1], clip["samples"] / 24000)}
        rows.append({**case, "arms": arms})
    by_route = {}
    for route in ROUTES.values():
        captures = [row["arms"][route] for row in rows if route in row["arms"]]
        totals = {clock: {"edits": sum(take["words"][clock][0] for take in captures),
                          "words": sum(take["words"][clock][1] for take in captures),
                          "exact": sum(take["words"][clock][0] == 0 for take in captures)}
                  for clock in clocks}
        by_route[route] = {"captured": len(captures), "scheduled": len(rows),
                           "median_recording_s": median(take["timing"]["recording_s"] for take in captures),
                           "word_clocks": totals}
    complete = [row for row in rows if set(row["arms"]) == set(ROUTES.values())]
    paired = {}
    for route in ("eleven-v4", "eleven-v4-turbo"):
        paired[route] = {}
        for clock in clocks:
            comparison = [{"script": row["family"], "reference_words": row["arms"]["phosphor"]["words"][clock][1],
                           "edits": {"stock": row["arms"]["phosphor"]["words"][clock][0],
                                     route: row["arms"][route]["words"][clock][0]}} for row in complete]
            paired[route][clock] = word_change(comparison, route)
    write_json(args.out, {"scope": "Automated word and timing diagnostics on the archived directed captures",
                          "plan_sha256": args.plan_sha256, "ctc_sha256": args.ctc_sha256,
                          "whisper_sha256": args.whisper_sha256, "registered": plan["registered"],
                          "scheduled": len(rows), "clips": len(clips), "paired": len(complete),
                          "family_counts": dict(Counter(row["family"] for row in complete)),
                          "by_route": by_route, "paired_word_difference": paired, "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    prepare = commands.add_parser("catalog")
    prepare.set_defaults(run=catalog)
    scoring = commands.add_parser("score")
    scoring.set_defaults(run=score)
    for command in (prepare, scoring):
        command.add_argument("--root", type=Path, required=True)
    for name in ("report", "registration", "selection"):
        prepare.add_argument(f"--{name}", type=Path, required=True)
        prepare.add_argument(f"--{name}-sha256", required=True)
    for name in ("ctc", "whisper", "out"):
        scoring.add_argument(f"--{name}", type=Path, required=True)
    for name in ("plan", "ctc", "whisper", "aligner", "asr"):
        scoring.add_argument(f"--{name}-sha256", required=True)
    args = parser.parse_args()
    args.run(args)
