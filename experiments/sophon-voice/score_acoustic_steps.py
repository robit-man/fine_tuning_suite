"""Score word fidelity and voiced stability on the matched acoustic solve."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, write_json
from audit_voiced_grain import inventory, window
from confirm_four_affect_strength import clock_transcripts

from training_suite.evals.transcription import word_error_counts
from training_suite.sophon_speech import MARKUP

TRAJECTORY = ("stock", "spectral", "waveform", "whole")


def stage(root, source, pin, *, trajectory=False, scheduled=False):
    source_receipt = read_pinned(source / ("renders.json" if trajectory else "solver-comparison.json"), pin)
    rows = source_receipt["rows"]
    if not rows:
        raise ValueError("Empty acoustic panel")
    if trajectory:
        takes = []
        for row in rows:
            if (set(row["arms"]) != set(TRAJECTORY[:-1] if scheduled else TRAJECTORY) or row["arms"]["stock"]["sha256"] != row["stock_sha256"]):
                raise ValueError("Incomplete trajectory arms or changed stock control")
            if row.get("language","en") != "en":
                raise ValueError("The paired CTC scorer is English only")
            for name, item in row["arms"].items():
                takes.append({**item, "id": f"{row['id']}-block-{row['width']}", "arm": name,
                              "text": row["text"], "duration_s": row["samples"] / 24000})
        rows = takes
    root.mkdir(mode=0o700)
    (root / "audio").mkdir()
    entries = []
    for row in rows:
        path = source / row["file"]
        if path.name != row["file"] or digest(path) != row["sha256"]:
            raise ValueError("A saved Talker render changed")
        if not trajectory and row["steps"] == 2 and not row["origin_pcm_exact"]:
            raise ValueError("The two-step control must reproduce the exact archived PCM")
        identifier = path.stem if trajectory else f"{row['id']}-steps-{row['steps']}"
        relative = f"audio/{identifier}.wav"
        (root / relative).hardlink_to(path)
        entries.append({"id": identifier, "case": row["id"], **({"arm": row["arm"]} if trajectory else {"steps": row["steps"]}), "file": relative,
                        "waveform_sha256": row["sha256"], "text": " ".join(MARKUP.sub("", row["text"]).split()),
                        "samples": round(row["duration_s"] * 24000), "language": "en", "max_arrival_gap_ms": None})
    write_json(root / "whisper-input.json", {"source_sha256": pin, "cases": entries})
    write_json(root / "ctc-input.json", {"source_sha256": pin, "review": [
        {"parent": clip["id"], "speaker": "default-clone", "review_stratum": "native-solver", "annotation": clip["text"],
         "playback": {"file": clip["file"], "sha256": clip["waveform_sha256"]}} for clip in entries
    ]})


def score(args):
    trajectory = getattr(args, "trajectory", False)
    field = "arm" if trajectory else "steps"
    conditions = TRAJECTORY if trajectory else (2, 4, 6)
    if getattr(args, "scheduled", False):
        conditions = TRAJECTORY[:-1]
    root = args.root
    ctc, whisper = (read_pinned(path, pin) for path, pin in
                    ((root / "ctc/summary.json", args.ctc_sha256), (root / "whisper.json", args.whisper_sha256)))
    a_input, b_input = (root / name for name in ("ctc-input.json", "whisper-input.json"))
    if (ctc["input_sha256"] != digest(a_input) or whisper["catalog_sha256"] != digest(b_input)
            or ctc["aligner_sha256"] != args.aligner_sha256 or whisper["asr_model_sha256"] != args.asr_sha256
            or ctc["device"] != "cpu" or whisper["device"] != "cpu" or whisper["temperature_fallback"]):
        raise ValueError("Both frozen CPU clocks must score every exact acoustic WAV")
    source = read_pinned(b_input, digest(b_input))
    clips = {row["id"]: row for row in source["cases"]}
    if len(clips) != len(source["cases"]) or not clips:
        raise ValueError("Duplicate or missing speech IDs")
    transcripts = {clock: clock_transcripts(receipt, clips, clock)
                   for clock, receipt in (("ctc", ctc), ("whisper", whisper))}
    ctc_rows, whisper_rows = ({row[key]: row for row in receipt["rows"]}
                              for receipt, key in ((ctc, "parent"), (whisper, "id")))
    grouped = {}
    for identifier, clip in clips.items():
        word_anchors = supported_words(clip["text"], ctc_rows[identifier], whisper_rows[identifier])
        samples = inventory(root / clip["file"], clip["waveform_sha256"])
        timings = {index: window(samples, anchor["start_s"] + .012, anchor["end_s"] - .012)
                   for index, anchor in word_anchors.items()}
        case_arms = grouped.setdefault(clip["case"], {})
        if clip[field] in case_arms:
            raise ValueError("Duplicate condition for the same recording")
        case_arms[clip[field]] = {
            "file": clip["file"], "sha256": clip["waveform_sha256"], "text": clip["text"],
            "timings": {index: value for index, value in timings.items() if value is not None},
            "lexical": {clock: {"transcript": results[identifier],
                                "counts": word_error_counts(clip["text"], results[identifier])}
                        for clock, results in transcripts.items()},
        }
    cases = []
    for key, arms in grouped.items():
        if set(arms) != set(conditions):
            raise ValueError(f"Incomplete same-clock solver comparison for {key}")
        shared = set.intersection(*(set(arm["timings"]) for arm in arms.values()))
        for arm in arms.values():
            arm["timings"] = {index: arm["timings"][index] for index in sorted(shared)}
        cases.append({"id": key, "common_voiced_words": len(shared), "arms": arms})
    totals = {}
    for steps in conditions:
        takes = [case["arms"][steps] for case in cases]
        timing = [word for take in takes for word in take["timings"].values()]
        totals[steps] = {"common_voiced_words": len(timing),
                         "median_hnr_db": median(word["hnr_median_db"] for word in timing) if timing else None,
                         "pitch_jumps": sum(word["pitch_jumps_over_three_semitones"] for word in timing),
                         "pitch_jump_opportunities": sum(word["pitch_jump_opportunities"] for word in timing),
                         "word_edits": {clock: sum(take["lexical"][clock]["counts"][0] for take in takes) for clock in transcripts},
                         "reference_words": sum(take["lexical"]["ctc"]["counts"][1] for take in takes)}
    scope = ("Same speech frames and default voice. Compare complete and blockwise E2 on the same sample clock."
             if trajectory and not args.scheduled else "Same speech frames, packet geometry and default voice.")
    write_json(root / ("trajectory-score.json" if trajectory else "solver-score.json"), {
                                            "scope": scope + " Measurements use common independently timed voiced words.",
                                            "source_sha256": source["source_sha256"], "ctc_sha256": args.ctc_sha256,
                                            "whisper_sha256": args.whisper_sha256, "cases": cases, "totals": totals})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    staging, scoring = commands.add_parser("stage"), commands.add_parser("score")
    for command in (staging, scoring):
        mode = command.add_mutually_exclusive_group()
        mode.add_argument("--trajectory", action="store_true", help="Score E2 students and the offline teacher")
        mode.add_argument("--scheduled", action="store_true", help="Score the native three-arm streaming replay")
        command.add_argument("--root", type=Path, required=True)
    staging.add_argument("--source", type=Path, required=True)
    staging.add_argument("--source-sha256", required=True)
    for name in ("ctc", "whisper", "aligner", "asr"):
        scoring.add_argument(f"--{name}-sha256", required=True)
    args = parser.parse_args()
    args.trajectory = args.trajectory or args.scheduled
    if args.action == "stage":
        stage(args.root, args.source, args.source_sha256, trajectory=args.trajectory, scheduled=args.scheduled)
    else:
        score(args)
