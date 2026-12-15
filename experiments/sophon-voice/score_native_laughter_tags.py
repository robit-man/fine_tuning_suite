"""Compare speech-laughter span markup and point cues on the exact same words."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import median

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, words, write_json
from compare_native_expression import measured, read_clocks
from fit_contextual_speech_laugh import Evidence
from score_point_cue_rehearsal import load_capture


def paired_scores(rows, code):
    cohort = [row for row in rows if code in row["arms"]]
    loss = Counter()
    gain = Counter()
    for row in cohort:
        candidate = row["arms"][code]["word_edits"]
        plain = row["arms"]["plain"]["word_edits"]
        for clock in candidate:
            loss[clock] += candidate[clock] > plain[clock]
            gain[clock] += candidate[clock] < plain[clock]
    return dict(
        count=len(cohort),
        words=sum(r["words"] for r in cohort),
        exact=sum(r["arms"][code]["exact"] for r in cohort),
        word_edits={
            k: sum(r["arms"][code]["word_edits"][k] for r in cohort)
            for k in ("ctc", "whisper")
        },
        worsened=loss,
        improved=gain,
        clip_screen_higher=sum(
            r["arms"][code]["clip_screen_delta"] > 0 for r in cohort
        ),
        median_duration_delta_s=median(
            r["arms"][code]["duration_delta_s"] for r in cohort
        ),
        supported_span=sum(
            r["arms"][code].get("bounded_words") is not None for r in cohort
        ),
    )


def compare(args):
    plan, takes = load_capture(args)
    audio_dir = args.audio_index.parent
    ctc, whisper = read_clocks(audio_dir, takes)
    evidence_plan = read_pinned(args.evidence, args.evidence_sha256)
    acoustic = Evidence(evidence_plan)
    prior = read_pinned(args.repeat, args.repeat_sha256)
    prior_hashes = {row["id"]: row["sha256"] for row in prior["rows"]}
    cases = {
        r["id"]: dict(id=r["id"], words=len(words(r["text"])), arms={})
        for r in plan["cases"]
    }
    for request in plan["requests"]:
        key, arm, family = request["id"], request["arm"], request["case"]
        take = takes[key]
        row = measured(take, audio_dir, ctc[key], whisper[key], take["word_index"])
        row["clip_screen"] = acoustic.get(audio_dir, take["path"], take["sha256"])[1]
        if arm in {"point", "plain"}:
            row["repeat_identical"] = take["sha256"] == prior_hashes[key]
        else:
            a, b = take["word_index"], take["word_end"]
            spans = supported_words(take["reference"], ctc[key], whisper[key])
            if row["exact"] and b > a and set(range(a, b)) <= spans.keys():
                row["bounded_words"] = dict(
                    first=a,
                    last=b - 1,
                    start_s=spans[a]["start_s"],
                    end_s=spans[b - 1]["end_s"],
                )
        cases[family]["arms"][arm] = row
    all_rows = list(cases.values())
    for row in all_rows:
        baseline = row["arms"]["plain"]
        for take in row["arms"].values():
            take["clip_screen_delta"] = take["clip_screen"] - baseline["clip_screen"]
            take["duration_delta_s"] = take["duration_s"] - baseline["duration_s"]
    span_rows = [row for row in all_rows if "span-three" in row["arms"]]
    repeat = {
        arm: sum(row["arms"][arm]["repeat_identical"] for row in all_rows)
        for arm in ("plain", "point")
    }
    write_json(
        args.out,
        dict(
            scope="Training-script tag comparison. Clip scores cannot establish where laughter and words overlap.",
            plan_sha256=args.plan_sha256,
            audio_index_sha256=args.audio_index_sha256,
            word_clock_receipt=digest(audio_dir / "clock-evidence.sha256"),
            repeat_identical=repeat,
            shared_span_cohort={
                arm: paired_scores(span_rows, arm)
                for arm in ("plain", "point", "span-three", "span-tail")
            },
            all_point_cohort={
                arm: paired_scores(all_rows, arm) for arm in ("plain", "point")
            },
            rows=all_rows,
        ),
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("plan", "audio-index", "evidence", "repeat", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("plan", "audio-index", "evidence", "repeat"):
        cli.add_argument(f"--{name}-sha256", required=True)
    compare(cli.parse_args())
