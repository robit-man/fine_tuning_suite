"""Compare pacing word clocks on identical original recordings."""

from argparse import ArgumentParser
from pathlib import Path
import re
from statistics import median

from audit_opening_breath import read_pinned, words, write_json
from fit_native_segment_pause import gap_at, keyed_word_spans
from prepare_talker_word_alignment import anchors_on_reference
from training_suite.evals.transcription import word_error_rate


def read_source(entry):
    return read_pinned(Path(entry["path"]), entry["sha256"])


def summarize(rows):
    scores = {}
    lag = [row for row in rows if row["original_zero_gap_disagreement"]]
    for name in ("ctc", "whisper", "whisper-vad"):
        comparable = [row for row in rows if all(row["gap_seconds"][clock] is not None for clock in ("parakeet", name))]
        differences = [abs(row["gap_seconds"][name] - row["gap_seconds"]["parakeet"]) * 1000 for row in comparable]
        scores[name] = {"compared_with_parakeet": len(comparable),
                        "median_difference_ms": round(median(differences), 3) if differences else None}
    lag_summary = {}
    for name in ("parakeet", "whisper-vad"):
        timed = [row["gap_seconds"][name] for row in lag if row["gap_seconds"][name] is not None]
        lag_summary[name] = {"measured": len(timed), "at_least_250_ms": sum(gap >= .250 for gap in timed),
                             "median_gap_ms": round(median(timed) * 1000, 3) if timed else None}
    paired = [row for row in rows if all(row["gap_seconds"][name] is not None for name in ("parakeet", "whisper", "whisper-vad"))]
    paired_distance = {name: round(median(abs(row["gap_seconds"][name] - row["gap_seconds"]["parakeet"])
                                        for row in paired) * 1000, 3) if paired else None
                       for name in ("whisper", "whisper-vad")}
    return {"boundaries": len(rows), "compared_with_parakeet": scores, "original_zero_gap_disagreements": len(lag),
            "diagnostic_gaps_at_disagreements": lag_summary, "common_whisper_comparisons": len(paired),
            "common_whisper_parakeet_median_difference_ms": paired_distance}


def compare(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    diagnostics = {}
    for name, source, pin in (("parakeet", args.parakeet, args.parakeet_sha256),
                              ("whisper-vad", args.whisper_vad, args.whisper_vad_sha256)):
        receipt = read_pinned(source, pin)
        if receipt["engine"] != name or receipt["plan_sha256"] != args.plan_sha256:
            raise ValueError("The diagnostic records must bind the frozen recording plan")
        by_parent = {(row["cohort"], row["parent"]): row for row in receipt["rows"]}
        if len(by_parent) != len(receipt["rows"]):
            raise ValueError("Duplicate diagnostic recording identity")
        diagnostics[name] = by_parent
    boundaries, transcripts, all_parents = [], [], set()
    for cohort, entry in plan["sources"].items():
        manifest = read_source(entry)
        ctc, whisper = (read_source(entry[name]) for name in ("ctc", "whisper"))
        clocks = keyed_word_spans(manifest, ctc, whisper)
        for source in manifest["review"]:
            key = source["parent"]
            identity = (cohort, key)
            if identity in all_parents:
                raise ValueError("Duplicate original recording identity")
            all_parents.add(identity)
            original = source["annotation"]
            reference = words(original)
            clocks_for_file = dict(clocks[key])
            counts = {}
            for name, records in diagnostics.items():
                row = records[identity]
                if row["sha256"] != source["playback"]["sha256"]:
                    raise ValueError("Diagnostic recognition used different PCM")
                spans = [{**span, "word": word, "posterior_mean": 1.}
                         for span in row["spans"] for word in words(span["word"])]
                clocks_for_file[name] = anchors_on_reference(reference, {"word_spans": spans})
                counts[name] = round(word_error_rate(original, row["transcript"]) * len(re.findall(r"\w+", original.casefold())))
            if diagnostics["parakeet"][identity]["resampled_sha256"] != diagnostics["whisper-vad"][identity]["resampled_sha256"]:
                raise ValueError("The two diagnostic models received different resampled audio")
            transcripts.append({"cohort": cohort, "parent": key, "word_edits": counts})
            for cut in source["boundaries"]:
                values = {name: gap_at(anchors, cut["right_word"]) for name, anchors in clocks_for_file.items()}
                lag = (values["ctc"] is not None and values["ctc"] >= .250
                       and values["whisper"] is not None and values["whisper"] <= .001)
                boundaries.append({"cohort": cohort, "parent": key, "boundary": cut, "gap_seconds": values,
                                   "original_zero_gap_disagreement": lag})
    if any(all_parents != set(receipt) for receipt in diagnostics.values()):
        raise ValueError("The diagnostic reports contain unregistered recordings")
    write_json(args.out, {
        "scope": "Timing diagnosis on original recorded speech. Parakeet is an independent clock with its own errors.",
        "inputs": {name: getattr(args, f"{name}_sha256") for name in ("plan", "parakeet", "whisper_vad")},
        "summary": {cohort: summarize([row for row in boundaries if row["cohort"] == cohort])
                    for cohort in plan["sources"]},
        "all": summarize(boundaries), "transcripts": transcripts, "boundaries": boundaries,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("plan", "parakeet", "whisper-vad"):
        parser.add_argument(f"--{name}", type=Path, required=True)
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    compare(parser.parse_args())
