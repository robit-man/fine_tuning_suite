"""Measure the coverage and direction of original later-boundary timing contrasts."""

from argparse import ArgumentParser
from pathlib import Path
import re
from statistics import median

from audit_opening_breath import read_pinned, write_json
from fit_native_segment_pause import CLOCKS, keyed_word_spans, observed_targets
from training_suite.evals.transcription import word_error_rate


def summarize(measured, missing):
    return {
        "attempts": len(measured) + len(missing),
        "measured_by_both": len(measured),
        "same_direction": sum(delta_direction(row["target"]["ctc"]["delta_s"])
                              == delta_direction(row["target"]["whisper"]["delta_s"]) for row in measured),
        "median_delta_ms": {
            clock: round(median(row["target"][clock]["delta_s"] for row in measured) * 1000, 3) if measured else None
            for clock in CLOCKS
        },
    }


def delta_direction(seconds):
    # Subtracting two floating-point word times can leave a tiny nonzero value for an exact clock tie.
    milliseconds = round(seconds * 1000)
    return (milliseconds > 0) - (milliseconds < 0)


def score(args):
    manifest, ctc, whisper = (read_pinned(getattr(args, name), getattr(args, f"{name}_sha256"))
                              for name in ("manifest", "ctc", "whisper"))
    if ctc["input_sha256"] != args.manifest_sha256 or whisper["ctc_sha256"] != args.ctc_sha256:
        raise ValueError("The independent clocks do not bind the same source manifest")
    measured, missing = observed_targets(manifest, keyed_word_spans(manifest, ctc, whisper))
    scopes = {"first": lambda row: row["boundary"]["number"] == 0, "later": lambda row: row["boundary"]["number"] > 0}
    positions = {key: summarize(list(filter(predicate, measured)), list(filter(predicate, missing)))
                 for key, predicate in scopes.items()}
    styles = sorted({row["style"] for row in manifest["pairs"]})
    by_style = {style: summarize([row for row in measured if row["style"] == style],
                                 [row for row in missing if row["style"] == style]) for style in styles}
    original = {row["parent"]: row for row in manifest["review"]}
    recognition = {}
    for clock, evidence, field in (("ctc", ctc, "decoded"), ("whisper", whisper, "transcript")):
        recognition[clock] = []
        for row in evidence["rows"]:
            key = row["parent"]
            reference = original[key]["annotation"]
            count = len(re.findall(r"\w+", reference.casefold()))
            hypothesis = row.get(field)
            edits = round(word_error_rate(reference, hypothesis) * count) if hypothesis is not None else None
            recognition[clock].append({"recording": key, "reference_words": count, "edits": edits})
    write_json(args.out, {
        "scope": "One reader with matched recorded delivery. Original utterance audio and independent word timing.",
        "inputs": {name: getattr(args, f"{name}_sha256") for name in ("manifest", "ctc", "whisper")},
        "recordings": len(original), "paired_takes": len(manifest["pairs"]),
        "position_summary": positions, "style_summary": by_style,
        "recognition": recognition, "measured": measured, "missing": missing,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("manifest", "ctc", "whisper"):
        parser.add_argument(f"--{name}", type=Path, required=True)
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    score(parser.parse_args())
