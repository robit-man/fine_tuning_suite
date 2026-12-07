"""Join measured native cursor decisions to digest-bound opening-word evidence."""

import argparse
from collections import Counter
import math
from pathlib import Path
from statistics import median

from audit_opening_breath import digest, read_pinned, write_json


def expected_advance(logits):
    high = max(logits)
    weights = [math.exp(score - high) for score in logits]
    return sum(index * weight for index, weight in enumerate(weights)) / sum(weights)


def trace_metrics(rows):
    cue = [row for row in rows if row["emitted"] and row["cursor"] == 0]
    lexical = [row for row in rows if row["emitted"] and row["cursor"] == 1]
    if not cue or cue[-1]["next_cursor"] <= 0:
        raise ValueError("the trace has no completed opening event")
    handoff = cue[-1]
    forced = []
    for frame in cue + lexical:
        fractional = frame["progress"] + expected_advance(frame["advance_logits"])
        planned = min(frame["limit"] - 1, int(fractional))
        if frame["next_cursor"] != planned:
            if (frame["next_cursor"] != planned + 1 or fractional >= planned + .99999
                    or frame["next_progress"] != frame["next_cursor"] or frame["next_dwell"] != 0):
                raise ValueError(f"cannot explain measured progress at frame {frame['frame']}")
            forced.append(frame["frame"])
    return {
        "event_frames": len(cue), "lexical_frames": len(lexical), "skipped_first_lexical_cursor": not lexical,
        "handoff_expected_advance": expected_advance(handoff["advance_logits"]),
        "handoff_lexical_progress": handoff["next_progress"] - 1,
        "lexical_expected_advance_median": median(expected_advance(row["advance_logits"]) for row in lexical)
        if lexical else None,
        "event_dwell_limit_forced": handoff["frame"] in forced,
        "lexical_dwell_limit_forced": bool(lexical and lexical[-1]["frame"] in forced),
    }


def word_outcome(arm):
    labels = (arm["ctc"]["status"], arm["whisper"]["status"])
    if labels == ("first_word",) * 2:
        return "both_first"
    if labels == ("first_word_unrecovered",) * 2:
        return "both_missed"
    return "mixed"


def run(args):
    measured = read_pinned(args.frames / "manifest.json", args.frames_sha256)
    prior = read_pinned(args.reference_frames, args.reference_frames_sha256)
    audio = read_pinned(args.audio, args.audio_sha256)
    lexical = read_pinned(args.lexical, args.lexical_sha256)
    for key in ("panel_sha256", "audit_sha256", "source_revision", "voice_sha256", "seed", "cases"):
        if measured[key] != prior[key] or measured[key] != audio[key]:
            raise ValueError(f"trace archive differs from the baseline at {key}")
    if audio["frame_manifest_sha256"] != args.reference_frames_sha256:
        raise ValueError("native audio refers to another frame capture")
    scored = {row["id"]: row for row in lexical["rows"]}
    rendered = {row["id"]: row for row in audio["rows"]}
    if not set(measured["rows"]) == set(prior["rows"]) == set(scored) == set(rendered):
        raise ValueError("frame and opening-word receipts cover different requests")
    verified = 0
    rows = []
    for case, variants in measured["rows"].items():
        reference = scored[case]
        for name, result in variants.items():
            control = prior["rows"][case][name]
            if (digest(args.frames / result["file"]) != result["sha256"] or result["sha256"] != control["sha256"]
                    or result["post_step_cursors"] != control["post_step_cursors"]):
                raise ValueError(f"instrumentation changed graph output for {case}/{name}")
            trace = result["advance_trace"]
            if ([frame["frame"] for frame in trace] != list(range(len(trace)))
                    or [frame["next_cursor"] for frame in trace[:-1]] != result["post_step_cursors"]
                    or not all(frame["emitted"] for frame in trace[:-1]) or trace[-1]["emitted"]):
                raise ValueError(f"native trace lost its frame clock for {case}/{name}")
            arm = reference["arms"][name]
            if arm["waveform_sha256"] != rendered[case]["arms"][name]["sha256"]:
                raise ValueError(f"recognized waveform differs from the archived render for {case}/{name}")
            verified += 1
            if reference["role"] == "breath":
                rows.append({"case": case, "partition": reference["partition"], "arm": name,
                             "word_outcome": word_outcome(arm), **trace_metrics(trace)})
    grouped = {}
    for name in next(iter(measured["rows"].values())):
        items = [row for row in rows if row["arm"] == name]
        groups = grouped[name] = {}
        for cohort in ("all", "both_first", "both_missed", "mixed"):
            subset = [row for row in items if cohort == "all" or row["word_outcome"] == cohort]
            if subset:
                medians = ("event_frames", "lexical_frames", "handoff_expected_advance", "handoff_lexical_progress",
                           "lexical_expected_advance_median")
                groups[cohort] = {
                    "cases": len(subset),
                    "outcomes": dict(Counter(row["word_outcome"] for row in subset)),
                    **{f"median_{key}": median(values) if (values := [row[key] for row in subset
                                                                     if row[key] is not None]) else None
                       for key in medians},
                    **{key: sum(row[key] for row in subset) for key in (
                        "skipped_first_lexical_cursor", "event_dwell_limit_forced", "lexical_dwell_limit_forced")},
                }
    write_json(args.out, {"frame_and_cursor_parity": verified, "groups": grouped, "rows": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frames", "reference-frames", "audio", "lexical"):
        parser.add_argument(f"--{name}", required=True, type=Path)
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args())
