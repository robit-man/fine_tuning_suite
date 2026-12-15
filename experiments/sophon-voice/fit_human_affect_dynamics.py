"""Fit gain-invariant level variation from the same words in original human takes."""

from argparse import ArgumentParser
from hashlib import sha256
import os
from pathlib import Path
from statistics import median

import numpy as np

from audit_opening_breath import digest, read_pinned, words, write_json
from fit_fixed_effort_decoder import word_spans
from fit_human_affect_pitch import omitted_readers
from fit_robust_affect_pitch import review
from fit_waveform_vocal_effort import decode, RATE


HOP = 240
WINDOW = 480
AXES = ("word_to_word_level_log_ratio", "within_word_level_log_ratio")


def level_track(pcm):
    """Return centered 20 ms PCM RMS observations at 10 ms intervals."""
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(pcm, WINDOW // 2), WINDOW)[::HOP]
    powers = np.mean(np.square(frames), axis=1)
    return np.arange(len(powers)) * HOP / RATE, 10. * np.log10(np.maximum(powers, 1e-12))


def word_levels(times, levels, spans):
    by_word = {}
    for ident, span in spans.items():
        samples = levels[(times >= span["start_s"] + WINDOW / (2 * RATE))
                         & (times < span["end_s"] - WINDOW / (2 * RATE))]
        if len(samples) >= 4:
            low, center, high = np.quantile(samples, [.10, .50, .90])
            by_word[ident] = float(center), float(high - low)
    return by_word


def contrasts(neutral, directed):
    shared = sorted(neutral.keys() & directed.keys())
    levels, internal = [], []
    for arm in (neutral, directed):
        if len(shared) >= 3:
            low, high = np.quantile([arm[key][0] for key in shared], [.10, .90])
            levels.append(float(high - low))
        if shared:
            internal.append(median(arm[key][1] for key in shared))
    result = {"matched_word_dynamics": len(shared)}
    for axis, ranges in zip(AXES, (levels, internal), strict=True):
        result[axis] = float(np.log(ranges[1] / ranges[0])) if ranges and min(ranges) >= .5 else None
    result["neutral_level_ranges_db"] = {axis: ranges[0] if ranges else None
                                         for axis, ranges in zip(AXES, (levels, internal), strict=True)}
    return result


def fit(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Human level fitting requires an explicit CPU scope")
    registration = read_pinned(args.registration, args.registration_sha256)
    catalog = read_pinned(args.registration.parent / "ctc-input.json", registration["ctc_input_sha256"])["review"]
    evidence = read_pinned(args.ctc, args.ctc_sha256)
    if (evidence["input_sha256"] != registration["ctc_input_sha256"] or evidence["aligner_sha256"] != args.aligner_sha256
            or evidence["device"] != "cpu"):
        raise ValueError("The level fit requires the original registered CPU alignment")
    observations = {row["parent"]: row for row in evidence["rows"]}
    if observations.keys() != {row["parent"] for row in catalog} or len(observations) != len(evidence["rows"]):
        raise ValueError("Every registered PCM needs its original corresponding word clock")
    takes = {row[arm] for row in registration["pairs"] for arm in ("neutral", "directed")}
    measures = {}
    for item in catalog:
        ident = item["parent"]
        if ident not in takes:
            continue
        take, clock = item["playback"], observations[ident]
        raw = Path(take["file"]).read_bytes()
        if sha256(raw).hexdigest() != take["sha256"] or clock["hash"] != take["sha256"] or ident in measures:
            raise ValueError("A human dynamics waveform or word clock changed")
        spans = word_spans(words(item["annotation"]), clock)
        measures[ident] = word_levels(*level_track(decode(raw).numpy()), spans)
        print(f"Affect dynamics recordings {len(measures)}/{len(takes)} {ident}", flush=True)
    if measures.keys() != takes:
        raise ValueError("Measure all original human neutral and directed takes")
    rows = [{**pair, **contrasts(measures[pair["neutral"]], measures[pair["directed"]])} for pair in registration["pairs"]]
    styles = {}
    for style in registration["styles"]:
        group = [row for row in rows if row["style"] == style]
        styles[style] = {axis: review(group, axis, omitted_readers(group, registration["voices"], axis)["folds"]) for axis in AXES}
    write_json(args.out, {"scope": "Relative within-word and between-word loudness dynamics on original human readings",
                          "registration_sha256": args.registration_sha256, "ctc_sha256": args.ctc_sha256,
                          "source_code_sha256": digest(Path(__file__)), "recordings": len(measures), "pairs": len(rows),
                          "styles": styles, "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("registration", "ctc", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("registration", "ctc", "aligner"):
        parser.add_argument(f"--{name}-sha256", required=True)
    fit(parser.parse_args())
