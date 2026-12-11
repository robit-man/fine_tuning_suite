"""Measure output gain, cross-axis isolation and retention on the frozen optimizer checks."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_axis_response import measurements
from score_native_pitch_range import sources


LEVEL = "relative_power_db"
PITCH = "relative_pitch_semitones"


def distance(item, anchor, axis):
    if item[axis] is None or anchor[axis] is None:
        return None
    return item[axis] - anchor[axis]


def score(args):
    capture = sources(args)
    recognition = read_pinned(args.recognition, args.recognition_sha256)
    recognized = {(row["case"], row["arm"]): row for row in recognition["rows"]}
    expected = {(case["id"], arm): wave["sha256"] for case in capture["rows"] for arm, wave in case["arms"].items()}
    if (recognition["capture_sha256"] != args.capture_sha256 or recognition["plan_sha256"] != args.plan_sha256
            or {key: row["waveform_sha256"] for key, row in recognized.items()} != expected
            or len(recognized) != len(recognition["rows"])):
        raise ValueError("Output gain scoring requires independent recognition of every registered waveform")
    acoustic = measurements(args, capture)

    tests = capture["probe_controls"]
    direct = sorted((name for name, (gain, pitch) in tests.items() if not pitch and gain), key=lambda key: tests[key][0])
    full_order = sorted([*direct, "stock"], key=lambda key: tests[key][0])
    level_rows = {arm: [] for arm in direct}
    pairs = {"down": [], "up": []}
    ordered_steps = 0
    for case in capture["rows"]:
        name = case["id"]
        stock = acoustic[name, "stock"]
        stock_words = recognized[name, "stock"]
        levels = [acoustic[name, arm][LEVEL] for arm in full_order]
        ordered_steps += sum(high > low for low, high in zip(levels, levels[1:]))
        for arm in direct:
            take, words = acoustic[name, arm], recognized[name, arm]
            change = distance(take, stock, LEVEL)
            pitch_drift = distance(take, stock, PITCH)
            level_rows[arm].append({"id": name, "requested_db": tests[arm][0], "relative_level_delta_db": change,
                                    "pitch_delta_semitones": pitch_drift,
                                    "word_edits_delta": words["word_edits"] - stock_words["word_edits"],
                                    "limited_samples": case["arms"][arm]["limited_samples"]})
        for sign in pairs:
            old, new = f"compensated-{sign}", f"pcm-pitch-{sign}"
            previous, candidate = acoustic[name, old], acoustic[name, new]
            pitch_before = distance(previous, stock, PITCH)
            pitch_after = distance(candidate, stock, PITCH)
            direction = tests[new][1]
            words_before, words_after = recognized[name, old], recognized[name, new]
            pairs[sign].append({"id": name, "commanded_pitch": direction,
                                "previous_level_drift_db": distance(previous, stock, LEVEL),
                                "candidate_level_drift_db": distance(candidate, stock, LEVEL),
                                "pitch_delta_before": pitch_before, "pitch_delta_after": pitch_after,
                                "word_edits_before": words_before["word_edits"], "word_edits_after": words_after["word_edits"],
                                "clone_change": words_after["baked_voice_cosine"] - words_before["baked_voice_cosine"],
                                "limited_samples": case["arms"][new]["limited_samples"]})

    reports = {}
    for arm, rows in level_rows.items():
        matches = [row for row in rows if row["pitch_delta_semitones"] is not None]
        reports[arm] = {"registered": len(rows), "move_in_direction": sum(row["requested_db"] * row["relative_level_delta_db"] > 0 for row in rows),
                        "median_level_delta_db": median(row["relative_level_delta_db"] for row in rows),
                        "median_absolute_level_error_db": median(abs(row["requested_db"] - row["relative_level_delta_db"]) for row in rows),
                        "pitch_comparable": len(matches),
                        "median_absolute_pitch_delta_semitones": median(abs(row["pitch_delta_semitones"]) for row in matches) if matches else None,
                        "word_edits_delta": sum(row["word_edits_delta"] for row in rows),
                        "clips_with_limiter": sum(row["limited_samples"] > 0 for row in rows)}

    combined = pairs["down"] + pairs["up"]
    result = {}
    for sign, rows in (pairs | {"combined": combined}).items():
        deltas = [abs(row["candidate_level_drift_db"]) - abs(row["previous_level_drift_db"]) for row in rows]
        pitch = [row for row in rows if row["pitch_delta_before"] is not None and row["pitch_delta_after"] is not None]
        result[sign] = {"registered": len(rows), "lower_level_drift": sum(delta < 0 for delta in deltas),
                        "median_paired_level_drift_change_db": median(deltas), "pitch_comparable": len(pitch),
                        "pitch_direction_before": sum(row["pitch_delta_before"] * row["commanded_pitch"] > 0 for row in pitch),
                        "pitch_direction_after": sum(row["pitch_delta_after"] * row["commanded_pitch"] > 0 for row in pitch),
                        "median_paired_pitch_absolute_error_change": median(
                            abs(row["pitch_delta_after"] - row["commanded_pitch"]) -
                            abs(row["pitch_delta_before"] - row["commanded_pitch"]) for row in pitch) if pitch else None,
                        "word_edits_before": sum(row["word_edits_before"] for row in rows),
                        "word_edits_after": sum(row["word_edits_after"] for row in rows),
                        "median_paired_clone_cosine_delta": median(row["clone_change"] for row in rows),
                        "clips_with_limiter": sum(row["limited_samples"] > 0 for row in rows)}
    joint = result["combined"]
    admit = (ordered_steps == len(capture["rows"]) * len(direct)
             and joint["lower_level_drift"] > joint["registered"] / 2
             and joint["median_paired_level_drift_change_db"] < 0
             and joint["pitch_comparable"] > 0
             and joint["pitch_direction_after"] >= joint["pitch_direction_before"]
             and joint["median_paired_pitch_absolute_error_change"] <= .1
             and joint["word_edits_after"] <= joint["word_edits_before"])
    write_json(args.out, {"scope": "Post-vocoder output gain with original optimizer word windows",
                          "capture_sha256": args.capture_sha256, "plan_sha256": args.plan_sha256,
                          "recognition_sha256": args.recognition_sha256, "scorer_sha256": digest(Path(__file__)),
                          "stock_exact": len(capture["rows"]), "direct_level": reports, "ordered_steps": ordered_steps,
                          "registered_steps": len(capture["rows"]) * len(direct), "pitch_pairs": result,
                          "admit_for_independent_replay": admit, "level_rows": level_rows, "paired_rows": pairs})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("capture", "plan", "recognition", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("capture-sha256", "plan-sha256", "recognition-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--workers", type=int, default=4)
    score(parser.parse_args())
