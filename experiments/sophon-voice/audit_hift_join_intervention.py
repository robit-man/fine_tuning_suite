"""Separate decoder scheduling effects on PCM without moving the speech clock."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np

from audit_chunk_seams import BANDS, SAMPLE_RATE, envelope, local_prominence, pcm16, step_check
from audit_opening_breath import read_pinned, write_json
from score_e2_packet_lookahead import HOP


ARMS = ("stock", "e2-shifted", "hift-delayed", "both-shifted")
FACTORS = {
    "e2": (("stock", "e2-shifted"), ("hift-delayed", "both-shifted")),
    "hift": (("stock", "hift-delayed"), ("e2-shifted", "both-shifted")),
}
RADIUS = round(.022 * SAMPLE_RATE)
PCM_SCALE = 32768.


def intervention_geometry(row, e2_shift, hift_delay):
    takes = row["takes"]
    samples = row["samples"]
    joins = {}
    for arm in ARMS:
        origin = e2_shift if arm in ("e2-shifted", "both-shifted") else 0
        values = takes[arm]["hift_joins"]
        if takes[arm]["e2_origin_samples"] != origin:
            raise ValueError(f"Wrong E2 origin for {row['id']} {arm}")
        if not values or not all(0 < a < b <= samples for a, b in zip(values, [*values[1:], samples], strict=True)):
            raise ValueError(f"Invalid recorded join positions for {row['id']} {arm}")
        joins[arm] = values
    if joins["stock"] != joins["e2-shifted"] or joins["hift-delayed"] != joins["both-shifted"]:
        raise ValueError("An E2-only intervention must preserve the HiFT clock")
    shifted = set(joins["hift-delayed"])
    stock = [sample for sample in joins["stock"] if sample not in shifted and sample + hift_delay in shifted]
    if not stock:
        raise ValueError("The HiFT intervention did not move any supported joins")
    return joins, stock, [sample + hift_delay for sample in stock]


def position_scores(level, joins):
    midpoints = [(left + right) // 2 for left, right in zip(joins, [*joins[1:], len(level)], strict=True)]
    selected, local = local_prominence(level, joins)
    _, controls = local_prominence(level, midpoints)
    if not selected or not controls:
        raise ValueError("Every fitting clip must have supported joins and controls")
    peaks = [np.max(level[center - RADIUS:center + RADIUS + 1]) for center in selected]
    return {"peak_db": float(np.median(peaks)), "local_db": float(np.median(local)),
            "midpoint_db": float(np.median(controls)),
            "join_minus_midpoint_db": float(np.median(local) - np.median(controls))}


def aligned_delta(before, after, positions):
    difference = (after - before) * PCM_SCALE
    magnitude = np.abs(difference)
    centers = np.asarray(positions)
    step = np.abs(difference[centers] - difference[centers - 1])
    return {
        "changed_samples": int(np.count_nonzero(difference)),
        "total_samples": len(difference),
        "max_abs_pcm_lsb": int(magnitude.max()),
        "rms_pcm_lsb": float(np.sqrt(np.mean(difference**2))),
        "join_step_delta_max_lsb": int(step.max()),
        "join_step_delta_p95_lsb": float(np.percentile(step, 95)),
    }


def score_case(root, row, e2_shift, hift_delay):
    joins, former, moved = intervention_geometry(row, e2_shift, hift_delay)
    waves = {arm: pcm16(root / row["takes"][arm]["file"], row["takes"][arm]["sha256"]) for arm in ARMS}
    if any(len(audio) != row["samples"] for audio in waves.values()):
        raise ValueError("All interventions must preserve PCM length")
    levels = {arm: envelope(audio, BANDS[0]) for arm, audio in waves.items()}
    phase_changes = {}
    slopes = {}
    for factor, pairs in FACTORS.items():
        phase_changes[factor] = []
        for before, after in pairs:
            # Evaluate the same sample positions in both signals. An E2 move
            # cannot turn a new control position into evidence of a HiFT effect.
            fixed_a = position_scores(levels[before], joins[before])
            fixed_b = position_scores(levels[after], joins[before])
            moved_b = position_scores(levels[after], joins[after])
            phase_changes[factor].append({
                "before": before, "after": after,
                "fixed_position_change": {key: fixed_b[key] - value for key, value in fixed_a.items()},
                "follow_join_change": {key: moved_b[key] - value for key, value in fixed_a.items()},
                "paired_pcm": aligned_delta(waves[before], waves[after], former + moved),
            })
    for arm, audio in waves.items():
        ratios = [entry["ratio_to_local_p99"] for entry in step_check(audio, joins[arm])]
        slopes[arm] = {"supported": len(ratios), "above_local_p99": sum(value > 1. for value in ratios),
                       "at_least_twice_local_p99": sum(value >= 2. for value in ratios)}
    return {"id": row["id"], "moved_joins": len(former), "factors": phase_changes, "step_outliers": slopes}


def summarize(rows):
    totals = {}
    for factor in FACTORS:
        pairs = [pair for row in rows for pair in row["factors"][factor]]
        pcm = [pair["paired_pcm"] for pair in pairs]
        summary = {}
        for group in ("fixed_position_change", "follow_join_change"):
            summary[group] = {key: float(np.median([pair[group][key] for pair in pairs])) for key in pairs[0][group]}
        summary.update(pairs=len(pairs), exact_pcm_pairs=sum(row["changed_samples"] == 0 for row in pcm),
                       changed_samples=sum(row["changed_samples"] for row in pcm),
                       total_samples=sum(row["total_samples"] for row in pcm),
                       max_pair_abs_pcm_lsb=max(row["max_abs_pcm_lsb"] for row in pcm),
                       median_pair_rms_pcm_lsb=float(np.median([row["rms_pcm_lsb"] for row in pcm])),
                       max_paired_join_step_delta_lsb=max(row["join_step_delta_max_lsb"] for row in pcm))
        totals[factor] = summary
    return totals


def run(args):
    receipt = read_pinned(args.capture / "summary.json", args.capture_sha256)
    registered = read_pinned(args.panel, receipt["panel_sha256"])
    fitting = {row["id"]: row["text"] for row in registered if (row["split"], row["partition"]) == ("fit", "optimize")}
    if not fitting or fitting != {row["id"]: row["text"] for row in receipt["rows"]} or len(fitting) != len(receipt["rows"]):
        raise ValueError("Use the complete optimizer-only original fitting cohort")
    rows = []
    for item in receipt["rows"]:
        rows.append(score_case(args.capture, item, receipt["e2_shift_frames"] * HOP, receipt["hift_delay_frames"] * HOP))
        print(f"paired {len(rows)}/{len(fitting)} {item['id']}", flush=True)
    counts = {arm: Counter() for arm in ARMS}
    for row in rows:
        for arm, count in counts.items():
            count.update(row["step_outliers"][arm])
    write_json(args.out, {
        "scope": "Independent phase interventions on original-level optimizer-only PCM; no held or calibration input",
        "capture_sha256": args.capture_sha256, "panel_sha256": receipt["panel_sha256"],
        "fitting_clips": len(rows), "moved_joins": sum(row["moved_joins"] for row in rows),
        "step_outliers": counts, "factors": summarize(rows), "rows": rows,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--capture-sha256", required=True)
    parser.add_argument("--panel", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args())
