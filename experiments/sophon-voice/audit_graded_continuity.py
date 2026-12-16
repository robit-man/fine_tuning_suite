"""Measure packet continuity on the stock or remapped native decoder clock."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from audit_chunk_seams import BANDS, envelope, local_prominence, pcm16, step_check
from audit_opening_breath import digest, read_pinned, write_json
from classify_grade_training_replay import CLOCK_FIELDS
from probe_native_cadence_pcm import DECODER_CHUNK_FRAMES, HOP, packet_boundaries


GRADES = ("light", "strong")
COHORTS = ("original", "additional")


def measure(pcm, cuts, midpoints=None):
    if midpoints is None:
        midpoints = [cut + DECODER_CHUNK_FRAMES * HOP // 2 for cut in cuts]
    results = {}
    for band in BANDS:
        near = envelope(pcm, band)
        _, on_clock = local_prominence(near, cuts)
        _, between = local_prominence(near, midpoints)
        results[f"{band[0]}-{band[1]}"] = {"boundaries": len(on_clock), "between": len(between),
                                           "median_boundary_db": float(np.median(on_clock)) if on_clock else None,
                                           "median_between_db": float(np.median(between)) if between else None}
    steps = step_check(pcm, cuts)
    return {"steps": [item["ratio_to_local_p99"] for item in steps], "bands": results}


def actual_joins(pcm, cuts):
    if not all(0 < left < right <= len(pcm) for left, right in zip(cuts, [*cuts[1:], len(pcm)])):
        raise ValueError("Recorded packet offsets must advance inside the emitted native PCM")
    midpoints = [(left + right) // 2 for left, right in zip(cuts, [*cuts[1:], len(pcm)])]
    return measure(pcm, cuts, midpoints)


def audit(args):
    read_pinned(args.root / "development-decision.json", args.decision_sha256)
    rows, sources = [], {}
    mapped_packet_clock = False
    for cohort in COHORTS:
        folder = args.root / cohort
        score = folder / "held-verdict.json"
        sealed = read_pinned(score, digest(score))
        sources[cohort] = {"score_sha256": digest(score), "capture_sha256": sealed["capture_sha256"]}
        native = read_pinned(folder / "held/summary.json", sealed["capture_sha256"])
        takes = {row["id"]: row for row in native["rows"]}
        for case in sealed["rows"]:
            control_path = case["arms"]["stock"]
            control = takes[control_path["id"]]
            stock = pcm16(folder / "held" / f"{control['id']}.wav", control_path["sha256"])
            packet_boundaries(control["native_decoder_batches"], len(stock))
            cuts = list(range(DECODER_CHUNK_FRAMES * HOP, len(stock), DECODER_CHUNK_FRAMES * HOP))
            recorded_cuts = control.get("vocoder_joins")
            stock_metrics = measure(stock, cuts) if recorded_cuts is None else actual_joins(stock, recorded_cuts)
            for grade in GRADES:
                selected = case["arms"][grade]
                take = takes[selected["id"]]
                source_clock = CLOCK_FIELDS if recorded_cuts is None else (
                    key for key in CLOCK_FIELDS if key != "replay_samples")
                if args.fresh_native and (recorded_cuts is None or take["tagged_text"] != control["tagged_text"]):
                    raise ValueError("Fresh native timing requires the same registered text and both emitted packet clocks")
                if not args.fresh_native and any(take[key] != control[key] for key in source_clock):
                    raise ValueError("Continuity evaluation must share the archived Talker and E2 schedule")
                changed = pcm16(folder / "held" / f"{take['id']}.wav", selected["sha256"])
                if recorded_cuts is None:
                    if len(changed) != len(stock):
                        raise ValueError("A same-clock grade changed its PCM duration")
                    metrics = measure(changed, cuts)
                else:
                    if not args.fresh_native and take.get("cadence_amount", 0.) == 0. and take["vocoder_joins"] != recorded_cuts:
                        raise ValueError("A fixed-timing grade changed the recorded decoder joins")
                    mapped_packet_clock = True
                    metrics = actual_joins(changed, take["vocoder_joins"])
                rows.append({"id": case["id"], "cohort": cohort, "grade": grade, "stock": stock_metrics,
                             "candidate": metrics, "wav_sha256": selected["sha256"]})
    summary = {}
    for grade in GRADES:
        selected = [row for row in rows if row["grade"] == grade]
        steps = [[step for row in selected for step in row[arm]["steps"]] for arm in ("stock", "candidate")]
        if not mapped_packet_clock and len(steps[0]) != len(steps[1]):
            raise ValueError("Different packet denominators in the compared arms")
        bands = {}
        for band in selected[0]["stock"]["bands"]:
            comparison = [(row["stock"]["bands"][band], row["candidate"]["bands"][band]) for row in selected]
            usable = [pair for pair in comparison if all(arm["between"] and arm["boundaries"] for arm in pair)]
            contrasts = [[arm["median_boundary_db"] - arm["median_between_db"] for arm in pair] for pair in usable]
            bands[band] = {"measurable_cases": len(contrasts),
                           "median_clock_minus_between_db": np.median(contrasts, axis=0).tolist() if contrasts else None}
        matched = ({"stock_candidate_packet_joins": list(map(len, steps))} if mapped_packet_clock
                   else {"matched_packet_joins": len(steps[0])})
        summary[grade] = {"cases": len(selected), **matched,
                          "stock_candidate_step_p95": [float(np.quantile(arm, .95)) if arm else None for arm in steps],
                          "low_band_prominence": bands}
    scope = ("Original-level PCM diagnostic at recorded decoder joins and local packet midpoints" if mapped_packet_clock
             else "Original-level PCM diagnostic at nominal 320 ms positions and half-packet offsets")
    write_json(args.out, {"scope": scope,
                          "decision_sha256": args.decision_sha256, "sources": sources, "summary": summary, "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--decision-sha256", required=True)
    parser.add_argument("--fresh-native", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    audit(parser.parse_args())
