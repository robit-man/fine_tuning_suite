"""Measure and fit local pitch response through the original HiFT waveform path."""

from argparse import ArgumentParser
import math
import os
from pathlib import Path
from statistics import median

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_axis_response import measurements


def pitch_delta(after, before):
    if after is None or before is None:
        return None
    return 12 * math.log2(after / before)


def measure_probes(args, capture, *, max_pitch_hz=475):
    evidence = measurements(args, capture, detailed=True, max_pitch_hz=max_pitch_hz)
    rows = []
    for case in capture["rows"]:
        name = case["id"]
        baseline = evidence[name, "stock"]
        for arm, mode in capture["pitch_modes"].items():
            if arm == "stock":
                continue
            measured = evidence[name, arm]
            target_pitch = pitch_delta(measured["target"]["median_pitch_hz"], baseline["target"]["median_pitch_hz"])
            neighbor_pitch = pitch_delta(measured["neighbors"]["median_pitch_hz"], baseline["neighbors"]["median_pitch_hz"])
            relative = target_pitch - neighbor_pitch if target_pitch is not None and neighbor_pitch is not None else None
            rows.append({"case": name, "arm": arm, "mode": mode, "optimizer_check": case["optimizer_check"],
                         "commanded_semitones": capture["probe_controls"][arm][1], "target_pitch_delta": target_pitch,
                         "neighbor_pitch_delta": neighbor_pitch, "relative_pitch_delta": relative,
                         "target_level_delta": measured["target"]["power_dbfs"] - baseline["target"]["power_dbfs"],
                         "relative_level_delta": measured["contrast"]["relative_power_db"] - baseline["contrast"]["relative_power_db"]})
    return rows


def summarize(rows, fitted=None):
    scorable = [row for row in rows if row["relative_pitch_delta"] is not None]
    neighbors = [abs(row["neighbor_pitch_delta"]) for row in rows if row["neighbor_pitch_delta"] is not None]
    ordered = {row["case"]: [] for row in rows}
    for row in scorable:
        ordered[row["case"]].append((row["commanded_semitones"], row["relative_pitch_delta"]))
    comparable = [sorted(takes) for takes in ordered.values() if len(takes) == 2]
    result = {"registered": len(rows), "scorable": len(scorable),
              "same_sign": sum(row["relative_pitch_delta"] * row["commanded_semitones"] > 0 for row in scorable),
              "paired_scorable": len(comparable),
              "paired_down_below_stock_below_up": sum(down < 0 < up for (_, down), (_, up) in comparable),
              "median_relative_gain": median(row["relative_pitch_delta"] / row["commanded_semitones"] for row in scorable) if scorable else None,
              "median_neighbor_pitch_movement": median(neighbors) if neighbors else None,
              "median_relative_level_movement": median(abs(row["relative_level_delta"]) for row in rows),
              "median_absolute_pitch_error_without_control": median(abs(row["commanded_semitones"]) for row in scorable) if scorable else None,
              "median_absolute_pitch_error": median(abs(row["relative_pitch_delta"] - row["commanded_semitones"]) for row in scorable) if scorable else None}
    if fitted is not None and scorable:
        residual = [abs(row["relative_pitch_delta"] - fitted * row["commanded_semitones"]) for row in scorable]
        result["frozen_linear_response_median_error"] = median(residual)
        result["zero_linear_response_median_error"] = median(abs(row["relative_pitch_delta"]) for row in scorable)
    return result


def paired_compensation(rows, selected_mode, candidate_mode="compensated"):
    nominal = {(row["case"], row["commanded_semitones"]): row for row in rows if row["mode"] == selected_mode}
    changed = {(row["case"], row["commanded_semitones"]): row for row in rows if row["mode"] == candidate_mode}
    if not nominal or nominal.keys() != changed.keys():
        raise ValueError("Compensation check requires paired nominal and compensated probes")
    paired = [(row, changed[key]) for key, row in nominal.items()]
    level_change = [abs(adjusted["relative_level_delta"]) - abs(plain["relative_level_delta"]) for plain, adjusted in paired]
    pitch_change = [abs(adjusted["relative_pitch_delta"] - adjusted["commanded_semitones"])
                    - abs(plain["relative_pitch_delta"] - plain["commanded_semitones"])
                    for plain, adjusted in paired if plain["relative_pitch_delta"] is not None
                    and adjusted["relative_pitch_delta"] is not None]
    return {"level_pairs": len(level_change), "level_movement_reduced": sum(delta < 0 for delta in level_change),
            "median_paired_level_movement_delta_db": median(level_change), "pitch_pairs": len(pitch_change),
            "median_paired_pitch_error_delta_semitones": median(pitch_change) if pitch_change else None}


def score(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Measure emitted pitch under explicit CPU scope")
    capture = read_pinned(args.capture / "summary.json", args.capture_sha256)
    if (capture["probe_controls"].get("stock") != [0., 0.] or capture["cohort"] not in ("fit", "check")
            or any(row["optimizer_check"] != (capture["cohort"] == "check") for row in capture["rows"])):
        raise ValueError("Pitch measurements require the stock comparator and one registered split")
    bindings = {key: capture[key] for key in ("clocks_sha256", "split_sha256", "pitch_modes", "probe_controls",
                                            "mel_filter_sha256", "mel_pitch_source_sha256", "source_sha256")}
    frozen = None
    if args.compensation:
        frozen = read_pinned(args.compensation, args.compensation_sha256)
        comparable = ("clocks_sha256", "split_sha256", "mel_filter_sha256", "mel_pitch_source_sha256")
        if (capture["cohort"] != "check" or capture["compensation_sha256"] != args.compensation_sha256
                or len(capture["rows"]) != frozen["check_cases"] or capture["probe_controls"] != frozen["arms"]
                or any(bindings[name] != frozen["bindings"][name] for name in comparable)):
            raise ValueError("The script-check run requires the exact frozen calibration and full held cohort")
    elif capture["cohort"] != "fit":
        raise ValueError("Provide a frozen pitch calibration before measuring the script-check cohort")
    rows = measure_probes(args, capture)
    modes = dict.fromkeys(row["mode"] for row in rows)
    summaries = {mode: summarize([row for row in rows if row["mode"] == mode],
                                 frozen["linear_pitch_response"] if frozen else None) for mode in modes}
    output = {"scope": "Emitted original HiFT pitch at registered optimizer-word clocks",
              "capture_sha256": args.capture_sha256, "cohort": capture["cohort"], "cases": len(capture["rows"]),
              "bindings": bindings, "scorer_sha256": digest(Path(__file__)), "scores": summaries}
    if frozen:
        output["compensation_sha256"] = args.compensation_sha256
        output["paired_compensation"] = paired_compensation(rows, frozen["selected_mode"])
        if frozen.get("power_normalization"):
            if capture.get("power_normalization") != frozen["power_normalization"]:
                raise ValueError("Power normalization calibration did not match the captured implementation")
            output["paired_power_normalization"] = paired_compensation(rows, "compensated", "power-normalized")
    else:
        output["linear_response"] = {mode: summary["median_relative_gain"] for mode, summary in summaries.items()}
    args.out.mkdir(mode=0o700)
    write_json(args.out / "observations.json", rows)
    output["observations_sha256"] = digest(args.out / "observations.json")
    write_json(args.out / "summary.json", output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--capture-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--compensation", type=Path)
    parser.add_argument("--compensation-sha256")
    score(parser.parse_args())
