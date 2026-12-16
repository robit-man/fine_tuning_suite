"""Measure separate E2 and HiFT effects on continuous, original-level PCM."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from audit_chunk_seams import envelope, local_prominence, pcm16
from audit_opening_breath import read_pinned, write_json
from compare_native_expression import verified_word_clocks, word_catalog
from fit_emitted_cadence import stage
from score_e2_packet_lookahead import FRAMES_PER_PACKET, HOP, SAMPLE_RATE, cue_bounds, packet_modulation


def tone(level, limits):
    """Return the 320 ms component as a complex pair so phase can be compared."""
    left, right = limits
    lo = int(np.ceil(left * SAMPLE_RATE / HOP))
    hi = min(len(level), int(right * SAMPLE_RATE / HOP))
    if hi - lo < 2 * FRAMES_PER_PACKET:
        return None
    clock = (np.arange(lo, hi) + .5) * (2 * np.pi / FRAMES_PER_PACKET)
    design = np.column_stack((np.ones(len(clock)), np.linspace(-1, 1, len(clock)), np.cos(clock), np.sin(clock)))
    coefficients = np.linalg.lstsq(design, level[lo:hi], rcond=None)[0]
    return 2. * complex(*coefficients[-2:])


def phase_shift(before, after):
    return float(np.angle(after * before.conjugate()) * (FRAMES_PER_PACKET * HOP / SAMPLE_RATE * 1000.) / (2 * np.pi))


def local_transfer(before, after, fixed, moved, off):
    """Compare paired neighborhood contrasts on two event clocks and a common off-clock control."""
    supports = []
    columns = []
    for level in (before, after):
        markers = []
        values = []
        for positions in (fixed, moved, off):
            selected, prominence = local_prominence(level, positions)
            markers.append(selected)
            values.append(prominence)
        supports.append(markers)
        columns.append(values)
    if supports[0] != supports[1]:
        raise ValueError("Paired phase measures require identical PCM durations")
    if not all(columns[0]):
        return None
    before_score, after_score = (np.asarray([np.median(value) for value in column]) for column in columns)
    return {"events": [len(value) for value in supports[0]],
            "change_in_moved_vs_fixed_db": float((after_score[1] - after_score[0]) - (before_score[1] - before_score[0])),
            "change_in_fixed_vs_off_db": float((after_score[0] - after_score[2]) - (before_score[0] - before_score[2])),
            "fixed_moved_off_before_db": before_score.tolist(), "fixed_moved_off_after_db": after_score.tolist()}


def correction_measures(stock, candidate, stock_level, candidate_level, window, floor):
    result = {"full_packet_delta_db": None, "cue_delta_db": None, "cue_loudness_delta_db": None}
    base = stock_level[HOP // 2::HOP]
    changed = candidate_level[HOP // 2::HOP]
    full = (0., len(stock) / SAMPLE_RATE)
    orig_packet = packet_modulation(base, *full)
    new_packet = packet_modulation(changed, *full)
    if orig_packet is not None and new_packet is not None:
        result["full_packet_delta_db"] = new_packet - orig_packet
    if window is not None:
        old_tone = tone(base, window)
        if old_tone is not None and abs(old_tone) >= floor:
            result["cue_delta_db"] = abs(tone(changed, window)) - abs(old_tone)
        lo, hi = (round(point * SAMPLE_RATE) for point in window)

        def loudness(pcm):
            db = envelope(pcm, (400, 4000))[lo:hi]
            return float(10 * np.log10(np.mean(10**(db / 10))))

        result["cue_loudness_delta_db"] = loudness(candidate) - loudness(stock)
    return result


def correction_summary(rows, policy):
    supported = [row["cue_delta_db"] for row in rows if row["cue_delta_db"] is not None]
    delta = float(np.median(supported)) if supported else None
    full = sum(row["full_packet_delta_db"] is not None and row["full_packet_delta_db"] > policy["full_regression_db"]
               for row in rows)
    loudness = sum(row["cue_loudness_delta_db"] is not None
                   and abs(row["cue_loudness_delta_db"]) > policy["cue_loudness_change_db"] for row in rows)
    return {"two_packet_cue_windows": len(supported), "median_cue_delta_db": delta,
            "full_packet_regressions": full, "cue_loudness_regressions": loudness,
            "passes_acoustics": bool(len(supported) >= policy["min_rhythmic_cues"] and delta is not None
                                     and delta <= -policy["cue_improvement_db"] and not (full or loudness))}


def summary(rows, stock_floor, policy):
    result = {}
    for factor in ("e2", "hift"):
        values = [pair for row in rows for pair in row["local"][factor] if pair is not None]
        cues = [pair for row in rows for pair in row["cue_tone"].get(factor, [])
                if min(pair["before_db"], pair["after_db"]) >= stock_floor]
        result[factor] = {"local_comparisons": len(values),
                          "median_change_in_moved_vs_fixed_db": float(np.median(
                              [pair["change_in_moved_vs_fixed_db"] for pair in values])) if values else None,
                          "strong_cue_comparisons": len(cues),
                          "median_absolute_cue_displacement_ms": float(np.median(
                              [abs(pair["phase_ms"]) for pair in cues])) if cues else None}
    result["edge_blend"] = correction_summary([row["correction"] for row in rows], policy)
    return result


def measure(args, capture):
    panel = {row["id"]: row for row in read_pinned(args.archive / "panel.json", capture["panel_sha256"])}
    catalog = word_catalog(args.archive)
    baseline = verified_word_clocks(args.archive, catalog)
    policy = read_pinned(args.archive / "eval-policy.json", args.policy_sha256)
    fit_policy = read_pinned(args.archive / "wave-policy.json", args.fit_policy_sha256)
    result = []
    packet = capture["e2_packet_frames"] * HOP
    delay = capture["hift_delay_frames"] * HOP
    for row in capture["rows"]:
        name = row["id"]
        stock = row["takes"]["stock"]
        if catalog[name]["waveform_sha256"] != stock["sha256"] or catalog[name]["text"] != row["text"]:
            raise ValueError(f"The original word clocks belong to different audio for {name}")
        waves = {arm: pcm16(args.capture / take["file"], take["sha256"]) for arm, take in row["takes"].items()}
        if any(len(pcm) != row["samples"] for pcm in waves.values()):
            raise ValueError("Phase comparison needs equal-length continuous PCM")
        levels = {arm: envelope(pcm, (25, 110)) for arm, pcm in waves.items()}
        expected_origins = {row["takes"][arm]["e2_origin_samples"] for arm in ("e2-shifted", "both-shifted")}
        if expected_origins != {capture["e2_shift_frames"] * HOP}:
            raise ValueError("The E2 phase comparison requires one matched shifted clock")
        e2_shift, = expected_origins
        e2_fixed = list(range(packet, row["samples"] - packet, packet))
        e2_moved = [at + e2_shift for at in e2_fixed]
        off = [at + packet // 4 for at in e2_fixed]
        hift_join_set = set(row["takes"]["hift-delayed"]["hift_joins"])
        hift_fixed = [at for at in stock["hift_joins"] if at + delay in hift_join_set]
        hift_moved = [at + delay for at in hift_fixed]
        comparisons = {
            "e2": (("stock", "e2-shifted"), ("hift-delayed", "both-shifted")),
            "hift": (("stock", "hift-delayed"), ("e2-shifted", "both-shifted")),
        }
        scores = {"e2": [local_transfer(levels[a], levels[b], e2_fixed, e2_moved, off)
                         for a, b in comparisons["e2"]],
                  "hift": [local_transfer(levels[a], levels[b], hift_fixed, hift_moved, off)
                           for a, b in comparisons["hift"]]}
        window = cue_bounds(panel[name], baseline[name][1], row["samples"] / SAMPLE_RATE)
        phase = {}
        if window is not None:
            tones = {arm: tone(level[HOP // 2::HOP], window) for arm, level in levels.items()}
            for factor, pairs in comparisons.items():
                phase[factor] = [{"before_db": abs(tones[a]), "after_db": abs(tones[b]),
                                  "phase_ms": phase_shift(tones[a], tones[b])}
                                 for a, b in pairs if tones[a] is not None and tones[b] is not None]
        correction = correction_measures(waves["stock"], waves["e2-edge-blend"], levels["stock"],
                                         levels["e2-edge-blend"], window, fit_policy["min_stock_pulse_db"])
        result.append({"id": name, "cue": row["cue"], "cue_bounds_s": window,
                       "reassigned_hift_joins": len(hift_fixed), "local": scores, "cue_tone": phase, "correction": correction})
    totals = summary(result, fit_policy["min_stock_pulse_db"], policy)
    return {"scope": "Continuous original fitting PCM in an independent E2-origin and HiFT-prefix intervention",
            "capture_sha256": args.capture_sha256, "policy_sha256": args.policy_sha256,
            "fit_policy_sha256": args.fit_policy_sha256, "summary": totals, "rows": result}


def sweep(args, capture):
    panel = {row["id"]: row for row in read_pinned(args.archive / "panel.json", capture["panel_sha256"])}
    catalog = word_catalog(args.archive)
    clocks = verified_word_clocks(args.archive, catalog)
    policy = read_pinned(args.archive / "eval-policy.json", args.policy_sha256)
    floor = read_pinned(args.archive / "wave-policy.json", args.fit_policy_sha256)["min_stock_pulse_db"]
    strengths = capture["blend_strengths"]
    if not strengths:
        raise ValueError("Strength fitting requires the intermediate native edge blends")
    rows = []
    for row in capture["rows"]:
        name = row["id"]
        take = row["takes"]["stock"]
        if take["sha256"] != catalog[name]["waveform_sha256"] or catalog[name]["text"] != row["text"]:
            raise ValueError("Strength fitting changed the pinned original audio or text")
        original = pcm16(args.capture / take["file"], take["sha256"])
        original_level = envelope(original, (25, 110))
        window = cue_bounds(panel[name], clocks[name][1], row["samples"] / SAMPLE_RATE)
        measured = {}
        for arm in strengths:
            changed = row["takes"][arm]
            pcm = pcm16(args.capture / changed["file"], changed["sha256"])
            if len(pcm) != len(original) or take["hift_joins"] != changed["hift_joins"]:
                raise ValueError("A new strength altered the original native output clock")
            measured[arm] = correction_measures(original, pcm, original_level, envelope(pcm, (25, 110)), window, floor)
        rows.append({"id": name, "cue": row["cue"], "cue_bounds_s": window, "strengths": measured})
    decisions = {name: {"strength": strength, **correction_summary(
        [row["strengths"][name] for row in rows], policy)} for name, strength in strengths.items()}
    selected = next((name for name in sorted(strengths, key=strengths.__getitem__)
                     if decisions[name]["passes_acoustics"]), None)
    return {"scope": "Fitting-only original PCM strength screen using the frozen phase correction",
            "capture_sha256": args.capture_sha256, "policy_sha256": args.policy_sha256, "selected": selected,
            "candidates": decisions, "rows": rows}


def word_check(args, capture):
    old, new = (verified_word_clocks(root, word_catalog(root)) for root in (args.archive, args.capture))
    rows = []
    for row in capture["rows"]:
        name = row["id"]
        baseline, before, _ = old[name]
        candidate, after, _ = new[f"{name}-{args.arm}"]
        rows.append({"id": name, "stock_edits": baseline, "candidate_edits": candidate,
                     "lost_supported_word_indices": sorted(before.keys() - after.keys())})
    checks = [sum(row["candidate_edits"][clock] > row["stock_edits"][clock] for row in rows) for clock in range(2)]
    lost = sum(len(row["lost_supported_word_indices"]) for row in rows)
    return {"scope": "Independent word checks on the fitting-only E2 edge blend", "arm": args.arm,
            "fresh_clips": len(rows), "reused_stock_takes": len(rows), "added_word_checks": checks,
            "lost_supported_words": lost, "passes_words": not (any(checks) or lost), "rows": rows}


def run(args):
    capture = read_pinned(args.capture / "summary.json", args.capture_sha256)
    if args.action == "prepare":
        records = {}
        for row in capture["rows"]:
            key = f"{row['id']}-{args.arm}"
            take = row["takes"][args.arm]
            records[key] = {"id": key, "text": row["text"], "file": take["file"], "samples": row["samples"],
                            "waveform_sha256": take["sha256"], "sample_rate_hz": SAMPLE_RATE,
                            "language": "en", "max_arrival_gap_ms": None}
        stage(args.capture, records)
    else:
        result = {"measure": measure, "sweep": sweep, "words": word_check}[args.action](args, capture)
        write_json(args.out, result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "sweep", "prepare", "words"))
    for name in ("capture", "archive", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("capture-sha256", "policy-sha256", "fit-policy-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--arm", default="e2-edge-blend")
    run(parser.parse_args())
