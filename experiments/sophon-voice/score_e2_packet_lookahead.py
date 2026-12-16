"""Select an E2 context size from pinned PCM, independent words and acoustic guards."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median

import numpy as np

from audit_chunk_seams import envelope, local_prominence, pcm16, step_reference
from audit_opening_breath import digest, read_pinned, words, write_json
from compare_native_expression import verified_word_clocks, word_catalog
from fit_emitted_cadence import stage
from reuse_native_word_clocks import CLOCKS
from score_signed_native_advance import bounds


SAMPLE_RATE = 24000
FRAMES_PER_PACKET = 16
HOP = 480


def catalog(root, render):
    by_arm = {}
    records = {}
    for row in render["rows"]:
        path = f"context/{row['file']}"
        if digest(root / path) != row["waveform_sha256"]:
            raise ValueError(f"Changed original-level PCM for {row['id']}")
        key = row["script"], row["arm"]
        if key in by_arm:
            raise ValueError(f"Duplicate replay arm for {key}")
        by_arm[key] = row
        if row["arm"] != "zero":
            records[row["id"]] = {
                "id": row["id"], "text": row["text"], "file": path, "samples": row["samples"],
                "waveform_sha256": row["waveform_sha256"], "sample_rate_hz": SAMPLE_RATE,
                "language": "en", "max_arrival_gap_ms": None,
            }
    for (script, arm), row in by_arm.items():
        if arm == "zero" and row["waveform_sha256"] != by_arm[script, "stock"]["waveform_sha256"]:
            raise ValueError(f"HiFT zero did not match stock for {script}")
    return records, by_arm


def cue_bounds(item, spans, seconds):
    left = right = None
    if item["cue"] in ("opening laugh", "inhale") and 0 in spans:
        left = 0.
        right = min(bounds(spans[0], clock)[0] for clock in ("ctc", "whisper"))
    elif item["cue"] == "closing laugh":
        end = len(words(item["text"])) - 1
        if end in spans:
            left = max(bounds(spans[end], clock)[1] for clock in ("ctc", "whisper"))
            right = seconds
    elif item["cue"] == "laugh on words":
        pref, remainder = item["tagged"].split("<laughter>", 1)
        phrase = remainder.split("</laughter>", 1)[0]
        first = len(words(pref))
        last = first + len(words(phrase)) - 1
        if first in spans and last in spans:
            left = min(bounds(spans[first], clock)[0] for clock in ("ctc", "whisper"))
            right = max(bounds(spans[last], clock)[1] for clock in ("ctc", "whisper"))
    if left is None or right - left < .12:
        return None
    return left, right


def packet_modulation(low_db, left, right):
    """Measure the component locked to absolute E2 packet starts."""
    start = int(np.ceil(left * SAMPLE_RATE / HOP))
    stop = min(len(low_db), int(right * SAMPLE_RATE / HOP))
    if stop - start < 2 * FRAMES_PER_PACKET:
        return None
    clock = (np.arange(start, stop) + .5) * (2 * np.pi / FRAMES_PER_PACKET)
    design = np.column_stack((np.ones(len(clock)), np.linspace(-1, 1, len(clock)), np.cos(clock), np.sin(clock)))
    coefficients = np.linalg.lstsq(design, low_db[start:stop], rcond=None)[0]
    return float(2 * np.hypot(*coefficients[-2:]))


def measures(root, row, window):
    audio = pcm16(root / "context" / row["file"], row["waveform_sha256"])
    if len(audio) != row["samples"] or len(audio) % HOP:
        raise ValueError("Original audio must use the complete 20 ms feature clock")
    low_db = envelope(audio, (25, 110))[HOP // 2::HOP]
    seconds = len(audio) / SAMPLE_RATE
    output = {"full_packet_db": packet_modulation(low_db, 0., seconds)}
    joins = row.get("vocoder_joins")
    if joins:
        ends = [*joins[1:], len(audio)]
        if not all(0 < left < right <= len(audio) for left, right in zip(joins, ends, strict=True)):
            raise ValueError("Recorded HiFT joins must increase inside the original PCM")
        level = envelope(audio, (22, 85))
        _, at_joins = local_prominence(level, joins)
        _, between = local_prominence(level, [(left + right) // 2 for left, right in zip(joins, ends, strict=True)])
        output["recorded_join_contrast_db"] = median(at_joins) - median(between) if at_joins and between else None
    if window is not None:
        left, right = window
        output["cue_packet_db"] = packet_modulation(low_db, left, right)
        high_db = envelope(audio, (400, 4000))[round(left * SAMPLE_RATE):round(right * SAMPLE_RATE)]
        output["cue_loudness_db"] = float(10 * np.log10(np.mean(10**(high_db / 10))))
    return output


def fixed_join_measures(root, row):
    audio = pcm16(root / "context" / row["file"], row["waveform_sha256"])
    joins = row["vocoder_joins"]
    level = envelope(audio, (22, 85))
    selected, prominence = local_prominence(level, joins)
    if not selected:
        raise ValueError("Fixed-join qualification needs observed low-band support")
    half = round(.022 * SAMPLE_RATE)
    peaks = [float(level[join - half:join + half + 1].max()) for join in selected]
    steps = {sample: (step, reference) for sample, step, reference in step_reference(audio, joins)}
    if not steps:
        raise ValueError("Fixed-join qualification needs observed PCM step support")
    return median(peaks), median(prominence), steps


def compare_fixed_joins(stock, candidate):
    stock_peak, stock_prominence, stock_steps = stock
    peak, prominence, steps = candidate
    if stock_steps.keys() != steps.keys():
        raise ValueError("Fixed-join steps must use the same PCM sample positions")
    return {"peak_delta_db": peak - stock_peak, "prominence_delta_db": prominence - stock_prominence,
            "supported_steps": len(steps),
            "added_step_outliers": sum(step > max(stock_steps[sample][0], 2. * stock_steps[sample][1])
                                       for sample, (step, _) in steps.items())}


def fresh_catalog(records, arms):
    stock_ids = {take["id"] for (_, arm), take in arms.items() if arm == "stock"}
    return {key: row for key, row in records.items() if key not in stock_ids}


def verify_clock_settings(root, archive):
    for clock, relative in (("ctc", "ctc/summary.json"), ("whisper", "whisper.json")):
        current, original = (read_pinned(folder / relative, digest(folder / relative)) for folder in (root, archive))
        if any(current[name] != original[name] for name in CLOCKS[clock]["config"]):
            raise ValueError(f"The reused stock and candidate {clock} clocks must use the same settings")


def evaluate(root, render, panel, policy, stock_clocks=None):
    records, arms = catalog(root, render)
    required = records if stock_clocks is None else fresh_catalog(records, arms)
    if required != word_catalog(root):
        raise ValueError("Use the full registered independent word clocks")
    clocks = verified_word_clocks(root, required)
    if stock_clocks is not None:
        stock_catalog = word_catalog(stock_clocks)
        archive = verified_word_clocks(stock_clocks, stock_catalog)
        for (script, arm), stock in arms.items():
            if arm == "stock":
                archive_key = stock["id"] if stock["id"] in stock_catalog else script
                old = stock_catalog.get(archive_key)
                if old is None or any(old[field] != records[stock["id"]][field]
                                      for field in ("text", "waveform_sha256", "samples")):
                    raise ValueError("Reuse word scores only for the identical stock PCM and reference")
                clocks[stock["id"]] = archive[archive_key]
        verify_clock_settings(root, stock_clocks)
    options = render.get("residual_arms")
    if options is None:
        options = [{"id": f"context-{size}", "lookahead": size} for size in sorted(render["right_context_frames"])]
    require_fixed = policy.get("require_fixed_join_preservation", False)
    results = []
    for item in panel:
        script = item["id"]
        stock = arms[script, "stock"]
        edits, spans, _ = clocks[stock["id"]]
        window = cue_bounds(item, spans, stock["samples"] / SAMPLE_RATE)
        baseline = {**measures(root, stock, window), "edits": list(edits)}
        fixed_stock = fixed_join_measures(root, stock) if require_fixed else None
        candidates = {}
        for option in options:
            key = option["id"]
            row = arms[script, key]
            if row.get("vocoder_joins") != stock.get("vocoder_joins"):
                raise ValueError("A fixed-clock candidate changed the recorded HiFT join schedule")
            current, supported, _ = clocks[row["id"]]
            candidate = measures(root, row, window)
            if fixed_stock is not None:
                candidate["fixed_join_change"] = compare_fixed_joins(fixed_stock, fixed_join_measures(root, row))
            candidates[str(option.get("lookahead", key))] = {
                **candidate, "edits": list(current),
                "additional_word_checks": sum(a > b for a, b in zip(current, edits, strict=True)),
                "dropped_common_words": len(spans.keys() - supported.keys()),
            }
        results.append({"id": script, "cue": item["cue"], "cue_bounds_s": window,
                        "stock": baseline, "context": candidates})

    ranked = []
    for option in options:
        key = str(option.get("lookahead", option["id"]))
        paired = [(row["stock"], row["context"][key]) for row in results]
        strongest_cues = [(a, b) for a, b in paired if a.get("cue_packet_db") is not None]
        deltas = [b["cue_packet_db"] - a["cue_packet_db"] for a, b in strongest_cues]
        cue_shifts = [abs(b["cue_loudness_db"] - a["cue_loudness_db"])
                      for a, b in paired if "cue_loudness_db" in a]
        value = median(deltas) if deltas else None
        regressions = sum(b["additional_word_checks"] for _, b in paired)
        changed_support = sum(b["dropped_common_words"] for _, b in paired)
        full_regressions = sum(b["full_packet_db"] - a["full_packet_db"] > policy["full_regression_db"] for a, b in paired)
        loudness_misses = sum(delta > policy["cue_loudness_change_db"] for delta in cue_shifts)
        join_deltas = [b["recorded_join_contrast_db"] - a["recorded_join_contrast_db"] for a, b in paired
                       if a.get("recorded_join_contrast_db") is not None and b.get("recorded_join_contrast_db") is not None]
        join_delta = median(join_deltas) if join_deltas else None
        join_limit = policy.get("max_median_recorded_join_delta_db")
        joins_eligible = (join_limit is None
                          or (len(join_deltas) == len(paired) and join_delta is not None and join_delta <= join_limit))
        fixed_summary = {}
        fixed_eligible = True
        if require_fixed:
            differences = [candidate["fixed_join_change"] for _, candidate in paired]
            peak_delta = median(row["peak_delta_db"] for row in differences)
            prominence_delta = median(row["prominence_delta_db"] for row in differences)
            outliers = sum(row["added_step_outliers"] for row in differences)
            fixed_eligible = peak_delta <= 0. and prominence_delta <= 0. and outliers == 0
            fixed_summary = {"median_fixed_join_peak_delta_db": peak_delta,
                             "median_fixed_join_prominence_delta_db": prominence_delta,
                             "fixed_join_step_opportunities": sum(row["supported_steps"] for row in differences),
                             "added_fixed_join_step_outliers": outliers, "fixed_join_gate_passed": fixed_eligible}
        ranked.append({**option, "cue_windows_with_activity": len(cue_shifts),
                       "cue_windows_with_two_packets": len(deltas), "median_cue_delta_db": value,
                       "full_packet_regressions": full_regressions, "cue_loudness_regressions": loudness_misses,
                       "additional_word_checks": regressions, "dropped_common_words": changed_support,
                       **({"recorded_join_cases": len(join_deltas), "median_recorded_join_delta_db": join_delta}
                          if join_deltas else {}),
                       **({"recorded_join_gate_passed": joins_eligible} if join_limit is not None else {}),
                       **fixed_summary,
                       "eligible": bool(option.get("lookahead", 1) and len(deltas) >= policy["min_rhythmic_cues"]
                                        and value <= -policy["cue_improvement_db"]
                                        and joins_eligible and fixed_eligible
                                        and not any((regressions, changed_support, loudness_misses, full_regressions)))})
    selected = next((row for row in ranked if row["eligible"]), None)
    return results, ranked, selected


def run(args):
    render = read_pinned(args.root / "context/summary.json", args.render_sha256)
    catalog_rows, arms = catalog(args.root, render)
    if bool(args.stock_clocks) != bool(args.stock_clocks_sha256):
        raise ValueError("Provide the archive and the digest of its word clock receipt together")
    if args.stock_clocks and digest(args.stock_clocks / "clock-evidence.sha256") != args.stock_clocks_sha256:
        raise ValueError("The stock word clock receipt changed")
    if args.action == "prepare":
        stage(args.root, fresh_catalog(catalog_rows, arms) if args.stock_clocks else catalog_rows)
        return
    panel = read_pinned(args.panel, render["panel_sha256"])
    split = render["split"]
    if split in ("calibration", "development-transfer"):
        cohort = [row for row in panel if row["split"] == "fit" and row["partition"] == "calibration"]
    else:
        cohort = [row for row in panel if row["split"] == split]
    if {row["script"] for row in render["rows"]} != {row["id"] for row in cohort}:
        raise ValueError("Independent scoring requires the complete registered panel")
    policy = read_pinned(args.policy, args.policy_sha256)
    rows, ranked, selected = evaluate(args.root, render, cohort, policy, args.stock_clocks)
    write_json(args.out or args.root / "selection.json", {
        "scope": "Pinned native replay with independent lexical and low-frequency packet guards",
        "split": split, "eligible": bool(selected), "lookahead": selected.get("lookahead") if selected else None,
        "candidate": selected["id"] if selected else None,
        "mel_residual_bands": render.get("mel_residual_bands", 0),
        "panel_sha256": render["panel_sha256"], "render_sha256": args.render_sha256,
        "policy_sha256": args.policy_sha256, "clock_evidence_sha256": digest(args.root / "clock-evidence.sha256"),
        **({"stock_clocks_sha256": args.stock_clocks_sha256} if args.stock_clocks else {}),
        "rows": rows, "arms": ranked,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "score"))
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--render-sha256", required=True)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--policy", type=Path)
    parser.add_argument("--policy-sha256")
    parser.add_argument("--stock-clocks", type=Path)
    parser.add_argument("--stock-clocks-sha256")
    parser.add_argument("--out", type=Path, help="Write a separately auditable scoring decision")
    run(parser.parse_args())
