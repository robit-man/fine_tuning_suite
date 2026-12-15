"""Score native effort search PCM and admit only word-protected fitting proposals."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from math import isfinite
import os
from pathlib import Path
from statistics import mean

import torch

from audit_opening_breath import digest, read_pinned, write_json
from confirm_four_affect_strength import clock_transcripts
from fit_waveform_vocal_effort import FEATURES, decode, features
from search_native_effort import BASELINE, VALIDATION_CANDIDATE, read_asset
from training_suite.evals.transcription import word_error_counts


def score_arms(registration, measured):
    groups = defaultdict(list)
    for row in registration["cases"]:
        groups[row["style"]].append(row)
    strengths = [str(grade) for grade in registration["strengths"]]
    results = {}
    for style, rows in groups.items():
        results[style] = {}
        for name in registration["proposals"]:
            cases = []
            for row in rows:
                stock = measured[row["stock"]]
                deltas = [0., *(measured[row["arms"][name][grade]] - stock for grade in strengths)]
                target = row["target_effort_delta_db"]
                ordered = sum((right - left) * target > 0 for left, right in zip(deltas, deltas[1:]))
                cases.append({"id": row["id"], "ordered": ordered, "target_db": target,
                              "emitted_db": dict(zip(strengths, deltas[1:], strict=True)),
                              "unit_absolute_error_db": abs(deltas[strengths.index("100") + 1] - target)})
            results[style][name] = {
                "ordered": sum(row["ordered"] for row in cases), "steps": len(rows) * len(strengths),
                "unit_mae_db": mean(row["unit_absolute_error_db"] for row in cases), "rows": cases,
            }
    return results


def eligible(rows, rule):
    baseline = rows[BASELINE]
    return [name for name, row in rows.items()
            if name != BASELINE
            and row["ordered"] / row["steps"] >= baseline["ordered"] / baseline["steps"] + rule["min_ordered_fraction_change"]
            and row["unit_mae_db"] <= baseline["unit_mae_db"] - rule["min_target_mae_reduction_db"]
            and (row["ordered"] > baseline["ordered"] or row["unit_mae_db"] < baseline["unit_mae_db"])]


def duration_misses(plan, clips):
    """Compare emitted duration drift with the paired human fitting reference."""
    misses = {style: {arm: [] for arm in plan["proposals"]} for style in plan["styles"]}
    for row in plan["cases"]:
        stock = clips[row["stock"]]["samples"]
        ratio = row["target_duration_ratio"]
        if stock < 1 or ratio <= 0 or not isfinite(ratio):
            raise ValueError("Duration fitting requires original nonempty paired speech")
        for strength in plan["strengths"]:
            grade = str(strength)
            baseline = clips[row["arms"][BASELINE][grade]]["samples"]
            target_drift = stock * abs(ratio - 1) * strength / 100
            # Allow 40 ms of sample-count variation in a matched pair.
            limit = max(abs(baseline - stock), target_drift) + 960
            for arm in plan["proposals"]:
                samples = clips[row["arms"][arm][grade]]["samples"]
                if abs(samples - stock) > limit:
                    misses[row["style"]][arm].append({"id": row["id"], "grade": strength,
                                                     "samples": samples, "limit_samples": limit})
    return misses


def validation_arms(plan):
    changed = set(plan["changed_styles"])
    styles = set(plan["styles"])
    if (not changed or not changed <= styles or plan["proposals"] != [BASELINE, VALIDATION_CANDIDATE]
            or len(plan["cases"]) != plan["optimizer_validation_count"]
            or {row["style"] for row in plan["cases"]} != styles or any(
                (row["arms"][BASELINE] != row["arms"][VALIDATION_CANDIDATE]) != (row["style"] in changed)
                for row in plan["cases"])):
        raise ValueError("Optimizer validation must compare only the frozen candidate across the full paired split")
    return {style: [VALIDATION_CANDIDATE] if style in changed else [] for style in plan["styles"]}


@torch.no_grad()
def acoustic(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Search waveform scoring requires explicit CPU scope")
    torch.set_num_threads(1)
    plan = read_pinned(args.root / "search.json", args.search_sha256)
    validation = plan.get("phase") == "optimizer-validation"
    calibration = read_asset(plan["inputs"]["calibration"])
    if calibration["features"] != list(FEATURES):
        raise ValueError("The original calibrated waveform coordinates changed")
    coefficients = torch.tensor(calibration["coefficients"], dtype=torch.float64)
    manifest = read_pinned(args.root / "render/summary.json", args.render_sha256)
    if manifest["completed"] != manifest["planned"] or manifest["completed"] != manifest["replay_exact"]:
        raise ValueError("The original Talker render and replay did not both complete")
    captures = {item["id"]: item for item in manifest["rows"]}
    if set(captures) != set(plan["trials"]) or len(captures) != len(manifest["rows"]):
        raise ValueError("Original native captures must match the exact frozen panel")
    measured, clips = {}, {}
    for index, (key, row) in enumerate(sorted(captures.items()), 1):
        file = f"render/{key}.wav"
        raw = (args.root / file).read_bytes()
        if sha256(raw).hexdigest() != row["waveform_sha256"] or not row["native_replay_exact"]:
            raise ValueError(f"Native waveform or exact replay changed for {key}")
        measured[key] = float(features(decode(raw)) @ coefficients)
        clips[key] = {"id": key, "text": row["tagged_text"], "language": row["language"],
                      "file": file, "waveform_sha256": row["waveform_sha256"], "samples": row["replay_samples"],
                      "sample_rate_hz": 24_000, "max_arrival_gap_ms": None}
        if index % 10 == 0 or index == len(captures):
            print(f"Native effort recordings {index}/{len(captures)}", flush=True)
    zero_misses = [row["id"] for row in plan["cases"]
                   if captures[row["stock"]]["waveform_sha256"] != captures[row["zero"]]["waveform_sha256"]]
    stats = score_arms(plan, measured)
    choices = {style: eligible(arms, plan["selection"]) if not zero_misses else [] for style, arms in stats.items()}
    duration = None
    if plan.get("fitting_duration_guard") is True:
        if validation:
            raise ValueError("The fitting duration screen cannot replace any held gate")
        duration = duration_misses(plan, clips)
        choices = {style: [arm for arm in arms if not duration[style][arm]] for style, arms in choices.items()}
    word_candidates = validation_arms(plan) if validation else choices
    required = sorted({uid for row in plan["cases"] if word_candidates[row["style"]]
                       for name in (BASELINE, *word_candidates[row["style"]]) for uid in row["arms"][name].values()})
    whisper_path, ctc_path = (args.root / filename for filename in ("whisper-catalog.json", "ctc-input.json"))
    write_json(whisper_path, {"cases": [clips[key] for key in required]})
    write_json(ctc_path, {"review": [
        {"parent": key, "annotation": clips[key]["text"],
         "review_stratum": "optimizer-validation" if validation else "fitting-only",
         "speaker": "phosphor-default",
         "playback": {"file": clips[key]["file"], "sha256": clips[key]["waveform_sha256"]}}
        for key in required
    ]})
    write_json(args.root / "acoustic.json", {
        "scope": ("Original Talker optimizer-validation PCM with recomputed excitation and fixed voice conditioning"
                  if validation else "Original Talker fitting PCM with recomputed excitation and fixed voice conditioning"),
        "search_sha256": args.search_sha256, "render_sha256": args.render_sha256,
        "candidate_clips_to_transcribe": len(required), "zero_misses": zero_misses,
        "cases": len(plan["cases"]), "recordings": len(captures), "by_style": stats, "shortlist": choices,
        "word_inputs": {"whisper": digest(whisper_path), "ctc": digest(ctc_path)},
    } | ({"word_candidates": word_candidates} if validation else {})
      | ({"duration_misses": duration} if duration is not None else {}))


def decide(args):
    plan = read_pinned(args.root / "search.json", args.search_sha256)
    validation = plan.get("phase") == "optimizer-validation"
    acoustic_result = read_pinned(args.root / "acoustic.json", args.acoustic_sha256)
    if acoustic_result["search_sha256"] != args.search_sha256:
        raise ValueError("Acoustic proposal selection does not bind this fitting plan")
    word_inputs = acoustic_result["word_inputs"]
    catalog = read_pinned(args.root / "whisper-catalog.json", word_inputs["whisper"])
    clips = {row["id"]: row for row in catalog["cases"]}
    read_pinned(args.root / "ctc-input.json", word_inputs["ctc"])
    clocks = {}
    if clips:
        ctc = read_pinned(args.ctc, args.ctc_sha256)
        whisper = read_pinned(args.whisper, args.whisper_sha256)
        if (ctc["device"] != "cpu" or ctc["input_sha256"] != word_inputs["ctc"]
                or ctc["aligner_sha256"] != args.aligner_sha256
                or whisper["device"] != "cpu" or whisper["catalog_sha256"] != word_inputs["whisper"]
                or whisper["asr_model_sha256"] != args.asr_sha256 or whisper["temperature_fallback"]):
            raise ValueError("Both frozen CPU word clocks must score the exact shortlisted PCM")
        for name, report in (("ctc", ctc), ("whisper", whisper)):
            transcripts = clock_transcripts(report, clips, name)
            clocks[name] = {case: word_error_counts(clips[case]["text"], transcript)
                            for case, transcript in transcripts.items()}
    shortlist = acoustic_result["word_candidates"] if validation else acoustic_result["shortlist"]
    if validation and (not clips or shortlist != validation_arms(plan)):
        raise ValueError("Validation requires both word clocks on the exact frozen changed directions")
    strengths = [str(grade) for grade in plan["strengths"]]
    limit = plan["selection"]["max_added_word_edits_at_each_strength_each_clock"]
    results, selected = {}, {}
    for style, arms in shortlist.items():
        rows = [row for row in plan["cases"] if row["style"] == style]
        results[style] = {}
        for arm in arms:
            comparisons = {}
            for name, scores in clocks.items():
                comparisons[name] = {}
                for grade in strengths:
                    base = [scores[row["arms"][BASELINE][grade]] for row in rows]
                    trial = [scores[row["arms"][arm][grade]] for row in rows]
                    if any(a[1] != b[1] for a, b in zip(base, trial, strict=True)):
                        raise ValueError("Word denominators differ between matched proposals")
                    comparisons[name][grade] = {
                        "baseline_edits": sum(item[0] for item in base), "trial_edits": sum(item[0] for item in trial),
                        "words": sum(item[1] for item in base),
                    }
            passes = len(comparisons) == 2 and all(row["trial_edits"] - row["baseline_edits"] <= limit
                                                  for clock in comparisons.values() for row in clock.values())
            results[style][arm] = {"passed": passes, "word_clocks": comparisons}
        if not validation:
            passing = [arm for arm, outcome in results[style].items() if outcome["passed"]]
            metrics = acoustic_result["by_style"][style]
            selected[style] = max(passing, key=lambda arm: (metrics[arm]["ordered"], -metrics[arm]["unit_mae_db"]),
                                  default=BASELINE)
    if validation:
        changed = plan["changed_styles"]
        gates = {"zero_pcm": not acoustic_result["zero_misses"],
                 "effort": all(VALIDATION_CANDIDATE in acoustic_result["shortlist"][style] for style in changed)}
        for clock in ("ctc", "whisper"):
            gates[f"{clock}_words"] = all(
                row["trial_edits"] - row["baseline_edits"] <= limit
                for style in changed for row in results[style][VALIDATION_CANDIDATE]["word_clocks"][clock].values()
            )
        write_json(args.root / "validation-decision.json", {
            "scope": "Reader- and script-disjoint optimizer validation. Independent qualification remains unopened.",
            "search_sha256": args.search_sha256, "acoustic_sha256": args.acoustic_sha256,
            "word_receipts": {"ctc": args.ctc_sha256, "whisper": args.whisper_sha256},
            "chosen_by_style": plan["chosen_by_style"], "changed_styles": changed, "cases": len(plan["cases"]),
            "gates": gates, "lexical": results, "passed_optimizer_validation": all(gates.values()),
        })
        return
    write_json(args.root / "fitting-decision.json", {
        "scope": "Fitting selection only. No validation or independent qualification audio accessed.",
        "search_sha256": args.search_sha256, "acoustic_sha256": args.acoustic_sha256,
        "word_receipts": {"ctc": args.ctc_sha256, "whisper": args.whisper_sha256},
        "selected": selected, "updated_styles": [style for style, arm in selected.items() if arm != BASELINE],
        "lexical": results,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("acoustic")
    prepare.add_argument("--render-sha256", required=True)
    select = commands.add_parser("decide")
    select.add_argument("--acoustic-sha256", required=True)
    for name in ("ctc", "whisper"):
        select.add_argument(f"--{name}", type=Path)
        select.add_argument(f"--{name}-sha256")
    for name in ("aligner", "asr"):
        select.add_argument(f"--{name}-sha256")
    for command in (prepare, select):
        command.add_argument("--root", type=Path, required=True)
        command.add_argument("--search-sha256", required=True)
    args = parser.parse_args()
    (acoustic if args.command == "acoustic" else decide)(args)
