"""Calibrate weaker native cue settings against a frozen high-strength checkpoint."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_grade_training_replay import ANCHOR_ARMS, GRADES, anchored_vectors, read_conditions
from fit_emitted_grade_calibration import BASELINE, fixed_support_endpoints, load_panel, score_curve
from score_native_grade_response import style_mean


LOW, MEDIUM, HIGH = BASELINE
WEAKER_ARMS = ANCHOR_ARMS[:-1]


def fixed_projections(rows, policy):
    """Measure projections on the same word-axis cells for every proposed setting."""
    scales = np.asarray(policy["axis_scales"])
    results = []
    for row in rows:
        words = tuple(row["targets"])
        values = {name: np.asarray([arm["word_axes"][word] for word in words], dtype=float).reshape(-1, len(scales))
                  for name, arm in row["arms"].items()}
        truth = np.asarray(list(row["targets"].values()), dtype=float).reshape(-1, len(scales), 2)
        fixed = np.logical_and.reduce([np.isfinite(values[arm]) for arm in ("stock", *BASELINE)])
        signed = (truth[..., 1] / scales)[fixed]
        norm = float(signed @ signed)
        projections = {}
        if norm > 1e-12:
            for name, features in values.items():
                if np.isfinite(features[fixed]).all():
                    response = ((features - values["stock"]) / scales)[fixed]
                    projections[name] = float(response @ signed / norm)
        results.append((row["style"], projections))
    return results


def fixed_order(projections, arms):
    per_grade = [0, 0, 0]
    styles = []
    for style, projected in projections:
        pairs = zip([0., *(projected.get(arm) for arm in arms[:-1])],
                    (projected.get(arm) for arm in arms), strict=True)
        ordered = [a is not None and b is not None and b > a + 1e-8 for a, b in pairs]
        per_grade = [total + int(passed) for total, passed in zip(per_grade, ordered, strict=True)]
        styles.append((style, sum(ordered) / len(GRADES)))
    return per_grade, style_mean(styles)


def assess(rows, policy, projections, arms):
    item = score_curve(rows, policy, arms)
    steps, balance = fixed_order(projections, arms)
    item["registered_support_order_by_grade"] = steps
    item["registered_support_order"] = sum(steps)
    item["registered_support_style_mean"] = balance
    item["fixed_support_endpoints"] = fixed_support_endpoints(rows, policy, arms[0], arms[2])
    item["total_word_edits"] = [sum(row["arms"][arm]["word_edits"][clock] for row in rows for arm in arms)
                                for clock in range(2)]
    return item


def choose(rows, policy):
    projections = fixed_projections(rows, policy)
    baseline = assess(rows, policy, projections, BASELINE)
    order = {arm: index for index, arm in enumerate(WEAKER_ARMS)}
    options = []
    for low, middle in product((LOW, *WEAKER_ARMS), (MEDIUM, *WEAKER_ARMS)):
        if low in order and middle in order and order[low] >= order[middle]:
            continue
        candidate = assess(rows, policy, projections, (low, middle, HIGH))
        candidate["trial_eligible"] = (
            candidate["coverage_pass"]
            and candidate["additional_word_checks"] <= baseline["additional_word_checks"]
            and all(a <= b for a, b in zip(candidate["total_word_edits"], baseline["total_word_edits"], strict=True))
            and candidate["registered_support_order"] > baseline["registered_support_order"]
            and candidate["fixed_support_endpoints"][0] <= baseline["fixed_support_endpoints"][0] + 1e-12
        )
        options.append(candidate)
    eligible = [item for item in options if item["trial_eligible"]]
    selected = min(eligible, key=lambda item: (
        -item["registered_support_style_mean"], -item["registered_support_order"],
        -item["registered_support_order_by_grade"][1], item["baseline_word_regressions"], item["fixed_support_endpoints"][0],
    ), default=baseline)
    return baseline, selected, options


def join(old, generated, reference, current):
    rows = []
    exact_high = 0
    if not old or len(old) != len(generated):
        raise ValueError("Expected the complete archived and freshly generated fitting panels")
    for archived, new in zip(old, generated, strict=True):
        if any(archived[field] != new[field] for field in ("id", "text", "style", "targets")):
            raise ValueError("Archived fitting registration and measured target words disagree")
        style = archived["style"]
        if not torch.equal(reference[style][:2], current[style][:2]):
            raise ValueError("Archived lower settings must come from unchanged condition vectors")
        protected = new["arms"]["current-high"]
        if torch.equal(reference[style][2], current[style][2]):
            if protected["sha256"] != archived["arms"][HIGH]["sha256"]:
                raise ValueError("An unchanged high condition must reproduce the exact archived WAV")
            exact_high += 1
        arms = {name: archived["arms"][name] for name in ("stock", LOW, MEDIUM)}
        rows.append({**archived, "arms": {**arms, HIGH: protected, **{name: new["arms"][name] for name in WEAKER_ARMS}}})
    return rows, exact_high


def bake(current, chosen, styles, fitted_styles):
    result = []
    for style in styles:
        start = current[style]
        proposals = {LOW: start[0], MEDIUM: start[1], **anchored_vectors(start[2])}
        if style in fitted_styles:
            result.append(torch.stack([proposals[chosen[0]], proposals[chosen[1]], start[2]]))
        else:
            result.append(start)
    return torch.stack(result).cpu().contiguous()


def run(args):
    pins = {"plan_sha256": args.plan_sha256, "capture_sha256": args.capture_sha256,
            "source_sha256": args.source_sha256, "clock_manifest_sha256": args.clock_manifest_sha256}
    plan, source, new = load_panel(args.parent, args.root, pins)
    old_plan, old_source, archived = load_panel(args.parent, args.archive, plan["archives"]["original"])
    plan_keys = ("registration_sha256", "fit_sha256", "source_response_plan_sha256", "cases", "reference")
    source_keys = ("audit_sha256", "upstream_commit", "voice_sha256", "model", "seed", "waveform_seed",
                   "punctuation_fit_sha256", "weight_storage", "independent_render_phase", "reference_conditions_sha256")
    if (tuple(plan["arms"]) != ANCHOR_ARMS or any(plan[k] != old_plan[k] for k in plan_keys)
            or any(source[k] != old_source[k] for k in source_keys)):
        raise ValueError("The anchored calibration requires the same fitting registration, source and original generation settings")
    fit_path = args.current_root / plan["current"]["fit"]
    fit = read_pinned(fit_path, plan["current"]["sha256"])
    width = load_file(fit_path.with_name("conditions.safetensors"))["global_condition"].shape[-1]
    protected = set(fit["protected_held_scripts"])
    if protected.intersection(plan["cases"]["train"]):
        raise ValueError("A protected script entered the calibration")
    reference, reference_pin = read_conditions(plan["reference"], args.reference_root, plan, protected, width)
    current, current_pin = read_conditions(plan["current"], args.current_root, plan, protected, width)
    if source["reference_conditions_sha256"] != reference_pin or source["current_conditions_sha256"] != current_pin:
        raise ValueError("Recorded fitting speech was generated with a different condition checkpoint")

    rows, exact_high = join(archived, new, reference, current)
    baseline, selected, options = choose(rows, plan["policy"])
    chosen = [selected["low"], selected["medium"]]
    changed = chosen != [LOW, MEDIUM]
    args.out.mkdir(mode=0o700)
    report = args.out / "training-decision.json"
    write_json(report, {
        "plan_sha256": args.plan_sha256, "input_evidence": pins, "archives": plan["archives"],
        "training_scripts": len(rows), "same_high_waveforms": exact_high, "changed": changed,
        "baseline": baseline, "selected": selected,
        "options": [{k: v for k, v in item.items() if k != "rows"} for item in options],
    })
    checkpoint = args.out / "conditions.safetensors"
    vectors = bake(current, chosen, fit["styles"], {row["style"] for row in rows})
    save_file({"global_condition": vectors}, checkpoint)
    write_json(args.out / "summary.json", {
        "scope": "Shared low and medium cue schedule trained on original fitting speech. High conditions are copied exactly.",
        "plan_sha256": fit["plan_sha256"], "parent_fit_sha256": fit["parent_fit_sha256"],
        "protected_held_scripts": sorted(protected), "styles": fit["styles"], "grades": list(GRADES),
        "conditions_sha256": digest(checkpoint), "decision_sha256": digest(report), "initial_conditions_sha256": current_pin,
        "choices": [*chosen, "current-high"], "changed": changed,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "parent", "archive", "reference-root", "current-root", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("plan-sha256", "capture-sha256", "source-sha256", "clock-manifest-sha256"):
        parser.add_argument(f"--{name}", required=True)
    run(parser.parse_args())
