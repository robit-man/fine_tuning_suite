"""Fit a shared native strength schedule with measured original Talker PCM."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_grade_training_replay import CALIBRATION_FAMILIES, GRADES, calibration_vectors, read_conditions
from compare_native_expression import read_clocks
from score_native_grade_response import blocks, compare, errors, measure_case, registration, style_mean


FAMILIES = ("reference", "current", "repaired", *CALIBRATION_FAMILIES)
BASELINE = tuple(f"reference-{grade}" for grade in GRADES)


def load_panel(parent, root, pins):
    if digest(root / "clock-evidence.sha256") != pins["clock_manifest_sha256"]:
        raise ValueError(f"The independent word-clock manifest changed: {root}")
    plan, cases, arms = registration(SimpleNamespace(root=root, parent=parent,
                                                     plan_sha256=pins["plan_sha256"], split="train"))
    folder = root / "capture-train"
    source = read_pinned(folder / "source.json", pins["source_sha256"])
    capture = read_pinned(folder / "summary.json", pins["capture_sha256"])
    native = {row["id"]: row for row in capture["rows"]}
    expected = {f"{case['id']}-{arm}" for case in cases for arm in arms}
    if (source["response_plan_sha256"] != pins["plan_sha256"] or source["response_split"] != "train"
            or list(arms) != source["arms"] or set(native) != expected
            or not len(native) == len(capture["rows"]) == capture["replay_exact"]):
        raise ValueError(f"Expected the complete training-only captured response panel: {root}")
    rows = []
    for index, group in enumerate(blocks(cases)):
        matched = {f"{row['id']}-{arm}": native[f"{row['id']}-{arm}"] for row in group for arm in arms}
        clocks = read_clocks(root / f"clock-train/block-{index:02d}", matched)
        rows.extend(measure_case(row, arms, matched, clocks, folder) for row in group)
    return plan, source, rows


def join_panels(original, repaired, proposed):
    if not (len(original) == len(repaired) == len(proposed)) or not original:
        raise ValueError("Every condition must cover the same training scripts")
    result = []
    for baseline, repair, fresh in zip(original, repaired, proposed, strict=True):
        fields = ("id", "style", "text", "targets")
        if any(baseline[field] != other[field] for other in (repair, fresh) for field in fields):
            raise ValueError("Training transcripts or original provider targets differ")
        corrected = {f"repaired-{grade}": repair["arms"][f"current-{grade}"] for grade in GRADES}
        result.append({**baseline, "arms": {**baseline["arms"], **corrected, **fresh["arms"]}})
    return result


def score_curve(rows, policy, arms):
    labels = {"stock", *BASELINE, *arms}
    paired = [{**row, "arms": {arm: row["arms"][arm] for arm in labels}} for row in rows]
    result = compare(paired, policy, *arms, (BASELINE[0], BASELINE[-1]))
    ordered = []
    for row in result["rows"]:
        progression = row["strong_target_projection"] or [0., 0., 0.]
        count = sum(right > left + 1e-8 for left, right in zip([0., *progression[:-1]], progression, strict=True))
        ordered.append((row["style"], count / len(GRADES)))
    result["style_balanced_order"] = style_mean(ordered)
    result["baseline_word_regressions"] = sum(
        after > before for row in rows for arm, baseline in zip(arms, BASELINE, strict=True)
        for after, before in zip(row["arms"][arm]["word_edits"], row["arms"][baseline]["word_edits"], strict=True)
    )
    result["eligible"] = result["eligible"] and result["baseline_word_regressions"] == 0
    return result


def fixed_support_endpoints(rows, policy, low, high):
    """Charge missing candidate cells against the same baseline support as measured cells."""
    scales = np.asarray(policy["axis_scales"])
    delta = policy["huber_delta"]
    measured = [[], []]
    for row in rows:
        indices = tuple(row["targets"])
        values = {arm: np.asarray([row["arms"][arm]["word_axes"][index] for index in indices], dtype=float)
                  .reshape(-1, len(scales)) for arm in {"stock", *BASELINE, low, high}}
        common = np.logical_and.reduce([np.isfinite(values[arm]) for arm in ("stock", *BASELINE)])
        if not common.any():
            continue
        gold = np.asarray(list(row["targets"].values()), dtype=float).reshape(-1, len(scales), 2)
        for grade, (picked, reference) in enumerate(zip((low, high), (BASELINE[0], BASELINE[-1]), strict=True)):
            neutral = values["stock"]
            actual = errors(values[picked] - neutral, gold[..., grade], scales, delta)
            base = errors(values[reference] - neutral, gold[..., grade], scales, delta)
            missing_cost = np.maximum(base, delta)
            loss = np.where(np.isfinite(actual), actual, missing_cost)[common].mean()
            measured[grade].append((row["style"], float(loss)))
    return list(map(style_mean, measured))


def select_curve(rows, policy, *, penalize_missing=False):
    baseline = score_curve(rows, policy, BASELINE)
    curves = []
    for families in product(FAMILIES, repeat=len(GRADES)):
        arms = tuple(f"{family}-{grade}" for family, grade in zip(families, GRADES, strict=True))
        item = score_curve(rows, policy, arms)
        item["baseline_cells_lost"] = baseline["scored_cells"] - item["scored_cells"]
        if penalize_missing:
            endpoints = fixed_support_endpoints(rows, policy, arms[0], arms[-1])
            item["fixed_support_endpoint_loss"] = endpoints
            item["fixed_support_agreement"] = all(
                new is not None and old is not None and new < old - 1e-12
                for new, old in zip(endpoints, baseline["candidate_endpoint_loss"], strict=True)
            )
            item["eligible"] = item["eligible"] and item["fixed_support_agreement"]
        else:
            item["eligible"] = item["eligible"] and item["baseline_cells_lost"] == 0
        curves.append(item)
    loss_key = "fixed_support_endpoint_loss" if penalize_missing else "candidate_endpoint_loss"
    comparable = [item for item in curves
                  if (item["coverage_pass"] if penalize_missing else item["baseline_cells_lost"] == 0)
                  and all(value is not None for value in item[loss_key])]
    if not comparable:
        raise ValueError("No candidate retained the registered acoustic coverage of its reference")
    selected = min(comparable, key=lambda item: (
        not item["eligible"], item["additional_word_checks"], item["baseline_word_regressions"],
        not item["ordinal_pass"], -item["style_balanced_order"] * item["scored_cells"] / baseline["scored_cells"],
        not item.get("fixed_support_agreement", item["target_agreement_pass"]), sum(item[loss_key]),
    ))
    return baseline, selected, curves


def bake_conditions(rows, chosen, reference, current, repaired, styles):
    """Use one global grade schedule while retaining each native style direction."""
    fitted = {row["style"] for row in rows}
    result = []
    for style in styles:
        anchor = reference[style]
        if style not in fitted:
            result.append(anchor)
            continue
        proposals = calibration_vectors(anchor, current[style], repaired[style])
        for family, values in (("reference", anchor), ("current", current[style]), ("repaired", repaired[style])):
            proposals.update({f"{family}-{grade}": vector for grade, vector in zip(GRADES, values, strict=True)})
        result.append(torch.stack([proposals[name] for name in chosen]))
    return torch.stack(result).cpu().contiguous()


def run(args):
    proposed_pins = {"plan_sha256": args.plan_sha256, "capture_sha256": args.capture_sha256,
                     "source_sha256": args.source_sha256, "clock_manifest_sha256": args.clock_manifest_sha256}
    plan, source, generated = load_panel(args.parent, args.root, proposed_pins)
    original_plan, original_source, original = load_panel(args.parent, args.archive, plan["archives"]["original"])
    repair_plan, repair_source, corrected = load_panel(args.parent, args.archive / "training-check", plan["archives"]["repaired"])
    shared = ("audit_sha256", "upstream_commit", "voice_sha256", "model", "seed", "punctuation_fit_sha256", "weight_storage")
    plan_fields = ("registration_sha256", "source_response_plan_sha256", "fit_sha256", "cases")
    for prior_plan, prior_source in ((original_plan, original_source), (repair_plan, repair_source)):
        if (any(source[field] != prior_source[field] for field in shared)
                or any(plan[field] != prior_plan[field] for field in plan_fields)):
            raise ValueError("Archive and proposed training evidence used different sources or fixtures")
    ref_path = args.reference_root / plan["reference"]["fit"]
    inherited = read_pinned(ref_path, plan["reference"]["sha256"])
    width = load_file(ref_path.with_name("conditions.safetensors"))["global_condition"].shape[-1]
    protected = inherited["protected_held_scripts"]
    if set(protected).intersection(plan["cases"]["train"]):
        raise ValueError("A protected example entered calibration")
    conditions = {}
    for field, root in (("reference", args.reference_root), ("current", args.current_root), ("repaired", args.archive)):
        conditions[field], checksum = read_conditions(plan[field], root, plan, protected, width)
        if source[f"{field}_conditions_sha256"] != checksum:
            raise ValueError(f"Captured proposals used different {prefix} conditions")
    if (original_source["reference_conditions_sha256"] != source["reference_conditions_sha256"]
            or original_source["current_conditions_sha256"] != source["current_conditions_sha256"]
            or repair_source["current_conditions_sha256"] != source["repaired_conditions_sha256"]):
        raise ValueError("Reused measurements correspond to different voice coefficients")

    rows = join_panels(original, corrected, generated)
    baseline, selected, curves = select_curve(rows, plan["policy"], penalize_missing=args.fixed_support_penalty)
    chosen = [selected[grade] for grade in GRADES]
    args.out.mkdir(mode=0o700)
    report = args.out / "training-decision.json"
    write_json(report, {
        "plan_sha256": args.plan_sha256, "proposed_inputs": proposed_pins, "archives": plan["archives"],
        "training_scripts": len(rows), "reference": baseline, "selected": selected,
        "curves": [{key: value for key, value in item.items() if key != "rows"} for item in curves],
    })
    if tuple(chosen) == BASELINE:
        print("Calibration selected the verified starting conditions. No new held rendering is needed.", flush=True)
        return
    weights = args.out / "conditions.safetensors"
    vectors = bake_conditions(rows, chosen, **conditions, styles=inherited["styles"])
    save_file({"global_condition": vectors}, weights)
    write_json(args.out / "summary.json", {
        "scope": "Shared native strength schedule fitted from original PCM on training-only scripts",
        "plan_sha256": inherited["plan_sha256"], "parent_fit_sha256": inherited["parent_fit_sha256"],
        "protected_held_scripts": protected, "styles": inherited["styles"], "grades": list(GRADES),
        "conditions_sha256": digest(weights), "decision_sha256": digest(report), "chosen": chosen,
        "training_eligible": selected["eligible"], "proposal_plan_sha256": args.plan_sha256,
    })
    print(f"Frozen {' / '.join(chosen)} after {len(curves)} generated-response schedules.", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "parent", "archive", "reference-root", "current-root", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("plan-sha256", "capture-sha256", "source-sha256", "clock-manifest-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--fixed-support-penalty", action="store_true",
                        help="Score endpoint errors over fixed baseline support with explicit missing-cell loss")
    run(parser.parse_args())
