"""Register a new native fit from intervals between measured, fitting-only steps."""

from argparse import ArgumentParser
from copy import deepcopy
from math import isfinite
from pathlib import Path

from audit_opening_breath import read_pinned, write_json


def feasible_interval(left, right):
    """Return the interpolated interval that preserves all measured guards."""
    low, high = 0., 1.
    for left_grade, right_grade in zip(left, right, strict=True):
        for start, end in zip(left_grade, right_grade, strict=True):
            if not isfinite(start) or not isfinite(end):
                raise ValueError("A measured objective change is nonfinite")
            if start > 0 and end > 0:
                return None
            if start > 0:
                low = max(low, start / (start - end))
            elif end > 0:
                high = min(high, start / (start - end))
    if low >= high:
        return None
    midpoint = (low + high) / 2
    if not any((1 - midpoint) * a[0] + midpoint * b[0] < 0 for a, b in zip(left, right, strict=True)):
        return None
    return low, high


def propose_for_batch(batch):
    """Find the widest promising gap while retaining exact replay as the gate."""
    if batch["accepted_radius"] is not None:
        return None
    samples = sorted(batch["trials"], key=lambda row: row["condition_step_l2"])
    before = batch["before"]

    def changes(sample):
        return [[b - a for a, b in zip(old, new, strict=True)]
                for old, new in zip(before, sample["losses"], strict=True)]

    gaps = []
    for left, right in zip(samples, samples[1:]):
        interval = feasible_interval(changes(left), changes(right))
        if interval is None:
            continue
        start, end = left["condition_step_l2"], right["condition_step_l2"]
        low, high = (start + (end - start) * fraction for fraction in interval)
        gaps.append((low, high, start, end))
    if not gaps:
        return None
    low, high, start, end = max(gaps, key=lambda gap: gap[1] - gap[0])
    radii = [low + (high - low) * fraction for fraction in (.5, .25, .75)]
    return {"style": batch["style"], "measured_endpoints": [start, end],
            "interpolated_interval": [low, high], "proposed_radii": radii}


def refine(plan, fit, plan_sha256, fit_sha256):
    registered = [(batch["style"], batch["cases"]) for batch in plan["batches"]]
    measured = [(batch["style"], batch["cases"]) for batch in fit["batches"]]
    if (fit["contract"]["plan_sha256"] != plan_sha256 or measured != registered
            or len({style for style, _ in registered}) != len(registered)
            or fit["initial_fit_sha256"] != plan["inputs"]["guarded"]["sha256"]
            or fit["graded_latent_strengths"] != plan["strengths"]
            or not fit["objectives"] or fit["objectives"][0] != "native_mel_effort"
            or fit["optimizer_validation_audio_opened"] is not False
            or plan["optimizer_validation_audio_opened"] is not False):
        raise ValueError("Refinement requires the sealed whole-affect fit and its original fitting plan")

    original = plan["line_search_l2_radii"]
    for batch in fit["batches"]:
        attempted = [trial["condition_step_l2"] for trial in batch["trials"]]
        accepted = [trial["condition_step_l2"] for trial in batch["trials"] if trial["accepted"]]
        radius = batch["accepted_radius"]
        if (attempted != original[:len(attempted)] or accepted != ([] if radius is None else [radius])
                or (radius is not None and radius != attempted[-1])
                or (attempted and radius is None and attempted != original)):
            raise ValueError("The finite-step evidence does not match the registered search")

    proposals = [proposal for batch in fit["batches"] if (proposal := propose_for_batch(batch)) is not None]
    if not proposals:
        return None
    new_radii = {radius for item in proposals for radius in item["proposed_radii"]}
    retained = {batch["accepted_radius"] for batch in fit["batches"] if batch["accepted_radius"] is not None}
    adjusted = deepcopy(plan)
    adjusted["line_search_l2_radii"] = sorted(new_radii | retained, reverse=True)
    adjusted["radius_refinement"] = {"prior_plan_sha256": plan_sha256, "prior_fit_sha256": fit_sha256,
                                     "proposals": proposals, "retained_radii": sorted(retained, reverse=True),
                                     "method": "Interpolate fitting losses only to propose exact native replays."}
    return adjusted


def main():
    parser = ArgumentParser(description=__doc__)
    for field in ("plan", "fit", "out"):
        parser.add_argument(f"--{field}", required=True, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--fit-sha256", required=True)
    args = parser.parse_args()
    plan = read_pinned(args.plan, args.plan_sha256)
    fit = read_pinned(args.fit, args.fit_sha256)
    result = refine(plan, fit, args.plan_sha256, args.fit_sha256)
    if result is None:
        raise SystemExit("No measured interval proposed an eligible step. Inspect the fitting receipts.")
    if args.out.exists():
        raise FileExistsError(args.out)
    write_json(args.out, result)


if __name__ == "__main__":
    main()
