"""Freeze cue curves that keep unit conditioning and damp the upper increment."""

from argparse import ArgumentParser
from pathlib import Path

from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned
from prepare_joint_native_effort_validation import fitting_case_identity, read_review
from prepare_native_effort_interpolation import CLOCK_FILES, near_directions
from search_native_effort import BASELINE, PARAMETERS, prepare_panel


FRACTIONS = (25, 50, 75, 100)


def damp_curve(guarded, candidate, upper, degrees):
    condition, curve = candidate
    guarded_condition, guarded_curve = guarded
    excess = curve - guarded_curve + (condition - guarded_condition) / (upper - 1)
    return condition, curve - degrees * excess


def prepare(parent, parent_pin, interpolation, interpolation_pin, out):
    source = read_review(parent, parent_pin)
    repeat = read_review(interpolation, interpolation_pin)
    if (source.changed or repeat.changed or source.acoustic["zero_misses"] or repeat.acoustic["zero_misses"]
            or any(repeat.acoustic["shortlist"].values())
            or repeat.plan.get("prior_fitting_evidence_sha256") != parent_pin
            or source.plan["inputs"] != repeat.plan["inputs"]
            or fitting_case_identity(source.plan) != fitting_case_identity(repeat.plan)):
        raise ValueError("Require a complete acoustic rejection of the registered whole-condition interpolations")
    directions = near_directions(source)
    if not directions:
        raise ValueError("No measured near-miss direction has an acoustic improvement")
    for clock, file in CLOCK_FILES.items():
        receipt = read_pinned(source.root / file, source.decision["word_receipts"][clock])
        if len(receipt["rows"]) != source.acoustic["candidate_clips_to_transcribe"]:
            raise ValueError(f"The sealed {clock} fitting comparison is incomplete")

    checkpoint = source.root / "proposals.safetensors"
    if digest(checkpoint) != source.plan["proposals_sha256"]:
        raise ValueError("The measured source tensors changed")
    tensors = load_file(checkpoint)
    guarded = tuple(tensors[f"{BASELINE}.{name}"] for name in PARAMETERS)
    styles = source.plan["styles"]
    measurements = source.acoustic["by_style"]
    winners = {
        style: max(
            (arm for arm, admitted_styles in directions.items() if style in admitted_styles),
            key=lambda arm: (measurements[style][arm]["ordered"], -measurements[style][arm]["unit_mae_db"]),
            default=BASELINE,
        )
        for style in styles
    }
    candidate = tuple(torch.stack([tensors[f"{winners[style]}.{name}"][index] for index, style in enumerate(styles)])
                      for name in PARAMETERS)
    upper = max(source.plan["strengths"]) / 100
    if upper <= 1:
        raise ValueError("Damping requires a registered strength above the unit anchor")
    bank = {BASELINE: guarded}
    active = torch.tensor([winner != BASELINE for winner in winners.values()], dtype=torch.bool).unsqueeze(1)
    for fraction in FRACTIONS:
        condition, curve = damp_curve(guarded, candidate, upper, fraction / 100)
        bank[f"upper-damp-{fraction}"] = condition, torch.where(active, curve, guarded[1])
    prepare_panel(out, source.plan["inputs"], bank=bank, review={
        "source_fitting_evidence_sha256": parent_pin,
        "interpolation_fitting_evidence_sha256": interpolation_pin,
        "source_proposal_by_style": winners,
        "preserved_unit_strength": 100,
        "upper_strength": max(source.plan["strengths"]),
        "upper_damping_proportions": list(FRACTIONS),
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("parent", "interpolation", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("parent", "interpolation"):
        parser.add_argument(f"--{name}-sha256", required=True)
    args = parser.parse_args()
    prepare(args.parent.resolve(), args.parent_sha256, args.interpolation.resolve(), args.interpolation_sha256, args.out)
