"""Register intermediate fitting conditions around measured near-miss directions."""

from argparse import ArgumentParser
from pathlib import Path

from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned
from prepare_joint_native_effort_validation import read_review
from search_native_effort import BASELINE, PARAMETERS, STRENGTHS, prepare_panel


FRACTIONS = (25, 50, 75)
CLOCK_FILES = {"ctc": "ctc/summary.json", "whisper": "whisper.json"}


def near_directions(review):
    plan = review.plan
    limit = plan["selection"]["max_added_word_edits_at_each_strength_each_clock"]
    directions = {}
    for style, arms in review.acoustic["shortlist"].items():
        for arm in arms:
            outcome = review.decision["lexical"][style][arm]
            clocks = outcome["word_clocks"]
            if clocks.keys() != CLOCK_FILES.keys() or any(
                strengths.keys() != {str(grade) for grade in STRENGTHS}
                for strengths in clocks.values()
            ):
                raise ValueError("Each acoustically eligible arm needs both word clocks at every strength")
            overage = max(
                score["trial_edits"] - score["baseline_edits"] - limit
                for strengths in clocks.values() for score in strengths.values()
            )
            if outcome["passed"] is not False or overage <= 0:
                raise ValueError("A completed rejection must exceed the registered word allowance")
            if overage == 1:
                directions.setdefault(arm, []).append(style)
    return directions


def prepare(root, evidence_pin, out):
    source = read_review(root, evidence_pin)
    if source.changed or source.acoustic["zero_misses"]:
        raise ValueError("Interpolation requires exact neutral audio and no existing fitting winner")
    directions = near_directions(source)
    if not directions:
        raise ValueError("No acoustically improving direction was within one added word edit of admission")
    for clock, file in CLOCK_FILES.items():
        receipt = read_pinned(source.root / file, source.decision["word_receipts"][clock])
        if len(receipt["rows"]) != source.acoustic["candidate_clips_to_transcribe"]:
            raise ValueError(f"The sealed {clock} receipt did not finish the whole shortlist")

    source_bank = source.root / "proposals.safetensors"
    if digest(source_bank) != source.plan["proposals_sha256"]:
        raise ValueError("The measured fitting condition tensors changed")
    tensors = load_file(source_bank)
    baseline = tuple(tensors[f"{BASELINE}.{name}"] for name in PARAMETERS)
    bank = {BASELINE: baseline}
    probes = {}
    for arm, styles in directions.items():
        active = torch.tensor([style in styles for style in source.plan["styles"]], dtype=torch.bool).unsqueeze(1)
        steps = tuple(
            torch.where(active, tensors[f"{arm}.{name}"] - guarded, 0.)
            for name, guarded in zip(PARAMETERS, baseline, strict=True)
        )
        for percent in FRACTIONS:
            name = f"{arm}-{percent}"
            gain = percent / 100
            bank[name] = tuple(guarded + gain * step for guarded, step in zip(baseline, steps, strict=True))
            probes[name] = {"measured_direction": arm, "fraction": gain, "styles": styles}

    prepare_panel(out, source.plan["inputs"], bank=bank, review={
        "prior_fitting_evidence_sha256": evidence_pin,
        "prior_fitting_search_sha256": source.search_pin,
        "prior_fitting_decision_sha256": source.decision_pin,
        "interpolated_directions": probes,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--evidence-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.review.resolve(), args.evidence_sha256, args.out)
