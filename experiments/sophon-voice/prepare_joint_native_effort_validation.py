"""Fix the fitting-only winners from several reviews before rendering a shared held panel."""

from argparse import ArgumentParser
import math
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from search_native_effort import (
    BASELINE, PARAMETERS, SELECTION, STRENGTHS, VALIDATION_CANDIDATE, prepare_panel, prepare_validation,
)


def fitting_case_identity(plan):
    return sorted((row["id"], row["style"], row["actor"], row["script_sha256"], row["target_effort_delta_db"])
                  for row in plan["cases"])


def read_review(root, evidence_pin):
    evidence = root / "fitting-evidence.sha256"
    if digest(evidence) != evidence_pin:
        raise ValueError(f"Fitting evidence changed for {root.name}")
    subprocess.run(["sha256sum", "--strict", "--status", "-c", str(evidence)], check=True)
    pins = {Path(path).resolve(): checksum for checksum, path in
            (line.split("  ", 1) for line in evidence.read_text().splitlines())}
    plan_dir = root / "plan"
    decision_path = plan_dir / "fitting-decision.json"
    acoustic_path = plan_dir / "acoustic.json"
    if decision_path not in pins or acoustic_path not in pins:
        raise ValueError(f"The fitting evidence does not seal both decisions for {root.name}")
    decision_pin = pins[decision_path]
    decision = read_pinned(decision_path, decision_pin)
    plan = read_pinned(plan_dir / "search.json", decision["search_sha256"])
    acoustic_pin = pins[acoustic_path]
    acoustic = read_pinned(acoustic_path, acoustic_pin)
    selected = decision["selected"]
    changed = [style for style, arm in selected.items() if arm != BASELINE]
    if (plan.get("phase") is not None or plan["optimizer_validation_audio_opened"] is not False
            or plan["selection"] != SELECTION or plan["strengths"] != list(STRENGTHS)
            or decision["acoustic_sha256"] != acoustic_pin
            or acoustic["search_sha256"] != decision["search_sha256"]
            or acoustic["cases"] != len(plan["cases"]) or acoustic["recordings"] != len(plan["trials"])
            or set(selected) != set(plan["styles"]) or set(changed) != set(decision["updated_styles"])):
        raise ValueError(f"The fitting plan, waveform decision and scope disagree for {root.name}")
    for clock, relative in (("ctc", "ctc/summary.json"), ("whisper", "whisper.json")):
        if changed and pins.get(plan_dir / relative) != decision["word_receipts"][clock]:
            raise ValueError(f"The fitting evidence does not seal the {clock} word clock for {root.name}")
    return SimpleNamespace(root=plan_dir, plan=plan, decision=decision, acoustic=acoustic, changed=changed,
                           evidence_pin=evidence_pin, decision_pin=decision_pin,
                           search_pin=decision["search_sha256"])


def select_styles(reviews, styles):
    winners = {}
    for style in styles:
        ranked = []
        for name, review in reviews.items():
            if style not in review.changed:
                continue
            arm = review.decision["selected"][style]
            metrics = review.acoustic["by_style"][style][arm]
            expected = len(STRENGTHS) * sum(row["style"] == style for row in review.plan["cases"])
            ordered, steps, error = (metrics[key] for key in ("ordered", "steps", "unit_mae_db"))
            if not (type(ordered) is int and type(steps) is int and 0 <= ordered <= steps == expected
                    and steps > 0 and math.isfinite(error) and error >= 0):
                raise ValueError(f"Fitting metrics have invalid denominators for {name}/{style}")
            ranked.append((name, arm, ordered, error))
        if ranked:
            name, arm, ordered, error = max(ranked, key=lambda row: (row[2], -row[3]))
            winners[style] = {"review": name, "arm": arm, "ordered": ordered, "unit_mae_db": error}
    return winners


def prepare(reviews, out):
    if out.exists():
        raise FileExistsError(out)
    first = next(iter(reviews.values()))
    styles = first.plan["styles"]
    for review in reviews.values():
        if (review.plan["inputs"] != first.plan["inputs"] or review.plan["styles"] != styles
                or review.plan["optimizer_validation_count"] != first.plan["optimizer_validation_count"]
                or fitting_case_identity(review.plan) != fitting_case_identity(first.plan)):
            raise ValueError("Combined reviews must use the same warm start, fitting pairs and registered hold")

    with TemporaryDirectory(prefix=".joint-effort-", dir=out.parent) as temporary:
        work = Path(temporary)
        destination = work / "joint"
        destination.mkdir()
        banks = {}
        for index, (name, review) in enumerate(reviews.items()):
            if review.changed:
                staging = work / f"review-{index}"
                prepare_validation(SimpleNamespace(fitting_root=review.root, search_sha256=review.search_pin,
                                                   fitting_decision_sha256=review.decision_pin, out=staging))
                banks[name] = load_file(staging / "proposals.safetensors")

        winners = select_styles(reviews, styles)
        sources = destination / "fitting-sources.json"
        selection = destination / "fitting-selection.json"
        write_json(sources, {name: {"search_sha256": review.search_pin, "decision_sha256": review.decision_pin,
                                    "fitting_evidence_sha256": review.evidence_pin} for name, review in reviews.items()})
        write_json(selection, {"sources_sha256": digest(sources), "winners": winners,
                               "selection_rule": "Passing fitting directions, ranked by ordered steps, then lower unit effort error; ties use review order.",
                               "review_order": list(reviews), "optimizer_validation_audio_opened": False})
        if winners:
            first_bank = next(iter(banks.values()))
            baseline = tuple(first_bank[f"{BASELINE}.{name}"] for name in PARAMETERS)
            if any(not torch.equal(bank[f"{BASELINE}.{name}"], original) for bank in banks.values()
                   for name, original in zip(PARAMETERS, baseline, strict=True)):
                raise ValueError("Validated reviews do not share the same guarded condition tensors")
            candidate = tuple(torch.stack([banks[winners[style]["review"]][f"{VALIDATION_CANDIDATE}.{name}"][index]
                                           if style in winners else original[index]
                                           for index, style in enumerate(styles)])
                              for name, original in zip(PARAMETERS, baseline, strict=True))
            chosen = {style: f"{winners[style]['review']}/{winners[style]['arm']}" if style in winners else BASELINE
                      for style in styles}
            metadata = {"phase": "optimizer-validation", "fitting_search_sha256": digest(sources),
                        "fitting_decision_sha256": digest(selection), "chosen_by_style": chosen,
                        "changed_styles": list(winners), "fitting_provenance": "joint fitting review set"}
            prepare_panel(destination / "plan", first.plan["inputs"],
                          bank={BASELINE: baseline, VALIDATION_CANDIDATE: candidate}, validation=metadata)
        destination.rename(out)
    return winners


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--review", nargs=3, action="append", metavar=("NAME", "DIRECTORY", "EVIDENCE_SHA256"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    reviews = {}
    for name, root, evidence_pin in args.review:
        if not name or "/" in name or name in reviews:
            parser.error("Reviews require distinct names without slashes")
        reviews[name] = read_review(Path(root).resolve(), evidence_pin)
    winners = prepare(reviews, args.out)
    print("Selected fitting directions:", ", ".join(winners) if winners else "none", flush=True)


if __name__ == "__main__":
    main()
