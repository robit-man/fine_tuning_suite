"""Register fitting-only waveform probes around a native condition that missed acoustic review."""

from argparse import ArgumentParser
from pathlib import Path

from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned
from search_native_effort import BASELINE, PARAMETERS, SELECTION, VALIDATION_CANDIDATE, prepare_panel


PROBES = {
    "condition-plus": (.5, 0.),
    "condition-minus": (-.5, 0.),
    "curvature-plus": (0., .5),
    "curvature-minus": (0., -.5),
    "joint-half": (.5, .5),
}


def prepare(run, plan_pin, acoustic_pin, decision_pin, out):
    plan = read_pinned(run / "search.json", plan_pin)
    acoustic = read_pinned(run / "acoustic.json", acoustic_pin)
    decision = read_pinned(run / "fitting-decision.json", decision_pin)
    changed = plan["declared_changed_styles"]
    if (plan.get("phase") is not None or plan["optimizer_validation_audio_opened"] is not False
            or plan["selection"] != SELECTION or plan["proposals"] != [BASELINE, VALIDATION_CANDIDATE]
            or acoustic["search_sha256"] != plan_pin or decision["search_sha256"] != plan_pin
            or decision["acoustic_sha256"] != acoustic_pin or acoustic["zero_misses"]
            or acoustic["cases"] != len(plan["cases"]) or acoustic["recordings"] != len(plan["trials"])):
        raise ValueError("The follow-up requires a complete native fitting waveform decision with exact neutral audio")
    targets = [style for style in changed if decision["selected"][style] == BASELINE
               and VALIDATION_CANDIDATE not in acoustic["shortlist"][style]]
    if not targets:
        raise ValueError("No changed direction missed the fitting acoustic screen")

    path = run / "proposals.safetensors"
    if digest(path) != plan["proposals_sha256"]:
        raise ValueError("The emitted fitting condition bank changed")
    tensors = load_file(path)
    baseline = tuple(tensors[f"{BASELINE}.{name}"] for name in PARAMETERS)
    update = tuple(tensors[f"{VALIDATION_CANDIDATE}.{name}"] - tensor
                   for name, tensor in zip(PARAMETERS, baseline, strict=True))
    active = torch.tensor([style in targets for style in plan["styles"]], dtype=torch.bool).unsqueeze(1)
    directions = tuple(torch.where(active, step, 0.) for step in update)
    probes = {BASELINE: baseline}
    for name, coefficients in PROBES.items():
        proposed = tuple(base + gain * step for base, gain, step in zip(baseline, coefficients, directions, strict=True))
        if any(not torch.equal(previous, value) for previous, value in zip(baseline, proposed, strict=True)):
            probes[name] = proposed
    if len(probes) == 1:
        raise ValueError("The measured acoustic miss has no changed condition to probe")

    prepare_panel(out, plan["inputs"], bank=probes, review={
        "prior_fitting_search_sha256": plan_pin,
        "prior_fitting_acoustic_sha256": acoustic_pin,
        "prior_fitting_decision_sha256": decision_pin,
        "probed_directions": targets,
        "component_probe_coefficients": {name: PROBES[name] for name in probes if name != BASELINE},
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    for field in ("plan-sha256", "acoustic-sha256", "decision-sha256"):
        parser.add_argument(f"--{field}", required=True)
    args = parser.parse_args()
    prepare(args.run, args.plan_sha256, args.acoustic_sha256, args.decision_sha256, args.out)
