"""Reserve held metadata and admit only a fully scored waveform-fitted condition."""

from argparse import ArgumentParser
from pathlib import Path

from safetensors.torch import load_file, save_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from prepare_expanded_esd_effort_targets import sealed
from prepare_fresh_native_effort import asset, checked_inventory, changed_directions
from register_esd_effort_expansion import build_registration
from search_native_effort import BASELINE, PARAMETERS, SELECTION, read_asset


def reserve(root, previous_fit_path, previous_fit_pin, out):
    pins = sealed(root, "execution.sha256")
    plan = read_pinned(root / "plan/search.json", pins[root / "plan/search.json"])
    inputs = plan["inputs"]
    prior = read_asset(inputs["prior_optimizer"])
    previous_fit = read_pinned(previous_fit_path, previous_fit_pin)
    sources = read_asset(inputs["sources"])
    independent = read_asset(inputs["hold"])
    earlier = {Path(name): read_pinned(Path(name), pin) for name, pin in sources["parent_registrations"].items()}
    original, = (path for path in earlier if (path.parent / "inventory.json").is_file())
    inventory_path = original.parent / "inventory.json"
    inventory = read_pinned(inventory_path, sources["inventory_sha256"])
    excluded = [read_pinned(Path(path), pin) for original in earlier.values()
                for path, pin in original.get("excluded_receipts", {}).items()]
    excluded.extend(read_asset(inputs[key]) for key in ("expanded_source", "closed_optimizer"))
    excluded.append(plan["cases"])
    reservation = build_registration(
        previous_fit, prior, sources, inventory, independent, list(earlier.values()), excluded,
        previous_fit_pin, inputs["prior_optimizer"]["sha256"],
        quotas={"optimizer-validation": {"short": 18}}, bands={"short": (4, 7)}, label="esd-emitted",
    )["optimizer-validation"]
    reservation["scope"] = "Reserve 36 previously unused four-to-seven-word scripts for the emitted-fit optimizer gate"
    reservation["current_fitting_search_sha256"] = pins[root / "plan/search.json"]
    reservation["previous_expanded_optimizer_sha256"] = inputs["closed_optimizer"]["sha256"]
    write_json(out, reservation)


def authorize(root, reservation_path, reservation_pin, fit_registry_path, fit_registry_pin, out):
    fitting = sealed(root, "fitting-evidence.sha256")
    execution = sealed(root, "execution.sha256")
    run = root / "plan"
    search_pin = execution[run / "search.json"]
    decision_pin = fitting[run / "fitting-decision.json"]
    plan = read_pinned(run / "search.json", search_pin)
    decision = read_pinned(run / "fitting-decision.json", decision_pin)
    acoustic = read_pinned(run / "acoustic.json", fitting[run / "acoustic.json"])
    reservation = read_pinned(reservation_path, reservation_pin)
    registry = read_pinned(fit_registry_path, fit_registry_pin)
    inputs = plan["inputs"]
    styles, chosen = plan["styles"], decision["selected"]
    if (plan.get("fitting_duration_guard") is not True or plan["optimizer_validation_audio_opened"] is not False
            or plan["selection"] != SELECTION or reservation["current_fitting_search_sha256"] != search_pin
            or reservation["previous_expanded_optimizer_sha256"] != inputs["closed_optimizer"]["sha256"]
            or registry["fresh_optimizer_registration_sha256"] != inputs["closed_optimizer"]["sha256"]
            or decision["search_sha256"] != search_pin or acoustic["search_sha256"] != search_pin
            or decision["acoustic_sha256"] != fitting[run / "acoustic.json"] or acoustic["zero_misses"]
            or acoustic["cases"] != len(plan["cases"]) or acoustic["recordings"] != len(plan["trials"])
            or set(chosen) != set(styles) or any(arm not in plan["proposals"] for arm in chosen.values())
            or decision["word_receipts"] != {"ctc": fitting[run / "ctc/summary.json"],
                                             "whisper": fitting[run / "whisper.json"]}):
        raise ValueError("The complete waveform selection and fresh reservation must bind the same fit")
    changed = [style for style in styles if chosen[style] != BASELINE]
    if (not changed or set(changed) != set(decision["updated_styles"]) or any(
            chosen[style] not in acoustic["shortlist"][style]
            or acoustic["duration_misses"][style][chosen[style]]
            or decision["lexical"][style][chosen[style]]["passed"] is not True
            for style in changed)):
        raise ValueError("Fresh audio access requires an original effort, duration and word fitting winner")
    protected = [*plan["cases"], *read_asset(inputs["prior_optimizer"])["cases"],
                 *read_asset(inputs["closed_optimizer"])["cases"]]
    independent = read_asset(inputs["hold"])
    cases = checked_inventory(reservation, registry, independent, styles)
    if {row["script_sha256"] for row in cases.values()} & {row["script_sha256"] for row in protected}:
        raise ValueError("Reuse of fitting or previous optimizer scripts is prohibited")
    prior_groups = {(take["shard"], take["group"]) for row in read_asset(inputs["expanded_source"])["cases"]
                    for take in row["takes"].values()}
    if prior_groups & {(take["shard"], take["group"]) for row in cases.values() for take in row["takes"].values()}:
        raise ValueError("The fresh Parquet groups overlap fitting audio")
    bank = run / "proposals.safetensors"
    if execution[bank] != plan["proposals_sha256"]:
        raise ValueError("The exact fitting proposal bank is required")
    tensors = load_file(bank)
    base = {kind: tensors[f"{BASELINE}.{kind}"] for kind in PARAMETERS}
    candidate = {kind: torch.stack([tensors[f"{chosen[style]}.{kind}"][i] for i, style in enumerate(styles)])
                 for kind in PARAMETERS}
    if changed_directions(base, candidate, styles) != changed:
        raise ValueError("The assembled winner must match the selected changes at all levels")
    out.mkdir(mode=0o700)
    path = out / "conditions.safetensors"
    save_file(candidate, path)
    summary = out / "selected-fit.json"
    write_json(summary, {"styles": styles, "voice_sha256": read_asset(inputs["audit"])["conditioning"]["sha256"],
                         "fitting_decision_sha256": decision_pin, "fitting_search_sha256": search_pin,
                         "chosen_by_style": chosen, "best": {"condition_sha256": digest(path)}})
    write_json(out / "access.json", {
        "scope": "Authorize the waveform-fitted condition on the preregistered fresh optimizer scripts",
        "styles": styles, "changed_styles": changed, "checks": SELECTION, "held_audio_opened": False,
        "inputs": {name: inputs[name] for name in ("hold", "guarded", "audit", "calibration")}
        | {"plan": asset(run / "search.json", search_pin), "reservation": asset(reservation_path, reservation_pin),
           "candidate": asset(summary), "registration": asset(fit_registry_path, fit_registry_pin)},
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    for action, paths, pins in (
        ("reserve", ("root", "previous-fit", "out"), ("previous-fit-pin",)),
        ("authorize", ("root", "reservation", "fit-registry", "out"), ("reservation-pin", "fit-registry-pin")),
    ):
        parser = commands.add_parser(action)
        for name in paths:
            parser.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
        for name in pins:
            parser.add_argument(f"--{name}", required=True)
    args = cli.parse_args()
    if args.action == "reserve":
        reserve(args.root, args.previous_fit, args.previous_fit_pin, args.out)
    else:
        authorize(args.root, args.reservation, args.reservation_pin, args.fit_registry, args.fit_registry_pin, args.out)
