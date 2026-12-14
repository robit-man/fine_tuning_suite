"""Extend a measured Whisper opening grid with exact native fitting captures."""

from argparse import ArgumentParser, Namespace
import os
from pathlib import Path

import numpy as np
import torch

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_whisper_spectrum import MAX_OPENING_CONTRAST, input_file
from fit_whisper_phone_objective import (
    RADII,
    band_basis,
    collect_examples,
    measure_grid,
    planned_directions,
    save_fit,
    select_grid,
    verify_parent_fit,
)
from whisper_lexical_targets import register_lexical_targets


def original_grid(plan):
    prior, registration, direction_plan = (
        input_file(plan[name]) for name in ("prior_fit", "parent_registration", "direction_plan")
    )
    basis = band_basis()
    directions = planned_directions(direction_plan, basis)
    if (prior["registration_sha256"] != plan["parent_registration"]["sha256"]
            or prior["direction_plan_sha256"] != plan["direction_plan"]["sha256"]
            or prior["opening_fade_frames"] != direction_plan["opening_fade_frames"]
            or prior["grid"]["directions"] != directions.tolist()
            or prior["original_pcm_exact"] != len(prior["grid"]["script_scores"])
            or len(prior["metrics"]) != 6):
        raise ValueError("Match the measured parent grid, opening duration, and all six objectives")
    adapter = input_file(registration["adapter"])
    checkpoint = Path(registration["adapter"]["path"]).with_name("spectral-residual.npz")
    verify_parent_fit(registration, adapter, checkpoint)
    if digest(checkpoint) != prior["parent_weights_sha256"]:
        raise ValueError("Use the same guarded spectral baseline as the recorded direction grid")
    with np.load(checkpoint, allow_pickle=False) as bundle:
        weights = {name: bundle[name] for name in ("coef", "bias")}
    return prior, registration, weights, basis, directions


def study_grid(plan):
    prior, parent, weights, basis, directions = original_grid(plan)
    if "contrast_plan" not in plan:
        return prior, parent, weights, basis, directions, max(RADII)
    contrast = input_file(plan["contrast_plan"])
    previous = input_file(plan["prior_extended_fit"])
    radius = contrast["radius"]
    directions = torch.as_tensor(contrast["directions"], dtype=torch.float64)
    if (contrast["extended_fit_sha256"] != plan["prior_extended_fit"]["sha256"]
            or previous["registration_sha256"] != plan["parent_registration"]["sha256"]
            or previous["metrics"] != prior["metrics"]
            or contrast["opening_fade_frames"] != prior["opening_fade_frames"]
            or not 0 < radius <= MAX_OPENING_CONTRAST or directions.ndim != 2 or directions.shape[1] != 2
            or not len(directions) or not torch.isfinite(directions).all()
            or not (directions.abs().sum(dim=1) > 0.).all() or not (directions.abs().sum(dim=1) <= 1.).all()
            or len(torch.unique(directions, dim=0)) != len(directions)):
        raise ValueError("The contrast plan must bind the prior grouped result and bounded signed opening directions")
    return prior, parent, weights, None, directions, radius


def bank_grid(args, plan):
    prior, parent, weights, basis, directions, radius = study_grid(plan)
    sources = plan["banks"][args.bank]
    capture, admission, voice = (
        input_file(sources[name]) for name in ("training_plan", "admission", "native_audit")
    )
    source_inventory = input_file(plan["native_bank"])
    original = args.bank == "original"
    allowed = source_inventory["banks"]["default" if original else args.bank]
    native_source = input_file(sources["stock_source"])
    held = input_file(plan["held_transcripts"])
    held_scripts = {row["script_sha256"] for row in held["selected"]}
    if original:
        if (basis is not None or sources["mels"] != parent["mels"] or sources["admission"] != parent["admission"]
                or sources["training_plan"]["sha256"] != prior["training_plan_sha256"]
                or sources["window_clock"]["sha256"] != prior["window_clock_sha256"]
                or sources["stock_source"]["sha256"] != prior["stock_source_sha256"]
                or sources["lexical_plan"]["sha256"] != prior["lexical_plan_sha256"]):
            raise ValueError("A new contrast grid must replay the same original pinned training controls")
        registered_scripts = {row["text_sha256"] for row in capture["pairs"]}
        actors = {row["actor"] for row in capture["pairs"]}
    else:
        registered_scripts = {row["text_sha256"] for row in source_inventory["scripts"]}
        actors = {args.bank}
    if (sources["native_audit"] != allowed["native_audit"] or capture["native_audit"] != allowed["native_audit"]
            or native_source["voice_sha256"] != voice["conditioning"]["sha256"]
            or voice["conditioning"]["sha256"] == source_inventory["withheld_conditioning_sha256"]
            or native_source["panel_sha256"] != capture["panel_sha256"]
            or {row["text_sha256"] for row in capture["pairs"]} != registered_scripts
            or registered_scripts & held_scripts
            or {row["actor"] for row in admission["rows"]} != actors
            or len(capture["pairs"]) != len(admission["rows"])):
        raise ValueError("Keep the registered fitting voices and scripts separate from qualification")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu or torch.cuda.device_count() != 1:
        raise ValueError("Use the single GPU reserved for the exact native bank replay")
    fraction = args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    if not 0 < fraction <= 1:
        raise ValueError("The native worker budget must fit its reserved GPU")
    torch.cuda.set_per_process_memory_fraction(fraction)
    torch.set_num_threads(3)
    effective = {**parent, "audit": sources["native_audit"], "mels": sources["mels"], "admission": sources["admission"]}
    lexical = input_file(sources["lexical_plan"])
    targets, coverage = register_lexical_targets(lexical, effective, sources["training_plan"]["sha256"], opening_objective=True)
    renderer = Namespace(
        training_plan=Path(sources["training_plan"]["path"]), training_plan_sha256=sources["training_plan"]["sha256"],
        window_clock=Path(sources["window_clock"]["path"]), window_clock_sha256=sources["window_clock"]["sha256"],
        stock=Path(sources["stock_source"]["path"]).parent, stock_source_sha256=sources["stock_source"]["sha256"],
        native_excitation_grid=True, ready_file=args.ready, gpu=args.gpu, upstream=args.upstream, model=Path(allowed["model"]),
    )
    examples = collect_examples(renderer, effective, input_file(parent["spectral"]), weights, basis, targets,
                                prior["opening_fade_frames"], guard_training_mels=None if original else parent["mels"])
    rows = measure_grid(examples, directions, radius=radius)
    if not original:
        for row in rows:
            row["id"] = f"{args.bank}/{row['id']}"
            row["actor"] = f"ears-native/{args.bank}"
    write_json(args.out, {"bank": args.bank, "plan_sha256": args.plan_sha256, "metrics": prior["metrics"],
                          "directions": directions.tolist(), "radius": radius, "original_pcm_exact": len(rows),
                          "lexical_coverage": coverage, "script_scores": rows})


def combine(args, plan):
    prior, parent, weights, basis, directions, radius = study_grid(plan)
    rows = [] if basis is None else list(prior["grid"]["script_scores"])
    bank_pins = {}
    for path, expected in args.score:
        score = read_pinned(Path(path), expected)
        name = score["bank"]
        admission = input_file(plan["banks"][name]["admission"])
        if name == "original":
            training = input_file(plan["banks"][name]["training_plan"])
            scripts = {row["id"]: row["text_sha256"] for row in training["pairs"]}
            admitted = {row["id"]: (scripts[row["id"]], row["actor"]) for row in admission["rows"] if row["admitted"]}
        else:
            admitted = {f"{name}/{row['id']}": (row["text_sha256"], f"ears-native/{name}")
                        for row in admission["rows"] if row["admitted"]}
        if (name in bank_pins or score["plan_sha256"] != args.plan_sha256 or score["metrics"] != prior["metrics"]
                or score["directions"] != directions.tolist() or score["original_pcm_exact"] != len(admitted)
                or score.get("radius", max(RADII)) != radius
                or len(score["script_scores"]) != len(admitted)
                or {row["id"]: (row["script"], row["actor"]) for row in score["script_scores"]} != admitted):
            raise ValueError("Use every registered additional original waveform on the same measured grid")
        bank_pins[name] = {"path": path, "sha256": expected}
        rows.extend(score["script_scores"])
    if (set(bank_pins) != set(plan["banks"]) or (basis is None and "original" not in bank_pins)
            or len({row["id"] for row in rows}) != len(rows)):
        raise ValueError("Keep every additional bank and one measurement per original recording")
    result, update = select_grid(rows, directions, prior["selection"], radius=radius)
    result.update(scope="Four script-disjoint folds on the original and supplemental Whisper fitting controls",
                  plan_sha256=parent["spectral"]["sha256"], registration_sha256=plan["parent_registration"]["sha256"],
                  admission_sha256=parent["admission"]["sha256"], parent_weights_sha256=prior["parent_weights_sha256"],
                  direction_plan_sha256=plan.get("contrast_plan", plan["direction_plan"])["sha256"],
                  extension_sha256=args.plan_sha256,
                  opening_fade_frames=prior["opening_fade_frames"], metrics=prior["metrics"], original_pcm_exact=len(rows),
                  max_norm_shift=prior["max_norm_shift"], measured_banks=bank_pins)
    save_fit(args.out, result, weights, basis, update, result["pooled"][0]["radius"])


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(required=True)
    measured = subcommands.add_parser("measure")
    measured.set_defaults(run=bank_grid)
    measured.add_argument("--bank", required=True)
    measured.add_argument("--gpu", required=True)
    measured.add_argument("--memory-mib", type=int, required=True)
    measured.add_argument("--ready", type=Path, required=True)
    measured.add_argument("--upstream", type=Path, required=True)
    grouped = subcommands.add_parser("combine")
    grouped.set_defaults(run=combine)
    grouped.add_argument("--score", nargs=2, action="append", required=True, metavar=("FILE", "SHA256"))
    for command in (measured, grouped):
        command.add_argument("--plan", type=Path, required=True)
        command.add_argument("--plan-sha256", required=True)
        command.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.run(args, read_pinned(args.plan, args.plan_sha256))
