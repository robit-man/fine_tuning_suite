"""Authorize and prepare the fresh original-audio optimizer comparison."""

from argparse import ArgumentParser
from collections import Counter
import math
import os
from pathlib import Path

import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_affect_references import capture_registered
from fit_waveform_vocal_effort import FEATURES, decode, features
from prepare_expanded_esd_effort_targets import sealed
from search_native_effort import (
    BASELINE, PARAMETERS, SELECTION, STRENGTHS, VALIDATION_CANDIDATE, checkpoint, read_asset, write_trial_plan,
)
from training_suite.training.sophon_voice.affect_strength import apply_strength
from training_suite.training.sophon_voice.data import transcript_digest


def asset(path, pin=None):
    return {"path": str(path.resolve()), "sha256": pin or digest(path)}


def check_selected(fit, baseline_pin, audit_pin, registration_pin, targets_pin, replay_pin, styles):
    grades = [grade / 100 for grade in STRENGTHS]
    guards = ("replay_code_loss", "replay_opening_code_loss")
    if (fit.get("inherit_strength_curve") is not True or fit.get("graded_lexical_common_descent") is not True
            or fit["initial_fit_sha256"] != baseline_pin or fit["audit_sha256"] != audit_pin
            or fit["registration_sha256"] != registration_pin or fit["targets_sha256"] != targets_pin
            or fit["native_lexical_replay_sha256"] != replay_pin or fit["styles"] != styles
            or fit["graded_latent_strengths"] != grades or fit["graded_lexical_guards"] != list(guards)
            or not fit.get("best")):
        raise ValueError("Fresh audio requires a selected condition from the registered guarded fit")
    prior, current = fit["baseline"], fit["best"]["metrics"]
    if (not math.isfinite(prior["loss"]) or not math.isfinite(current["loss"]) or current["loss"] >= prior["loss"]
            or any(not math.isfinite(current["graded_response"][str(level)][guard])
                   or not math.isfinite(prior["graded_response"][str(level)][guard])
                   or current["graded_response"][str(level)][guard] > prior["graded_response"][str(level)][guard]
                   for level in grades for guard in guards)):
        raise ValueError("The selected checkpoint must have passed every original inner guard")


def checked_inventory(reservation, registration, independent, styles):
    expect_styles = ["neutral", *styles]
    cases = {row["id"]: row for row in reservation["cases"]}
    scripts = {row["script_sha256"] for row in cases.values()}
    occupied = {row["text_sha256"] for row in registration["links"].values()}
    training_readers = {registration["links"][key]["speaker"] for key in registration["groups"]["train"]}
    outside = [row for rows in independent["cohorts"].values() for row in rows]
    if (len(cases) != len(reservation["cases"]) or len(scripts) != len(cases) or not cases
            or reservation["style_order"] != expect_styles or reservation["training_takes"] != 0
            or reservation["held_audio_accessed"] is not False or not reservation["mixed_role_row_groups_excluded"]
            or scripts & occupied or scripts & {row["script_sha256"] for row in outside}
            or set(reservation["readers"]) & (training_readers | {row["speaker"] for row in outside})
            or {row["speaker"] for row in cases.values()} != set(reservation["readers"])):
        raise ValueError("The fresh panel overlaps fitting or independent qualification or changes the registered cohort")
    for row in cases.values():
        if (row["split"] != "optimizer-validation" or transcript_digest(row["text"]) != row["script_sha256"]
                or set(row["takes"]) != set(expect_styles)
                or any((take["speaker_id"], transcript_digest(take["transcript"]), take["emotion"], take["language"])
                       != (row["speaker"], row["script_sha256"], style, "en") for style, take in row["takes"].items())):
            raise ValueError(f"Changed original text, speaker or direction on {row['id']}")
    return cases


def changed_directions(base, candidate, styles):
    return [style for index, style in enumerate(styles)
            if any(not torch.equal(apply_strength(base[PARAMETERS[0]][index], grade / 100, base[PARAMETERS[1]][index]),
                                   apply_strength(candidate[PARAMETERS[0]][index], grade / 100, candidate[PARAMETERS[1]][index]))
                   for grade in STRENGTHS)]


def authorize(args):
    plan = read_asset(asset(args.plan, args.plan_sha256))
    for metadata in plan["input_metadata"]:
        read_asset(metadata)
    assets = {Path(item["path"]).resolve(): item for item in plan["input_metadata"]}
    reservation = read_asset(assets[args.reservation])
    source = read_asset(assets[args.reservation.with_name("registration.json")])
    independent = read_asset(plan["independent_development_and_reserve"])
    fit_pins = sealed(args.fit_root, "condition-fit-evidence.sha256", args.fit_seal)
    condition_pins = sealed(args.fit_root, "condition-input.sha256", fit_pins[args.fit_root / "condition-input.sha256"])
    registry_path = args.fit_root / "condition-input/registration.json"
    candidate_path = args.fit_root / "condition-fit/summary.json"
    inputs = {"plan": asset(args.plan, args.plan_sha256), "reservation": assets[args.reservation],
              "hold": plan["independent_development_and_reserve"], "guarded": plan["baseline"],
              "candidate": asset(candidate_path, fit_pins[candidate_path]), "audit": asset(args.audit, args.audit_sha256),
              "calibration": asset(args.calibration, args.calibration_sha256),
              "registration": asset(registry_path, condition_pins[registry_path])}
    registration, fit, audit = (read_asset(inputs[key]) for key in ("registration", "candidate", "audit"))
    styles = plan["styles"]
    if (plan["held_audio_opened"] is not False or plan["checks"] != SELECTION
            or plan["levels_percent"] != ["0", *(str(grade) for grade in STRENGTHS)]
            or registration["fresh_optimizer_audio_opened"] is not False
            or registration["fresh_optimizer_registration_sha256"] != inputs["reservation"]["sha256"]):
        raise ValueError("The exact preregistration must predate fresh audio access")
    check_selected(fit, inputs["guarded"]["sha256"], args.audit_sha256, condition_pins[registry_path],
                   condition_pins[args.fit_root / "condition-input/targets/summary.json"],
                   condition_pins[args.fit_root / "condition-input/lexical-replay.json"], styles)
    cases = checked_inventory(reservation, registration, independent, styles)
    fitting_groups = {(take["shard"], take["group"]) for row in source["cases"] for take in row["takes"].values()}
    reserved_groups = {(take["shard"], take["group"]) for row in cases.values() for take in row["takes"].values()}
    if source["revision"] != reservation["revision"] or fitting_groups & reserved_groups:
        raise ValueError("Fresh acquisition must avoid every Parquet group opened for the new fitting tranche")
    if (len(cases) != plan["denominators"]["scripts"] or len(cases) * (len(styles) + 1) != plan["denominators"]["human_recordings"]
            or dict(Counter(row["speaker"] for row in cases.values())) != plan["readers"]):
        raise ValueError("The fresh inventory must account for every registered script and recording")
    baseline = read_asset(inputs["guarded"])
    if baseline["styles"] != styles or baseline["audit_sha256"] != args.audit_sha256:
        raise ValueError("The previous graded baseline must preserve original Talker identity")
    previous = checkpoint(Path(inputs["guarded"]["path"]), baseline, audit)
    candidate = checkpoint(candidate_path, fit, audit)
    if fit_pins[candidate_path.with_name("conditions.safetensors")] != fit["best"]["condition_sha256"]:
        raise ValueError("The exact selected tensors must be sealed before any held audio is opened")
    changed = changed_directions(previous, candidate, styles)
    if not changed:
        raise ValueError("The chosen candidate has no effective change at any registered strength")
    calibration = read_asset(inputs["calibration"])
    if calibration["features"] != list(FEATURES) or calibration["accepted_for_native_gradient_preflight"] is not True:
        raise ValueError("Use the already qualified original waveform readout")
    args.out.mkdir(mode=0o700)
    write_json(args.out / "access.json", {
        "scope": "Authorize a single selected condition on the fresh optimizer panel",
        "inputs": inputs, "styles": styles, "changed_styles": changed, "checks": SELECTION,
        "fit_seal_sha256": args.fit_seal, "held_audio_opened": False,
    })


def capture(root, access_pin):
    access = read_pinned(root / "access.json", access_pin)
    inputs, styles = access["inputs"], access["styles"]
    reservation, registration, independent = (read_asset(inputs[name]) for name in ("reservation", "registration", "hold"))
    cases = checked_inventory(reservation, registration, independent, styles)
    audit, candidate = (read_asset(inputs[name]) for name in ("audit", "candidate"))
    checkpoint(Path(inputs["candidate"]["path"]), candidate, audit)
    human = root / "human"
    human.mkdir(mode=0o700)
    capture_registered(root, cases, reservation["revision"], ["neutral", *styles], access_pin, "fresh-optimizer")


@torch.no_grad()
def prepare_render(root, access_pin, audio_pin):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Fresh optimizer target measurement requires explicit CPU scope")
    torch.set_num_threads(1)
    access = read_pinned(root / "access.json", access_pin)
    inputs, styles = access["inputs"], access["styles"]
    human = root / "human"
    audio = read_pinned(human / "audio.json", audio_pin)
    if audio["input_registration_sha256"] != access_pin:
        raise ValueError("The fresh source audio must bind the exact selected checkpoint access receipt")
    reservation, registration, independent = (read_asset(inputs[name]) for name in ("reservation", "registration", "hold"))
    cases = checked_inventory(reservation, registration, independent, styles)
    recordings = {(row["case"], row["style"]): row for row in audio["audio"]}
    if (len(recordings) != len(audio["audio"])
            or set(recordings) != {(key, style) for key in cases for style in ["neutral", *styles]}):
        raise ValueError("Scoring must preserve the full fresh audio denominator")
    coefficients = torch.tensor(read_asset(inputs["calibration"])["coefficients"], dtype=torch.float64)
    examples = []
    for key, case in cases.items():
        measured = {}
        for style in ["neutral", *styles]:
            row = recordings[key, style]
            path = human / "pcm" / f"{key}-{style}.wav"
            if (row["speaker"] != case["speaker"] or row["script_sha256"] != case["script_sha256"]
                    or row["file"] != f"pcm/{path.name}" or digest(path) != row["sha256"]):
                raise ValueError(f"Changed original held recording {key}/{style}")
            measured[style] = float(features(decode(path.read_bytes())) @ coefficients)
        for style in styles:
            examples.append(({"case": f"{key}-{style}", "style": style, "actor": case["speaker"],
                              "script_sha256": case["script_sha256"],
                              "waveform_effort_delta_db": measured[style] - measured["neutral"]}, case))
    audit = read_asset(inputs["audit"])
    bank = {arm: tuple(checkpoint(Path(inputs[name]["path"]), read_asset(inputs[name]), audit)[kind] for kind in PARAMETERS)
            for arm, name in ((BASELINE, "guarded"), (VALIDATION_CANDIDATE, "candidate"))}
    validation = {"phase": "optimizer-validation", "fitting_provenance": "Expanded guarded fit and preregistered fresh scripts",
                  "fitting_decision_sha256": inputs["candidate"]["sha256"], "fitting_search_sha256": inputs["plan"]["sha256"],
                  "changed_styles": access["changed_styles"], "optimizer_validation_audio_opened": True,
                  "chosen_by_style": {style: VALIDATION_CANDIDATE if style in access["changed_styles"] else BASELINE
                                      for style in styles}}
    write_trial_plan(root / "plan", inputs | {"human_audio": asset(human / "audio.json", audio_pin),
                                              "access": asset(root / "access.json", access_pin)},
                     bank, styles, examples, len(examples), validation=validation)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    auth = commands.add_parser("authorize")
    for name in ("plan", "reservation", "fit-root", "audit", "calibration", "out"):
        auth.add_argument(f"--{name}", type=lambda value: Path(value).resolve(), required=True)
    for name in ("plan-sha256", "fit-seal", "audit-sha256", "calibration-sha256"):
        auth.add_argument(f"--{name}", required=True)
    for command in ("capture", "prepare-render"):
        parser = commands.add_parser(command)
        parser.add_argument("--root", type=Path, required=True)
        parser.add_argument("--access-pin", required=True)
        if command == "prepare-render":
            parser.add_argument("--audio-pin", required=True)
    options = cli.parse_args()
    if options.action == "authorize":
        authorize(options)
    elif options.action == "capture":
        capture(options.root, options.access_pin)
    else:
        prepare_render(options.root, options.access_pin, options.audio_pin)
