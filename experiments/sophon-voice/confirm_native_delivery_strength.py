"""Bind an admitted strength schedule and score it on a previously sealed independent panel."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from audit_opening_breath import read_pinned, write_json
from calibrate_native_delivery_strength import report_group, score_capture_rows


def pinned_input(path, checksum):
    payload = read_pinned(path, checksum)
    return {"path": str(path.resolve()), "sha256": checksum}, payload


def lock(args):
    panel_pin, panel = pinned_input(args.panel, args.panel_sha256)
    training_pin, training = pinned_input(args.training_registration, args.training_registration_sha256)
    selection_pin, selected = pinned_input(args.selection, args.selection_sha256)
    feature_pin, features = pinned_input(args.reference_features, args.reference_features_sha256)
    proposal = selected["proposal_for_independent_test"]
    if (panel["calibration_registration_sha256"] != args.training_registration_sha256
            or selected["registration_sha256"] != args.training_registration_sha256
            or selected["training_gate_passed"] is not True or proposal is None):
        raise ValueError("Independent confirmation requires a passing selection from the registered training screen")
    if (len(proposal) != 4 or proposal[0] != "0" or proposal[-1] != training["arms"][-1]
            or proposal != sorted(set(proposal), key=int) or any(arm not in training["arms"] for arm in proposal)):
        raise ValueError("The selected strengths do not match the registered training grid")
    if features["registration_sha256"] != args.panel_sha256:
        raise ValueError("The original human references must match the sealed confirmation panel")
    training_scripts = {row["text_sha256"] for group in training["panels"].values() for row in group["cases"].values()}
    scripts = {row["script_sha256"] for row in panel["pairs"]}
    identifiers = {row["id"] for row in panel["pairs"]}
    if training_scripts & scripts or len(scripts) != len(panel["pairs"]) or identifiers != features["cases"].keys():
        raise ValueError("Confirmation requires independent scripts and a complete reference feature set")
    previous = [str(arm) for arm in panel["registered_previous_schedule_percent"]]
    panels = {}
    for style, entry in panel["panels"].items():
        matching = [item for item in panel["pairs"] if item["style"] == style]
        rows = read_pinned(Path(entry["path"]), entry["sha256"])
        if len(matching) != entry["pairs"] or {row[0] for row in rows} != {item["id"] for item in matching}:
            raise ValueError(f"Confirmation inputs differ from the paired references for {style}")
        panels[style] = {"panel": {field: entry[field] for field in ("path", "sha256")},
                         "cases": {item["id"]: {"text_sha256": item["script_sha256"], "neutral": item["neutral"]["take"],
                                                "directed": item["directed"]["take"]} for item in matching}}
    return {"scope": panel["scope"], "panel": panel_pin, "reference_features": feature_pin,
            "calibration_registration": training_pin, "selection": selection_pin, "sources": training["sources"],
            "seed": training["seed"], "panels": panels, "arms": ["stock", *sorted(set(previous + proposal), key=int)],
            "previous_schedule": previous, "candidate_schedule": proposal,
            "training_feature_scale": selected["training_feature_scale"], "gates": panel["gates"]}


def confirm(args):
    registered = read_pinned(args.registration, args.registration_sha256)
    reference = registered["reference_features"]
    values = read_pinned(Path(reference["path"]), reference["sha256"])["cases"]
    features = {case: (entry["neutral"], entry["directed"]) for case, entry in values.items()}
    result = score_capture_rows(args, registered, np.asarray(registered["training_feature_scale"]), features)
    rows = result["rows"]
    baseline = report_group(rows, [registered["previous_schedule"]] * len(rows))
    candidate = report_group(rows, [registered["candidate_schedule"]] * len(rows))
    required = registered["gates"]
    gates = {"shape_order_floor": candidate["ordered_steps"] / candidate["registered_steps"] >= required["strict_order_floor"],
             "shape_order_improved": candidate["ordered_steps"] > baseline["ordered_steps"],
             "whisper_word_retention": candidate["word_error_delta_upper_95_pp"] <= required["whisper_upper_word_error_delta_pp"],
             "exact_zero_strength": candidate["zero_pcm_matches"] == len(rows)}
    return {**result, "selection_sha256": registered["selection"]["sha256"], "candidate_schedule": registered["candidate_schedule"],
            "previous_schedule": registered["previous_schedule"], "baseline": baseline, "candidate": candidate,
            "gates": gates, "passed_component_screen": all(gates.values())}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("lock")
    assess = commands.add_parser("score")
    for command, files in ((prepare, ("panel", "training-registration", "selection", "reference-features")),
                           (assess, ("registration", "capture", "asr", "voice", "speaker-model"))):
        for name in (*files, "out"):
            command.add_argument(f"--{name}", required=True, type=Path)
        for name in files:
            if name != "capture":
                command.add_argument(f"--{name}-sha256", required=True)
    assess.set_defaults(asr_device="cpu")
    args = parser.parse_args()
    write_json(args.out, lock(args) if args.command == "lock" else confirm(args))
