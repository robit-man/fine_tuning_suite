"""Batch the original phrase objectives and measure teacher code retention separately."""

from pathlib import Path
from random import Random

import torch

from audit_opening_breath import read_pinned
from phrase_common_descent import common_direction, gradient_vectors
from phrase_group_gradients import NATIVE_PARTS, average_objectives


def verify_registration(args):
    plan = read_pinned(args.phrase_batch, args.phrase_batch_sha256)
    item = plan["component_audit"]
    evidence = read_pinned(Path(item["path"]), item["sha256"])
    item = plan["component_diagnostic"]
    diagnostic = read_pinned(Path(item["path"]), item["sha256"])
    counts = evidence["all_four_two_split_counts"]
    contract = diagnostic["contract"]
    if (evidence["diagnostic_sha256"] != item["sha256"] or
            contract["phrase_fit_sha256"] != args.phrase_fit_sha256 or
            contract["initial_fit_sha256"] != args.initial_fit_sha256 or
            counts["target_code_separate"]["all_probe_objectives_descend"] <=
            counts["native_total"]["all_probe_objectives_descend"]):
        raise ValueError("The grouped refit requires the original positive teacher-code separation evidence")
    aggregation = plan.get("utterance_aggregation", "raw-average")
    if aggregation == "cap-at-median-norm":
        check = plan["fresh_aggregation_check"]
        receipt = read_pinned(Path(check["path"]), check["sha256"])
        raw, capped = (receipt["summary"][name] for name in ("raw-average", "cap-at-median-norm"))
        if (len(receipt["rows"]) != 90 or capped["joint"] < raw["joint"]
                or capped["descents"]["phrase_energy_loss"] <= raw["descents"]["phrase_energy_loss"]):
            raise ValueError("Median-capped influence requires the sealed disjoint training comparison")
    elif aggregation != "raw-average":
        raise ValueError("Unknown registered phrase gradient aggregation")
    pitch_guard = "pitch_guard_check" in plan
    if pitch_guard:
        check = plan["pitch_guard_check"]
        receipt = read_pinned(Path(check["path"]), check["sha256"])
        probe_registration = read_pinned(Path(check["registration"]["path"]), receipt["registration_sha256"])
        probe = probe_registration["fresh_probes"]
        bound = read_pinned(Path(probe["path"]), probe["sha256"])
        if (not receipt["select_pitch_guard"] or not all(receipt["guards"].values())
                or len(receipt["rows"]) != 180 or plan["max_batch_cases"] != 8
                or aggregation != "cap-at-median-norm"
                or bound["contract"]["phrase_fit_sha256"] != args.phrase_fit_sha256
                or bound["contract"]["initial_fit_sha256"] != args.initial_fit_sha256):
            raise ValueError("Pitch protection requires a qualifying disjoint training comparison")
    return plan["max_batch_cases"], aggregation, pitch_guard


def batches(training, links, rows, width, seed):
    if type(width) is not int or not 2 <= width <= 8:
        raise ValueError("Choose a registered phrase batch size between two and eight")
    by_style = {}
    for key in training:
        by_style.setdefault(links[key]["style"], []).append(key)
    groups = []
    for keys in by_style.values():
        keys.sort(key=lambda key: (rows[key]["pair"]["native_frames"] + rows[key]["pair"]["target_frames"], key))
        count = (len(keys) + width - 1) // width
        groups.extend(keys[offset::count] for offset in range(count))
    Random(seed).shuffle(groups)
    return groups


def median_capped_average(groups):
    labels = sorted(set().union(*(case.keys() for case in groups)))
    averaged = {}
    for name in labels:
        values = torch.stack([item[name] for item in groups if name in item])
        norms = values.flatten(1).norm(dim=1)
        cap = norms.median()
        weights = torch.minimum(torch.ones_like(norms), cap / norms.clamp_min(1e-12))
        averaged[name] = (values * weights.view((-1,) + (1,) * (values.ndim - 1))).mean(0)
    return averaged


def direction(groups, aggregation="raw-average", *, pitch_guard=False):
    objectives = median_capped_average(groups) if aggregation == "cap-at-median-norm" else average_objectives(groups)
    directions = list(objectives.values())
    if pitch_guard and len(groups) > 1:
        for half in (groups[::2], groups[1::2]):
            pitch = median_capped_average(half).get("pitch_loss")
            if pitch is not None:
                directions.append(pitch)
    return common_direction(torch.stack(directions))


def split_vectors(terms, condition, axes):
    teacher_code = NATIVE_PARTS["code_loss"] * terms["code_loss"]
    separated = {**terms, "native_loss": terms["native_loss"] - teacher_code, "teacher_code_loss": teacher_code}
    return gradient_vectors(separated, condition, axes, additional=("teacher_code_loss",))
