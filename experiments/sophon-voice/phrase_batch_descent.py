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
    return plan["max_batch_cases"]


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


def direction(groups):
    return common_direction(torch.stack(list(average_objectives(groups).values())))


def split_vectors(terms, condition, axes):
    teacher_code = NATIVE_PARTS["code_loss"] * terms["code_loss"]
    separated = {**terms, "native_loss": terms["native_loss"] - teacher_code, "teacher_code_loss": teacher_code}
    return gradient_vectors(separated, condition, axes, additional=("teacher_code_loss",))
