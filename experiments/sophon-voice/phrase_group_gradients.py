"""Compare shared phrase directions across disjoint groups of training utterances."""

from pathlib import Path

import torch

from audit_opening_breath import read_pinned
from phrase_common_descent import common_direction, gradient_vectors


def verify_registration(args):
    registration = read_pinned(args.phrase_group_diagnostic, args.phrase_group_diagnostic_sha256)
    item = registration["missed_fit"]
    prior = read_pinned(Path(item["path"]), item["sha256"])
    if (prior["best"] is not None or prior["phrase_fit_sha256"] != args.phrase_fit_sha256 or
            prior["initial_fit_sha256"] != args.initial_fit_sha256 or
            prior["groups"] != {"train": 303, "validation": 51} or
            prior["common_descent_decisions"] != {"apply": 303}):
        raise ValueError("The grouped check requires the registered original warm start and missed common-descent fit")


def average_objectives(cases):
    labels = sorted(set().union(*(case.keys() for case in cases)))
    return {name: torch.stack([case[name] for case in cases if name in case]).mean(0) for name in labels}


def directional_scores(gradient, objectives):
    if gradient is None:
        return None
    norm = gradient.norm()
    if norm == 0:
        return None
    unit = gradient.flatten() / norm
    return {name: float(torch.dot(unit, value.flatten() / value.norm()))
            for name, value in objectives.items() if value.norm() > 0}


def compare_directions(fit_cases, probe_cases):
    fit = average_objectives(fit_cases)
    probe = average_objectives(probe_cases)
    direction, decision = common_direction(torch.stack(list(fit.values())))
    single_case = [common_direction(torch.stack(list(case.values())))[0] for case in fit_cases]
    accepted = [vector for vector in single_case if vector is not None]
    summed = torch.stack(accepted).sum(0) if accepted else None
    return {
        "grouped_decision": decision,
        "individual_directions_found": len(accepted),
        "grouped_fit_cosines": directional_scores(direction, fit),
        "individual_sum_fit_cosines": directional_scores(summed, fit),
        "grouped_probe_cosines": directional_scores(direction, probe),
        "individual_sum_probe_cosines": directional_scores(summed, probe),
        "pitch_cases": {"fit": sum("pitch_loss" in case for case in fit_cases),
                        "probe": sum("pitch_loss" in case for case in probe_cases)},
    }


def run(styles, rows, links, training, by_style, model, controls, evaluate, pitch_anchor, axes):
    results = []
    progress = 0
    for style in styles:
        ordered = sorted((key for key in training if links[key]["style"] == style),
                         key=lambda key: (rows[key]["pair"]["native_frames"] + rows[key]["pair"]["target_frames"], key))
        if len(ordered) < 6:
            raise ValueError(f"Missing six independent training cases for {style}")
        fit_cases, probe_cases = {}, {}
        for index in range(6):
            part = ordered[index * len(ordered) // 6:(index + 1) * len(ordered) // 6]
            middle = len(part) // 2
            choices = sorted(enumerate(part), key=lambda item: (abs(item[0] - middle), item[0]))
            key = next((key for _, key in choices if pitch_anchor(key) is not None), part[middle])
            condition = controls(model)[by_style[style]].detach().requires_grad_()
            _, terms = evaluate(key, condition, training=True)
            terms["native_loss"] = terms["native_loss"] + .02 * condition.square().mean()
            target = probe_cases if index in (1, 4) else fit_cases
            target[key] = {name: vector.detach().cpu() for name, vector in gradient_vectors(terms, condition, axes).items()}
            progress += 1
            print(f"{progress}/{6 * len(styles)} {key} measured training-group gradients", flush=True)
        results.append({"style": style, "fit_cases": list(fit_cases), "probe_cases": list(probe_cases),
                        **compare_directions(fit_cases.values(), probe_cases.values())})
    return results
