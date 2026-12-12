"""Compare shared phrase directions across disjoint groups of training utterances."""

from pathlib import Path

import torch
from safetensors.torch import save_file

from audit_opening_breath import read_pinned
from phrase_common_descent import common_direction, gradient_vectors


NATIVE_PARTS = {
    "latent_loss": 1.,
    "code_loss": .15,
    "cursor_error": .25,
    "stop_loss": .15,
    "replay_latent_loss": .2,
    "replay_cursor_loss": .25,
    "replay_stop_loss": .15,
    "condition_regularization": 1.,
}


def verify_registration(args, *, links=None):
    registration = read_pinned(args.phrase_group_diagnostic, args.phrase_group_diagnostic_sha256)
    item = registration["missed_fit"]
    prior = read_pinned(Path(item["path"]), item["sha256"])
    if (prior["best"] is not None or prior["phrase_fit_sha256"] != args.phrase_fit_sha256 or
            prior["initial_fit_sha256"] != args.initial_fit_sha256 or
            prior["groups"] != {"train": 303, "validation": 51} or
            prior["common_descent_decisions"] != {"apply": 303}):
        raise ValueError("The grouped check requires the registered original warm start and missed common-descent fit")
    exclusions, archives = set(), []
    if item := registration.get("exclude_training_gradients"):
        archives.append(item)
    archives.extend(registration.get("additional_excluded_training_gradients", ()))
    for item in archives:
        archived = read_pinned(Path(item["path"]), item["sha256"])
        contract = archived["contract"]
        cases = {case for row in archived["rows"] for field in ("fit_cases", "probe_cases") for case in row[field]}
        if (len(cases) != 36 or cases & exclusions or contract["phrase_fit_sha256"] != args.phrase_fit_sha256
                or contract["initial_fit_sha256"] != args.initial_fit_sha256 or "grouped_result" in registration):
            raise ValueError("Fresh gradient measurement requires a disjoint cohort and the same archived warm start")
        exclusions.update(cases)
    if registration.get("exclude_training_script_overlap"):
        if links is None or not exclusions:
            raise ValueError("Script disjointness requires the optimizer links and archived cases")
        scripts = {links[key]["text_sha256"] for key in exclusions}
        exclusions.update(key for key, row in links.items() if row["text_sha256"] in scripts)
    if getattr(args, "phrase_group_components", False) and not exclusions:
        item = registration["grouped_result"]
        baseline = read_pinned(Path(item["path"]), item["sha256"])
        contract = baseline["contract"]
        if (contract["phrase_fit_sha256"] != args.phrase_fit_sha256 or
                contract["initial_fit_sha256"] != args.initial_fit_sha256 or len(baseline["rows"]) != 6):
            raise ValueError("Native objective decomposition requires the same six-style grouped diagnostic")
        return {row["style"]: row for row in baseline["rows"]}, exclusions
    return None, exclusions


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


def component_projection(direction, vectors):
    if direction is None:
        return None
    length = direction.norm()
    if length == 0:
        return None
    unit = direction.flatten() / length
    values = {name: float(torch.dot(unit, vectors[name].flatten())) for name in NATIVE_PARTS}
    combined = float(torch.dot(unit, vectors["native_loss"].flatten()))
    if abs(sum(values.values()) - combined) > max(5e-6, sum(abs(value) for value in values.values()) * .025):
        raise ValueError("The measured components do not reconstruct the native slope")
    return {"total_native_slope": combined, "component_slopes": values}


def compare_directions(fit_cases, probe_cases, *, components=False):
    excluded = NATIVE_PARTS.keys() if components else ()
    fit = average_objectives([{name: vector for name, vector in case.items() if name not in excluded}
                              for case in fit_cases])
    probe = average_objectives([{name: vector for name, vector in case.items() if name not in excluded}
                                for case in probe_cases])
    direction, decision = common_direction(torch.stack(list(fit.values())))
    single_case = [common_direction(torch.stack([vector for name, vector in case.items()
                                                 if name not in excluded]))[0] for case in fit_cases]
    accepted = [vector for vector in single_case if vector is not None]
    summed = torch.stack(accepted).sum(0) if accepted else None
    result = {
        "grouped_decision": decision,
        "individual_directions_found": len(accepted),
        "grouped_fit_cosines": directional_scores(direction, fit),
        "individual_sum_fit_cosines": directional_scores(summed, fit),
        "grouped_probe_cosines": directional_scores(direction, probe),
        "individual_sum_probe_cosines": directional_scores(summed, probe),
        "pitch_cases": {"fit": sum("pitch_loss" in case for case in fit_cases),
                        "probe": sum("pitch_loss" in case for case in probe_cases)},
    }
    if components:
        # Report directional derivatives of the weighted losses before normalizing an objective's norm.
        probe_terms = average_objectives(probe_cases)
        result["grouped_probe_native_components"] = component_projection(direction, probe_terms)
        result["individual_sum_probe_native_components"] = component_projection(summed, probe_terms)
    return result


def run(styles, rows, links, training, by_style, model, controls, evaluate, pitch_anchor, axes, baseline=None,
        vectors_path=None, exclusions=()):
    results = []
    collected = {}
    progress = 0
    components = vectors_path is not None
    for style in styles:
        ordered = sorted((key for key in training if key not in exclusions and links[key]["style"] == style),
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
            regularization = .02 * condition.square().mean()
            terms["native_loss"] = terms["native_loss"] + regularization
            additional = {}
            if components:
                terms["condition_regularization"] = regularization
                additional = {name: terms[name] * weight for name, weight in NATIVE_PARTS.items()}
                if not torch.allclose(sum(additional.values()), terms["native_loss"]):
                    raise ValueError("Native loss no longer matches its registered components")
            target = probe_cases if index in (1, 4) else fit_cases
            vectors = gradient_vectors(terms | additional, condition, axes, additional=additional)
            target[key] = {name: vector.detach().cpu().contiguous() for name, vector in vectors.items()}
            if vectors_path is not None:
                collected.update({f"{key}.{name}": vector for name, vector in target[key].items()})
            progress += 1
            print(f"{progress}/{6 * len(styles)} {key} measured training-group gradients", flush=True)
        row = {"style": style, "fit_cases": list(fit_cases), "probe_cases": list(probe_cases),
               **compare_directions(fit_cases.values(), probe_cases.values(), components=components)}
        if baseline is not None:
            prior = baseline[style]
            for name in ("fit_cases", "probe_cases"):
                if prior[name] != row[name]:
                    raise ValueError(f"Native loss decomposition changed the {style} case binding")
            old, new = prior["grouped_probe_cosines"], row["grouped_probe_cosines"]
            if old is None or new is None or old.keys() != new.keys() or any(abs(old[k] - new[k]) > .006 for k in old):
                raise ValueError(f"Original grouped probe direction did not reproduce for {style}")
        results.append(row)
    if vectors_path is not None:
        save_file(collected, vectors_path)
    return results
