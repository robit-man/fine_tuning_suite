"""Screen learned signed pitch amounts on reserved original Talker word contexts."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from audit_opening_breath import digest, read_pinned, write_json
from fit_expanded_native_axis_targets import ridge
from fit_native_pitch_eligibility import COMPONENTS, STOCK_FEATURES, read_examples
from prepare_delivery_word_pitch import MATERIAL_SEMITONES


MODES = ("style_residual", "text_residual", "stock_target", "text_stock_target")
PAIRED_MODES = ("paired_delta", "paired_text_delta", "paired_text_stock_delta", "paired_text_stock_blend")
PENALTY = 8.
MAX_PROTECTED_ACTION_RATE = .1


def response_levels(args):
    score = read_pinned(args.response, args.response_sha256)
    probe = score["signed_mel_probe"]
    support = read_pinned(args.response_support, probe["support_sha256"])
    if (support["trajectories_sha256"] != args.trajectories_sha256 or set(support["outcomes"]) != {"train"}
            or set(probe["commands_st"]) != {"down-3", "down-1.5", "up-1.5", "up-3"}):
        raise ValueError("signed control amounts require the frozen training-only mel calibration")
    matched = probe["response"]["recognized_clock"]
    levels = [{"command_st": 0., "median_response_st": 0.}]
    for name, command in probe["commands_st"].items():
        arm = matched[name]
        if command != arm["command_st"] or arm["measured_targets"] < 10 or command * arm["median_signed_shift_st"] <= 0:
            raise ValueError(f"the training calibration cannot establish a signed amount for {name}")
        levels.append({"command_st": command, "median_response_st": arm["median_signed_shift_st"]})
    return sorted(levels, key=lambda arm: abs(arm["median_response_st"]))


def weighted_rows(scripts):
    counts = Counter(scripts)
    weight = np.array([1 / counts[script] for script in scripts])
    return weight / weight.mean()


def paired_changes(path, plan, rows, human):
    pairs = read_pinned(path, plan["sources"]["pitch"])
    measured = {}
    for context in pairs["rows"]:
        key = context["recordings"]["native"], context["style"], context["word_index"]
        if key in measured:
            raise ValueError("a paired pitch target ambiguously matches more than one human reading")
        measured[key] = context
    changes = []
    for row, target in zip(rows, human, strict=True):
        example = plan["examples"][row["case"]]
        original = example["contexts"][str(row["word_index"])]
        item = measured[example["trajectory"], row["style"], row["word_index"]]
        neutral = item["pitch"]["human_neutral"]["relative_semitones"]
        if (item["script_sha256"] != row["script_sha256"] or item["words"] != original["words"]
                or item["pitch"]["human_directed"]["relative_semitones"] != target
                or item["pitch"]["native"]["relative_semitones"] != original["native_st"]
                or item["human_relative_change_st"] != target - neutral):
            raise ValueError(f"paired and registered native pitch target differ: {row['case']}/{row['word_index']}")
        changes.append(item["human_relative_change_st"])
    return np.asarray(changes)


def predict(mode, style, memory, acoustics, human, paired, groups, train):
    fields, parameters = [style], {}
    if "text" in mode:
        # Fit the feature projection only to text available in this group split.
        pca = PCA(n_components=COMPONENTS, svd_solver="randomized", whiten=True, random_state=20261211).fit(memory[train])
        fields.append(pca.transform(memory) / np.sqrt(COMPONENTS))
        parameters["text"] = {"mean": pca.mean_.tolist(), "axes": pca.components_.tolist(),
                              "scale": np.sqrt(pca.explained_variance_).tolist()}
    stock = acoustics[:, 0]
    stock_input = "stock" in mode
    if stock_input:
        scaler = StandardScaler().fit(acoustics[train])
        fields.append(scaler.transform(acoustics) / np.sqrt(len(STOCK_FEATURES)))
        parameters["stock"] = {"features": STOCK_FEATURES, "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}
    matrix = np.column_stack(fields)
    if mode in PAIRED_MODES:
        target = .5 * (paired + human - stock) if mode.endswith("blend") else paired
    else:
        target = human if stock_input else human - stock
    bias, coef = ridge(matrix[train], target[train], weighted_rows(groups[train]), PENALTY, robust_delta=2.8)
    estimate = matrix @ coef + bias
    absolute = mode.endswith("target")
    parameters.update(bias=bias, coefficients=coef.tolist(), predicts="human_pitch" if absolute else "pitch_change")
    return estimate - stock if absolute else estimate, parameters


def command_policy(requested, responses, minimum=0.):
    action = np.abs(requested[:, None] - responses[None, :]).argmin(axis=1)
    action[np.abs(requested) <= minimum] = 0
    return action


def report(residual, training_status, action, responses):
    material = np.abs(residual) >= MATERIAL_SEMITONES
    near = ~material
    available = training_status == "available"
    moving = action != 0
    displacement = responses[action]
    changed = np.abs(residual - displacement) - np.abs(residual)

    def groups(mask):
        size = int(mask.sum())
        return {"rows": size, "commands": int((mask & moving).sum()),
                "stock_mean_absolute_error_st": float(np.abs(residual[mask]).mean()) if size else None,
                "mean_absolute_error_st": float(np.abs((residual - displacement)[mask]).mean()) if size else None,
                "median_error_change_st": float(np.median(changed[mask])) if size else None,
                "mean_absolute_movement_st": float(np.abs(displacement[mask]).mean()) if size else None,
                "improved": int((mask & (changed < -1e-8)).sum()), "worse": int((mask & (changed > 1e-8)).sum())}

    result = {"all": groups(np.ones(len(residual), dtype=bool)), "material": groups(material),
              "available": groups(available), "near_target": groups(near), "protected_overlap": groups(material & ~available)}
    for name, direction in (("rise", residual > 0), ("fall", residual < 0)):
        selected = material & direction
        result[name] = {"rows": int(selected.sum()), "intended_actions": int((selected & (residual * displacement > 0)).sum()),
                        "opposite_actions": int((selected & (residual * displacement < 0)).sum())}
    return result


def preservation_threshold(raw, status, responses):
    protected = status != "available"
    # Choose the lowest training-fold threshold that respects the protection budget.
    for floor in np.unique(np.r_[0., np.abs(raw[protected])]):
        if (command_policy(raw, responses, floor)[protected] != 0).mean() <= MAX_PROTECTED_ACTION_RATE:
            return float(floor)
    raise ValueError("no threshold can meet the frozen protected action limit")


def reference_conflicts(rows, examples, residual):
    labels = defaultdict(list)
    for row, shift in zip(rows, residual, strict=True):
        source = examples[row["case"]]
        labels[source["trajectory"], row["style"], row["word_index"]].append(shift)
    repeated = [np.asarray(values) for values in labels.values() if len(values) > 1]
    return {"observable_word_groups": len(labels), "groups_with_multiple_human_readings": len(repeated),
            "groups_requesting_both_directions": sum(bool(np.any(values >= MATERIAL_SEMITONES)
                                                           and np.any(values <= -MATERIAL_SEMITONES)) for values in repeated),
            "groups_mixing_material_and_near": sum(bool(np.any(np.abs(values) >= MATERIAL_SEMITONES)
                                                        and np.any(np.abs(values) < MATERIAL_SEMITONES)) for values in repeated)}


def contrast_report(residual, paired, shift):
    material = np.abs(paired) >= MATERIAL_SEMITONES
    both = material & (np.abs(residual) >= MATERIAL_SEMITONES)
    return {"paired_material_words": int(material.sum()),
            "paired_direction_correct": int((material & (paired * shift > 0)).sum()),
            "paired_stock_mean_absolute_error_st": float(np.abs(paired[material]).mean()),
            "paired_mean_absolute_error_st": float(np.abs((paired - shift)[material]).mean()),
            "material_under_both_labels": int(both.sum()),
            "opposing_material_labels": int((both & (paired * residual < 0)).sum())}


def run(args):
    plan = read_pinned(args.trajectories, args.trajectories_sha256)
    support = read_pinned(args.support, args.support_sha256)
    if support["trajectories_sha256"] != args.trajectories_sha256:
        raise ValueError("controller training must use the original native clock registration")
    levels = response_levels(args)
    responses = np.asarray([item["median_response_st"] for item in levels])
    rows, memory, acoustics, excluded = read_examples(args, plan, support)
    if excluded or Counter(row["cohort"] for row in rows) != plan["contexts"]:
        raise ValueError("controller comparison requires all registered optimizer contexts")
    human = np.asarray([plan["examples"][row["case"]]["contexts"][str(row["word_index"])]["target_st"] for row in rows])
    residual = human - acoustics[:, 0]
    paired = paired_changes(args.human_pitch, plan, rows, human) if args.human_pitch else None
    modes = PAIRED_MODES if paired is not None else MODES
    status = np.array([row["status"] for row in rows])
    styles = sorted({row["style"] for row in rows})
    style = np.asarray([[item == row["style"] for item in styles] for row in rows], dtype=float)
    scripts = np.array([row["script_sha256"] for row in rows])
    training = np.flatnonzero([row["cohort"] == "train" for row in rows])
    reserved = np.flatnonzero([row["cohort"] == "validation" for row in rows])
    if set(scripts[training]) & set(scripts[reserved]):
        raise ValueError("the reserved control amount scripts overlap training")
    folds = list(GroupKFold(n_splits=4).split(training, groups=scripts[training]))
    cohorts = {"training_oof": training, "reserved": reserved}
    results = {}
    for step, mode in enumerate(("stock", "neutral_target", *modes), 1):
        if mode == "stock":
            desired, parameters = np.zeros(len(rows)), {}
        elif mode == "neutral_target":
            desired, parameters = -acoustics[:, 0], {}
        else:
            desired, parameters = predict(mode, style, memory, acoustics, human, paired, scripts, training)
            for fit, check in folds:
                estimate, _ = predict(mode, style, memory, acoustics, human, paired, scripts, training[fit])
                desired[training[check]] = estimate[training[check]]
        minimum = preservation_threshold(desired[training], status[training], responses)
        action = command_policy(desired, responses, minimum)
        results[mode] = {name: report(residual[indices], status[indices], action[indices], responses)
                         for name, indices in cohorts.items()}
        if paired is not None:
            for name, indices in cohorts.items():
                results[mode][name]["actor_contrast"] = contrast_report(residual[indices], paired[indices], responses[action[indices]])
        results[mode].update(minimum_st=minimum, **parameters)
        for row, amount, choice in zip(rows, desired, action, strict=True):
            row.setdefault("predictions", {})[mode] = {"requested_st": float(amount), **levels[choice]}
        print(f"progress {step}/{2 + len(modes)} {mode}", flush=True)
    # Selection is made on the out-of-fold training material. The reserved results are a separate confirmation.
    def error(name, cohort):
        return results[name][cohort]["material"]["mean_absolute_error_st"]

    selected = min(modes, key=lambda name: error(name, "training_oof"))
    frozen = results[selected]["reserved"]
    protected_actions = frozen["near_target"]["commands"] + frozen["protected_overlap"]["commands"]
    protected_count = frozen["near_target"]["rows"] + frozen["protected_overlap"]["rows"]
    admission = {"material_gain_against_stock": error(selected, "reserved") < error("stock", "reserved"),
                 "material_gain_against_neutral": error(selected, "reserved") < error("neutral_target", "reserved"),
                 "directional_coverage": all(frozen[sign]["intended_actions"] > frozen[sign]["opposite_actions"]
                                             for sign in ("rise", "fall")),
                 "protected_action_limit": protected_actions <= MAX_PROTECTED_ACTION_RATE * protected_count}
    for row, stock, target in zip(rows, acoustics[:, 0], human, strict=True):
        row.update(stock_st=float(stock), human_st=float(target))
    if paired is not None:
        for row, change in zip(rows, paired, strict=True):
            row["actor_paired_change_st"] = float(change)
    write_json(args.out, {"scope": "Counterfactual pitch amounts on reserved optimizer scripts. Response is simulated from training waveforms.",
                          "source_sha256": digest(Path(__file__)), "sources": {name: getattr(args, name + "_sha256")
                                                                             for name in ("trajectories", "support", "tokenizer", "response")},
                          "styles": styles, "registered": plan["contexts"], "levels": levels,
                          "human_pitch_sha256": plan["sources"]["pitch"] if args.human_pitch else None,
                          "protected_action_limit": MAX_PROTECTED_ACTION_RATE, "reports": results,
                          "training_selected": selected, "reserved_admission": admission, "admitted": all(admission.values()),
                          "reference_conflicts": {name: reference_conflicts([rows[i] for i in indices], plan["examples"], residual[indices])
                                                  for name, indices in cohorts.items()}, "rows": rows})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("trajectories", "support", "stock", "tokenizer", "response", "response-support", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("trajectories", "support", "tokenizer", "response"):
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--human-pitch", type=Path, help="train from recorded actor-paired neutral and directed pitch")
    run(cli.parse_args())
