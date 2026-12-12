"""Fit independent emphasis amounts from paired human and native word observations."""

from argparse import ArgumentParser
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
import soundfile
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from audit_opening_breath import digest, read_pinned, words, write_json
from fit_native_emphasis_strength import SAMPLE_RATE, differences, local_word_observation


AXES = {"word_seconds": .020, "relative_rms_db": .50}
PENALTY = 4.
REFERENCE_PREFIX_MS = (0, 40, 80, 120)


@dataclass(frozen=True)
class EmphasisCase:
    name: str
    script: str
    human_contrast: dict
    stock_contrast: dict
    stock_word: dict
    text_features: list
    timing_features: list
    latent_features: np.ndarray
    waveform_prefixes: dict


def features(capture, row, first_mark):
    path = capture / f"{row['id']}.safetensors"
    if digest(path) != row["latent_sha256"]:
        raise ValueError(f"Native latent digest changed for {row['id']}")
    frames = load_file(path)["frames"]
    clock = row["text_alignment"]
    cursors = clock["pre_step_cursors"]
    if len(frames) != len(cursors):
        raise ValueError("Native frames and cursor positions must be on the same clock")
    entry = next((index for index, cursor in enumerate(cursors) if cursor >= first_mark), None)
    if entry is None:
        raise ValueError(f"The native cursor never reached the mark on {row['id']}")
    left, marked = row["tagged_text"].split("<strong>", 1)
    word, right = marked.split("</strong>", 1)
    previous, following = words(left), words(right)
    numbers = [
        len(words(word)), len(word), len(previous), len(following),
        len(previous[-1]) if previous else 0, len(following[0]) if following else 0,
        len(clock["token_ids"]), first_mark, int("," in left[-3:]), int("," in right[:3]),
    ]
    recent = cursors[max(0, entry - 8):entry]
    timing = [entry, entry / max(1, first_mark), len(set(recent)), recent.count(first_mark - 1)]
    prefix = frames[max(0, entry - 4):entry]
    acoustic = prefix.mean(axis=0) if entry else np.zeros(frames.shape[-1])
    acoustic = acoustic / max(float(np.linalg.norm(acoustic)), 1e-6)
    return numbers, timing, acoustic


def waveform_prefix_features(pcm, onset, observation_ms):
    """Read fixed windows ending at the observation deadline, with no word-end input."""
    frame_size = SAMPLE_RATE // 50
    history = 4 * frame_size
    deadline = onset + observation_ms * SAMPLE_RATE // 1000
    if observation_ms not in REFERENCE_PREFIX_MS or not 0 <= onset < len(pcm):
        raise ValueError("Invalid reference-onset prefix window")
    segment = pcm[max(0, onset - history):deadline]
    padded = np.pad(segment, (max(0, history - onset), max(0, deadline - len(pcm))))
    frames = padded.reshape(-1, frame_size)
    rms = np.sqrt(np.mean(frames**2, axis=1)).clip(min=1e-6)
    peak = np.max(np.abs(frames), axis=1).clip(min=1e-6)
    crossings = (np.signbit(frames[:, 1:]) != np.signbit(frames[:, :-1])).mean(axis=1)
    return np.column_stack((20 * np.log10(rms), 20 * np.log10(peak), crossings)).ravel()


def reference_prefixes(folder, row, context, target_offset):
    spans = row["word_spans"]
    decoded = [span["word"] for span in spans]
    start = next(index for index in range(len(decoded) - len(context) + 1)
                 if decoded[index:index + len(context)] == context)
    pcm, rate = soundfile.read(folder / row["file"], dtype="float64")
    if rate != SAMPLE_RATE or pcm.ndim != 1:
        raise ValueError("The reference prefix must use the same mono stock PCM clock")
    onset = round(spans[start + target_offset]["start_s"] * rate)
    return {budget: waveform_prefix_features(pcm, onset, budget) for budget in REFERENCE_PREFIX_MS}


def collect(plan):
    entries = {name: (Path(value["path"]), value["sha256"]) for name, value in plan["inputs"].items()}
    inputs = {name: read_pinned(*path) for name, path in entries.items()}
    contract = inputs["contract"]
    links = contract["case_links"]
    comparison = inputs["comparison"]
    if (any(link["split"] != "train" for link in links.values())
            or inputs["human"]["contract_sha256"] != entries["contract"][1]
            or comparison["recognition_sha256"]["ctc"] != entries["ctc"][1]):
        raise ValueError("Residual training requires the pinned training-only recognition and targets")
    reserved = inputs["reserve"]["records"]
    if ({row["actor"] for row in reserved} & {row["speaker_id"] for row in links.values()}
            or {row["text_sha256"] for row in reserved} & {row["text_sha256"] for row in links.values()}):
        raise ValueError("The new reserve overlaps the training actors or scripts")

    capture = entries["stock_capture"][0].parent
    stock = inputs["stock_capture"]
    expected_captures = comparison["marked_cases_per_arm"] + comparison["controls_per_arm"]
    if stock["completed"] != stock["replay_exact"] or stock["completed"] != expected_captures:
        raise ValueError("Residual training requires a complete exact stock capture")
    stock_rows = {row["id"]: row for row in stock["rows"]}
    marked = {row["id"]: row["first_marked_token"] for row in inputs["visibility"]["cases"]}
    targets = {row["case"]: row["human_contrast"] for row in inputs["human"]["rows"]}
    recognized = {row["parent"]: row for row in inputs["ctc"]["rows"]}
    neutral = {}
    for name, pin in inputs["clock_pins"]["neutral_clocks"].items():
        if entries[name][1] != pin:
            raise ValueError(f"Neutral timing receipt changed for {name}")
        neutral[name] = (entries[name][0].parent.parent, {row["parent"]: row for row in inputs[name]["rows"]})

    rows, omitted = [], Counter()
    for case, link in links.items():
        native = link["native"]["neutral"]
        folder, recognized_neutral = neutral[native["capture"]]
        context = link["matched_context"]
        offset = min(link["word_indices"][0], 1)
        anchor = local_word_observation(folder, recognized_neutral[native["id"]], context, offset)
        stock_audio = recognized[f"stock/{case}"]
        if stock_audio["hash"] != stock_rows[case]["waveform_sha256"]:
            raise ValueError(f"Recognition is not bound to the stock waveform for {case}")
        directed = local_word_observation(capture.parent, stock_audio, context, offset)
        measured = differences(directed, anchor)
        if targets[case] is None:
            omitted["human_contrast"] += 1
        elif measured is None:
            omitted["native_contrast"] += 1
        else:
            prefix = reference_prefixes(capture.parent, stock_audio, context, offset) if plan.get("reference_prefix") else {}
            text, timing, latent = features(capture, stock_rows[case], marked[case])
            rows.append(EmphasisCase(case, link["text_sha256"], targets[case], measured, directed,
                                     text, timing, latent, prefix))
    return rows, omitted


def collect_expansion(plan):
    if "expansion" not in plan:
        return [], Counter()
    inputs = {
        name: read_pinned(Path(item["path"]), item["sha256"])
        for name, item in plan["expansion"].items()
    }
    targets = inputs["targets"]
    capture = inputs["capture"]
    location = Path(plan["expansion"]["capture"]["path"]).parent
    if (targets["capture_sha256"] != plan["expansion"]["capture"]["sha256"]
            or capture["completed"] != capture["replay_exact"]):
        raise ValueError("Expanded targets must match the exact original Talker capture")
    reserved_path = plan["inputs"]["reserve"]
    held = read_pinned(Path(reserved_path["path"]), reserved_path["sha256"])["records"]
    contract_path = plan["inputs"]["contract"]
    base = read_pinned(Path(contract_path["path"]), contract_path["sha256"])["case_links"]
    scripts = {row["script_sha256"] for row in targets["rows"]}
    actors = {row["actor"] for row in targets["rows"]}
    excluded = {row["text_sha256"] for row in held} | {row["text_sha256"] for row in base.values()}
    if scripts & excluded or actors - {"ex01", "ex02"}:
        raise ValueError("The expanded corpus overlaps a base or independent script, or contains a held actor")

    compiled = {row["id"]: row for row in capture["rows"]}
    rows, omitted = [], Counter()
    for item in targets["rows"]:
        observations = item["native_observations"]
        if any(value["contrast"] is None for value in observations.values()):
            omitted["native_contrast"] += 1
            continue
        name = item["native"]["directed"]
        text, timing, latent = features(location, compiled[name], item["first_marked_token"])
        ctc = observations["ctc"]
        rows.append(EmphasisCase(name, item["script_sha256"], item["contrast"]["ctc"], ctc["contrast"],
                                 ctc["directed"], text, timing, latent, {}))
    return rows, omitted


def fit_ridge(design, labels, train, check, weights):
    x = design[train]
    y = labels[train]
    center = float(np.average(y, weights=weights))
    root_weight = np.sqrt(weights)
    weighted_x = x * root_weight[:, None]
    dual = np.linalg.solve(weighted_x @ weighted_x.T + PENALTY * np.eye(len(train)), (y - center) * root_weight)
    return np.clip(center + design[check] @ (weighted_x.T @ dual), y.min(), y.max())


def score(predictions, labels, scripts, resolution):
    error = np.abs(predictions - labels)
    scripts = np.asarray(scripts)
    signs = {}
    for key, sign in (("increase", 1), ("decrease", -1)):
        target = sign * labels >= resolution
        signs[key] = {"registered": int(target.sum()), "correct": int((target & (sign * predictions > 0)).sum())}
    rates = [value["correct"] / value["registered"] for value in signs.values() if value["registered"]]
    return {
        "macro_absolute_error": float(np.mean([error[scripts == script].mean() for script in sorted(set(scripts))])),
        "balanced_direction_accuracy": float(np.mean(rates)) if rates else 0.,
        "directions": signs,
    }


def fit(rows, check_count=None):
    scripts = np.asarray([row.script for row in rows])
    check_count = len(rows) if check_count is None else check_count
    if len(set(scripts[:check_count])) < 4:
        raise ValueError("A script-grouped residual fit needs at least four matched scripts")
    if set(scripts[:check_count]) & set(scripts[check_count:]):
        raise ValueError("Training-only expansion must use scripts disjoint from every base check")
    numeric = np.asarray([row.text_features for row in rows])
    timing = np.asarray([row.timing_features for row in rows])
    frames = np.asarray([row.latent_features for row in rows])
    fold_index = np.zeros(check_count, dtype=np.int64)
    splits = list(GroupKFold(n_splits=4).split(numeric[:check_count], groups=scripts[:check_count]))
    expansion = np.arange(check_count, len(rows))
    prefixes = {budget: np.asarray([row.waveform_prefixes[budget] for row in rows]) for budget in rows[0].waveform_prefixes}
    results = {}
    for axis, resolution in AXES.items():
        human = np.asarray([row.human_contrast[axis] for row in rows])
        stock = np.asarray([row.stock_contrast[axis] for row in rows])
        labels = human - stock
        predictions = {name: np.zeros(len(rows)) for name in ("stock", "script_median", "text", "causal_prefix", "observed_stock")}
        predictions.update({f"reference_{budget}ms": np.zeros(len(rows)) for budget in prefixes})
        for fold, (train, check) in enumerate(splits, 1):
            train = np.concatenate((train, expansion))
            fold_index[check] = fold
            counts = Counter(scripts[train])
            weights = np.asarray([1 / counts[scripts[index]] for index in train])
            weights /= weights.mean()
            predictions["script_median"][check] = np.median(
                [np.median(labels[train[scripts[train] == script]]) for script in sorted(counts)]
            )
            text = StandardScaler().fit(numeric[train]).transform(numeric) / np.sqrt(numeric.shape[1])
            causal = StandardScaler().fit(timing[train]).transform(timing) / np.sqrt(timing.shape[1])
            design = np.column_stack((text, causal, frames))
            predictions["text"][check] = fit_ridge(text, labels, train, check, weights)
            predictions["causal_prefix"][check] = fit_ridge(design, labels, train, check, weights)
            predicted_human = fit_ridge(design, human, train, check, weights)
            predictions["observed_stock"][check] = predicted_human - stock[check]
            for budget, prefix in prefixes.items():
                observed = StandardScaler().fit(prefix[train]).transform(prefix) / np.sqrt(prefix.shape[1])
                readout = np.column_stack((design, observed))
                predictions[f"reference_{budget}ms"][check] = predicted_human - fit_ridge(readout, stock, train, check, weights)
        metrics = {name: score(values[:check_count], labels[:check_count], scripts[:check_count], resolution)
                   for name, values in predictions.items()}
        baseline_error = min(metrics[name]["macro_absolute_error"] for name in ("stock", "script_median"))
        baseline_direction = max(metrics[name]["balanced_direction_accuracy"] for name in ("stock", "script_median"))
        eligible = [name for name in ("text", "causal_prefix")
                    if metrics[name]["macro_absolute_error"] < baseline_error
                    and metrics[name]["balanced_direction_accuracy"] > baseline_direction]
        reference_error = min(baseline_error, metrics["causal_prefix"]["macro_absolute_error"])
        reference_direction = max(baseline_direction, metrics["causal_prefix"]["balanced_direction_accuracy"])
        eligible_at_reference = [
            name for name in predictions if name.startswith("reference_")
            and metrics[name]["macro_absolute_error"] < reference_error
            and metrics[name]["balanced_direction_accuracy"] > reference_direction
        ]
        results[axis] = {
            "resolution": resolution, "metrics": metrics, "eligible": eligible,
            "eligible_at_reference_onset": eligible_at_reference,
            "predictions": [
                {"case": row.name, "script_sha256": row.script, "fold": int(fold_index[index]),
                 "target_residual": float(labels[index]), **{name: float(values[index]) for name, values in predictions.items()}}
                for index, row in enumerate(rows[:check_count])
            ],
        }
    return results


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    plan = read_pinned(args.plan, args.plan_sha256)
    if digest(Path(__file__)) != plan["source_sha256"]:
        raise ValueError("The executable differs from the source frozen in the fit plan")
    rows, omitted = collect(plan)
    expansion, expansion_omitted = collect_expansion(plan)
    if expansion and plan.get("reference_prefix"):
        raise ValueError("Keep expanded text and causal fits separate from the reference-onset probe")
    results = fit(rows)
    expanded = {}
    if "expansion" in plan:
        expanded = {
            "registered": len(expansion) + sum(expansion_omitted.values()), "paired": len(expansion),
            "omitted": dict(expansion_omitted),
            "same_base_check_scripts": fit(rows + expansion, check_count=len(rows)),
            "combined_training_folds": fit(rows + expansion),
        }
    write_json(args.out, {
        "scope": "Script-grouped training-only target prediction before native synthesis qualification",
        "plan_sha256": args.plan_sha256, "source_sha256": digest(Path(__file__)),
        "reference_onset_only": bool(plan.get("reference_prefix")),
        "registered": len(rows) + sum(omitted.values()), "paired": len(rows),
        "scripts": len({row.script for row in rows}), "omitted": dict(omitted),
        "axes": results, **({"expansion": expanded} if expanded else {}),
    })


if __name__ == "__main__":
    main()
