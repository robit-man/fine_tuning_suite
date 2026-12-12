"""Learn editable segment-gap duration offsets from paired human recordings."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from math import isfinite, log1p
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold

from audit_opening_breath import digest, read_pinned, words, write_json
from fit_native_cadence_targets import fit_context
from prepare_talker_word_alignment import anchors_on_reference


STOCK_GAP_S = .120
CLOCKS = ("ctc", "whisper")
MODELS = ("fixed", "style", "context")


def bind_whisper(args):
    corpus = read_pinned(args.manifest, args.manifest_sha256)
    ctc = read_pinned(args.ctc, args.ctc_sha256)
    if ctc["input_sha256"] != args.manifest_sha256:
        raise ValueError("CTC does not bind the prepared boundary corpus")
    recognized = {row["parent"]: row for row in ctc["rows"]}
    if len(recognized) != len(ctc["rows"]) or recognized.keys() != {row["parent"] for row in corpus["review"]}:
        raise ValueError("CTC does not contain all prepared waveform identities")
    rows = []
    for row in corpus["review"]:
        ctc_row = recognized[row["parent"]]
        path = args.manifest.parent / row["playback"]["file"]
        if digest(path) != row["playback"]["sha256"] or ctc_row["hash"] != row["playback"]["sha256"]:
            raise ValueError(f"The two clocks must read the same original recording: {row['parent']}")
        rows.append({**row, "path": str(path)})
    write_json(args.out, {
        "scope": "Independent clock for the frozen segment pacing corpus",
        "audio_origin": corpus.get("audio_origin", "human matched reading"),
        "inputs": {"ctc": args.ctc_sha256},
        "manifest_sha256": args.manifest_sha256, "rows": rows,
    })


def keyed_word_spans(corpus, ctc, whisper):
    maps = tuple({row["parent"]: row for row in clock["rows"]} for clock in (ctc, whisper))
    expected = {row["parent"] for row in corpus["review"]}
    if any(dict_rows.keys() != expected or len(dict_rows) != len(clock["rows"]) for dict_rows, clock in
           zip(maps, (ctc, whisper), strict=True)):
        raise ValueError("Both speech clocks must retain every waveform")
    matched = {}
    for row in corpus["review"]:
        key = row["parent"]
        native, second = (mapping[key] for mapping in maps)
        checksum = row["playback"]["sha256"]
        if checksum != native["hash"] or checksum != second["sha256"]:
            raise ValueError(f"Waveform bytes differ between boundary clocks: {key}")
        reference = words(row["annotation"])
        spans = [{**span, "word": token, "posterior_mean": 1.}
                 for span in second.get("words", ()) for token in words(span["word"])]
        matched[key] = {"ctc": anchors_on_reference(reference, native),
                        "whisper": anchors_on_reference(reference, {"word_spans": spans})}
    return matched


def gap_at(anchors, position):
    if position - 1 not in anchors or position not in anchors:
        return None
    gap = anchors[position]["start_s"] - anchors[position - 1]["end_s"]
    return gap if isfinite(gap) and gap >= 0. else None


def observed_targets(corpus, clocks):
    measured, omitted = [], []
    for pair in corpus["pairs"]:
        for cut in pair["boundaries"]:
            target = {}
            position = cut["right_word"]
            for clock in CLOCKS:
                neutral, directed = (gap_at(clocks[pair[key]][clock], position) for key in ("neutral", "directed"))
                if neutral is not None and directed is not None:
                    target[clock] = {"neutral_s": neutral, "directed_s": directed, "delta_s": directed - neutral}
            identity = {key: pair[key] for key in ("neutral", "directed", "style", "script_sha256", "speaker", "split")}
            if "evaluation_corpus" in pair:
                identity["evaluation_corpus"] = pair["evaluation_corpus"]
            if target.keys() != set(CLOCKS):
                omitted.append({**identity, "boundary": cut, "available_clocks": sorted(target)})
                continue
            features = {"style": pair["style"], "boundary_kind": cut["kind"],
                        "prior_segment_words": log1p(cut["segment_words"]), "boundary_index": log1p(cut["number"])}
            measured.append({**identity, "boundary": cut, "features": features, "target": target})
    return measured, omitted


def predict_fits(rows, fitting, checking):
    scripts = [rows[index]["script_sha256"] for index in fitting]
    features = [rows[index]["features"] for index in fitting]
    target = np.asarray([np.mean([rows[index]["target"][clock]["delta_s"] for clock in CLOCKS]) for index in fitting])
    by_style = defaultdict(list)
    for index, amount in zip(fitting, target, strict=True):
        by_style[rows[index]["style"]].append(amount)
    medians = {style: float(np.median(values)) for style, values in by_style.items()}
    overall = float(np.median(target))
    vectorizer, model = fit_context(features, target, scripts)
    raw = {"fixed": np.zeros(len(checking)),
           "style": np.asarray([medians.get(rows[index]["style"], overall) for index in checking]),
           "context": model.predict(vectorizer.transform([rows[index]["features"] for index in checking]))}
    # The editable silence can be reduced to zero. Segment audio remains at full length.
    output = {name: np.maximum(-STOCK_GAP_S, values) for name, values in raw.items()}
    parameters = {"style": {"medians": medians, "fallback": overall},
                  "context": {"features": vectorizer.get_feature_names_out().tolist(),
                              "coefficients": model.coef_.tolist(), "intercept": float(model.intercept_)}}
    return output, parameters


def error(rows, predictions):
    scripts = np.asarray([row["script_sha256"] for row in rows])
    return {name: {clock: float(np.mean([np.mean(abs(values[scripts == script] -
                        np.asarray([row["target"][clock]["delta_s"] for row in rows])[scripts == script]))
                        for script in np.unique(scripts)])) for clock in CLOCKS}
            for name, values in predictions.items()}


def context_offset(features, weights):
    values = []
    for key in weights["features"]:
        name, sep, value = key.partition("=")
        values.append(float(features.get(name) == value) if sep else float(features.get(name, 0.)))
    return max(-STOCK_GAP_S, float(np.dot(values, weights["coefficients"])) + weights["intercept"])


def load_measurements(args):
    corpus = read_pinned(args.manifest, args.manifest_sha256)
    ctc = read_pinned(args.ctc, args.ctc_sha256)
    whisper = read_pinned(args.whisper, args.whisper_sha256)
    plan = read_pinned(args.whisper_plan, args.whisper_plan_sha256)
    if (ctc["input_sha256"] != args.manifest_sha256 or plan["manifest_sha256"] != args.manifest_sha256
            or whisper["plan_sha256"] != args.whisper_plan_sha256 or whisper["ctc_sha256"] != args.ctc_sha256):
        raise ValueError("The clocks do not bind the frozen pacing corpus")
    rows, omitted = observed_targets(corpus, keyed_word_spans(corpus, ctc, whisper))
    return corpus, rows, omitted


def qualify(args):
    """Evaluate a locked model without fitting parameters or changing the candidate."""
    corpus, rows, omitted = load_measurements(args)
    frozen = read_pinned(args.frozen_fit, args.frozen_fit_sha256)
    if (corpus["independent_of_sha256"] != frozen["manifest_sha256"]
            or frozen["selected_on_training_folds"] != "context" or not frozen["passed_target_gate"]):
        raise ValueError("Qualification must use the registered frozen contextual model")
    scripts = {row["script_sha256"] for row in corpus["pairs"]}
    speakers = {row["speaker"] for row in corpus["pairs"]}
    if (scripts & {row["script_sha256"] for row in frozen["rows"]}
            or speakers & {row["speaker"] for row in frozen["rows"] if row["split"] == "train"}
            or {pair["split"] for pair in corpus["pairs"]} != {"dev"}):
        raise ValueError("Qualification must use fresh scripts and readers outside fitting")
    weights = frozen["parameters"]
    cohorts = defaultdict(list)
    for row in rows:
        offset = context_offset(row["features"], weights)
        row["speaker_script_disjoint"] = {"context": offset}
        cohorts[row["evaluation_corpus"]].append(row)
    metrics = {}
    for name in sorted({pair["evaluation_corpus"] for pair in corpus["pairs"]}):
        retained = cohorts[name]
        pairs = [pair for pair in corpus["pairs"] if pair["evaluation_corpus"] == name]
        estimates = np.asarray([row["speaker_script_disjoint"]["context"] for row in retained])
        mae = error(retained, {"fixed": np.zeros(len(retained)), "context": estimates}) if retained else None
        metrics[name] = {
            "candidate_boundaries": sum(len(pair["boundaries"]) for pair in pairs),
            "measured_boundaries": len(retained),
            "registered_speakers": sorted({pair["speaker"] for pair in pairs}),
            "measured_speakers": sorted({row["speaker"] for row in retained}),
            "measured_scripts": len({row["script_sha256"] for row in retained}),
            "script_macro_mae_s": mae,
        }
    primary = metrics.get("expresso", {}).get("script_macro_mae_s")
    write_json(args.out, {
        "scope": "Independent human target evaluation of the frozen native gap-duration model",
        "evaluation_only": True, "frozen_fit_sha256": args.frozen_fit_sha256,
        "source_sha256": digest(Path(__file__)), "manifest_sha256": args.manifest_sha256,
        "ctc_sha256": args.ctc_sha256, "whisper_sha256": args.whisper_sha256,
        "stock_insert_s": STOCK_GAP_S, "selected_on_training_folds": "context", "parameters": weights,
        "dev_rows": len(rows), "dev_scripts": len({row["script_sha256"] for row in rows}),
        "passed_target_gate": bool(primary and all(primary["context"][name] < primary["fixed"][name] for name in CLOCKS)),
        "cohorts": metrics, "rows": rows, "omitted_boundaries": omitted,
    })


def fit(args):
    _, rows, omitted = load_measurements(args)
    train, dev = (np.asarray([i for i, row in enumerate(rows) if row["split"] == split]) for split in ("train", "dev"))
    scripts = np.asarray([row["script_sha256"] for row in rows])
    speakers = np.asarray([row["speaker"] for row in rows])
    if (len(set(scripts[train])) < 4 or not len(dev) or set(scripts[train]) & set(scripts[dev])
            or set(speakers[train]) & set(speakers[dev])):
        raise ValueError("Need sufficient script- and speaker-disjoint confirmed boundary measurements")
    oof = {name: np.zeros(len(train)) for name in MODELS}
    for left, right in GroupKFold(n_splits=4).split(train, groups=scripts[train]):
        estimates, _ = predict_fits(rows, train[left], train[right])
        for name, prediction in estimates.items():
            oof[name][right] = prediction
    train_error = error([rows[i] for i in train], oof)
    selected = min(MODELS, key=lambda name: max(train_error[name][clock] / max(1e-9, train_error["fixed"][clock])
                                                for clock in CLOCKS))
    dev_prediction, weights = predict_fits(rows, train, dev)
    dev_error = error([rows[i] for i in dev], dev_prediction)
    passed = selected != "fixed" and all(dev_error[selected][clock] < dev_error["fixed"][clock] for clock in CLOCKS)
    result_rows = [{**rows[i], "training_oof": {name: float(value[position]) for name, value in oof.items()}}
                   for position, i in enumerate(train)]
    result_rows.extend({**rows[i], "speaker_script_disjoint": {name: float(value[position]) for name, value in dev_prediction.items()}}
                       for position, i in enumerate(dev))
    write_json(args.out, {
        "scope": "Human paired gap-duration target prediction at confirmed original Talker segment boundaries",
        "source_sha256": digest(Path(__file__)), "manifest_sha256": args.manifest_sha256, "ctc_sha256": args.ctc_sha256,
        "whisper_sha256": args.whisper_sha256, "stock_insert_s": STOCK_GAP_S,
        "train_rows": len(train), "train_scripts": len(set(scripts[train])), "dev_rows": len(dev), "dev_scripts": len(set(scripts[dev])),
        "scored_by_style": {split: dict(Counter(rows[i]["style"] for i in indices))
                            for split, indices in (("train", train), ("dev", dev))},
        "train_oof_mae_s": train_error, "dev_mae_s": dev_error, "selected_on_training_folds": selected,
        "passed_target_gate": passed, "parameters": weights.get(selected, {}), "rows": result_rows,
        "omitted_boundaries": omitted,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    for name, handler, sources in (("whisper-plan", bind_whisper, ("manifest", "ctc")),
                                  ("fit", fit, ("manifest", "ctc", "whisper", "whisper-plan")),
                                  ("qualify", qualify, ("manifest", "ctc", "whisper", "whisper-plan", "frozen-fit"))):
        command = commands.add_parser(name)
        for source in sources:
            command.add_argument(f"--{source}", type=Path, required=True)
            command.add_argument(f"--{source}-sha256", required=True)
        command.add_argument("--out", type=Path, required=True)
        command.set_defaults(handler=handler)
    args = cli.parse_args()
    args.handler(args)
