"""Test an offline phone teacher and a packet-only student on pause placement."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from tokenizers import Tokenizer

from align_native_pause_phones import BOUNDARY_FEATURES, boundary_statistics, pronunciation_dictionary, word_boundaries
from audit_opening_breath import digest, read_pinned, write_json
from fit_emitted_pause_boundary import HOP, NONPAUSE_LIMIT, PROTECTED_LIMIT, RATE, limit_threshold, summarize
from fit_native_pause_interior import (
    ACOUSTIC_PCA_RANK, QUIET_WINDOWS_MS, buffered_centers, evaluate_actions, finite_threshold, first_packet_groups,
    fit_model, model_weights, predict, score_cuts, span_acoustics, span_triggers, speech_threshold, training_rows,
)
from qualify_native_pause_interior import read_checkpoint
from training_suite.sophon_speech import MARKUP


PHONE_FEATURES = ("peak_phone_20ms", "peak_phone_40ms", "mean_phone_60ms", "peak_frication_40ms",
                  "time_since_phone", "time_until_phone")
FRICATION = {"f", "s", "ʃ", "θ", "h", "ç", "x"}
PHONE_HORIZON = .16


def phone_statistics(posteriors, positions, input_rate, stride, field, blank, frication):
    times = (np.arange(len(posteriors)) * stride + (field - 1) / 2) / input_rate
    nonblank = 1 - posteriors[:, blank]
    friction = posteriors[:, frication].sum(axis=1)
    emissions = times[nonblank >= .5]
    output = []
    for point in positions:
        distance = np.abs(times - point)
        past = emissions[emissions <= point]
        future = emissions[emissions > point]
        before = min(PHONE_HORIZON, point - past[-1]) if len(past) else PHONE_HORIZON
        after = min(PHONE_HORIZON, future[0] - point) if len(future) else PHONE_HORIZON
        output.append((np.max(nonblank[distance <= .02], initial=0.),
                       np.max(nonblank[distance <= .04], initial=0.),
                       np.mean(nonblank[distance <= .06]) if np.any(distance <= .06) else 0.,
                       np.max(friction[distance <= .04], initial=0.),
                       before / PHONE_HORIZON, after / PHONE_HORIZON))
    return np.asarray(output).reshape(-1, len(PHONE_FEATURES))


def teacher_targets(args, summary, parents, samples, proposed):
    by_case = {row["case"]: row for row in summary["rows"]}
    pins = summary["input_sha256"]
    names = ("registration", "stock", "source", "ctc", "whisper_plan", "whisper", "supplemental")
    if (len(by_case) != len(summary["rows"]) or set(by_case) != set(parents)
            or any(pins[name] != getattr(args, f"{name}_sha256") for name in names)):
        raise ValueError("Phone evidence must cover the exact admitted training waveform inventory")
    friction = [int(i) for i, phone in summary["vocabulary"].items() if phone in FRICATION]
    if not friction:
        raise ValueError("The fixed teacher must supply the declared frication symbols")
    dictionary, annotations = None, {}
    if args.dictionary:
        if digest(args.dictionary) != args.dictionary_sha256:
            raise ValueError("The training dictionary changed")
        dictionary = pronunciation_dictionary(args.dictionary)
        auxiliary = read_pinned(args.supplemental, args.supplemental_sha256)["capture"]
        captures = (read_pinned(args.stock, args.stock_sha256),
                    read_pinned(Path(auxiliary["path"]), auxiliary["sha256"]))
        annotations = {row["id"]: MARKUP.sub("", row["tagged_text"])
                       for source in captures for row in source["rows"]}
    feature_count = len(PHONE_FEATURES) + (len(BOUNDARY_FEATURES) if dictionary else 0)
    targets = np.zeros((len(samples), feature_count))
    alignment = {}
    for key, row in by_case.items():
        path = args.teacher.parent / f"{key}.safetensors"
        if digest(path) != row["posterior_sha256"]:
            raise ValueError(f"Phone posterior changed: {key}")
        posterior = load_file(path)["posterior"]
        if posterior.shape != (row["frames"], len(summary["vocabulary"])):
            raise ValueError(f"Phone lattice shape changed: {key}")
        indices = proposed[parents[proposed] == key]
        points = (samples[indices] - HOP / 2) / RATE
        features = phone_statistics(posterior, points, summary["input_rate"], summary["input_stride"],
                                    summary["input_receptive_field"], summary["blank_id"], friction)
        if dictionary:
            spans, readout = word_boundaries(posterior, annotations[key], dictionary, summary["vocabulary"],
                                            summary["blank_id"], summary["input_stride"],
                                            summary["input_receptive_field"], summary["input_rate"])
            alignment[key] = {"cohort": row["cohort"], **readout}
            features = np.column_stack((features, boundary_statistics(spans, points)))
        targets[indices] = features
    return targets, alignment


def fit_student(base, acoustic, targets, fitting):
    pca = PCA(n_components=ACOUSTIC_PCA_RANK, svd_solver="full").fit(np.unique(acoustic[fitting], axis=0))
    features = np.column_stack((base[fitting], pca.transform(acoustic[fitting])))
    scaler = StandardScaler().fit(features)
    ridge = Ridge(alpha=25.).fit(scaler.transform(features), targets[fitting])
    return pca, scaler, ridge


def predict_student(base, acoustic, pca, scaler, ridge):
    features = np.column_stack((base, pca.transform(acoustic)))
    return np.clip(ridge.predict(scaler.transform(features)), 0., 1.)


def crossfit_student(base, acoustic, targets, parents, fitting):
    predicted = np.zeros_like(targets)
    folds = GroupKFold(n_splits=3).split(fitting, groups=parents[fitting])
    for left, right in folds:
        train, check = fitting[left], fitting[right]
        model = fit_student(base, acoustic, targets, train)
        predicted[check] = predict_student(base[check], acoustic[check], *model)
    return predicted


def student_cut_scores(base, acoustic, labels, sites, targets, primary_count, parents, splits):
    phone_scores = np.full(len(labels), -np.inf)
    teacher_errors, student_errors = [], []
    for original_train, original_held in splits:
        fitting = np.intersect1d(sites, original_train, assume_unique=True)
        checking = np.intersect1d(sites, original_held, assume_unique=True)
        predicted = crossfit_student(base, acoustic, targets, parents, fitting)
        student = fit_student(base, acoustic, targets, fitting)
        predicted[checking] = predict_student(base[checking], acoustic[checking], *student)
        average = targets[fitting].mean(axis=0)
        teacher_errors.append(np.abs(targets[checking] - average))
        student_errors.append(np.abs(targets[checking] - predicted[checking]))
        combined = np.column_stack((base, predicted))
        cut = fit_model(combined, acoustic, labels, fitting[fitting < primary_count])
        phone_scores[checking] = predict(combined[checking], acoustic[checking], *cut)
    fields = {"constant_mean_absolute_error": np.concatenate(teacher_errors).mean(axis=0).tolist(),
              "student_mean_absolute_error": np.concatenate(student_errors).mean(axis=0).tolist()}
    return phone_scores, fields


def train(args):
    current, method, prior_frames, _, prior_cut = read_checkpoint(args)
    coverage = read_pinned(args.coverage, args.coverage_sha256)
    baseline = read_pinned(args.baseline, args.baseline_sha256)
    teacher = read_pinned(args.teacher, args.teacher_sha256)
    if (current["coverage_sha256"] != args.coverage_sha256 or current["baseline_fit_sha256"] != args.baseline_sha256
            or current["supplemental_sha256"] != args.supplemental_sha256
            or coverage["split"] != "train" or not coverage["passes_support_gate"]
            or digest(args.tokenizer) != baseline["tokenizer_sha256"]):
        raise ValueError("Use the exact admitted training split, tokenizer and expanded frame trigger")
    count, extra, rows = training_rows(args, Tokenizer.from_file(str(args.tokenizer)))
    base, acoustic, labels, gaps, parents, ends, quiet, eligible, packets = rows
    mask = np.arange(len(labels)) < count
    active = eligible[:, QUIET_WINDOWS_MS.index(method["window_ms"])]
    initial = np.flatnonzero(eligible[:count, 0])
    extra_rows = count + np.flatnonzero(eligible[count:, 0])
    folds = [(np.r_[initial[left], extra_rows], initial[right]) for left, right in
             GroupKFold(n_splits=4).split(initial, groups=parents[initial])]
    frame_scores = np.full(len(labels), -np.inf)
    for left, right in folds:
        fitting, checking = left[active[left]], right[active[right]]
        model = fit_model(base, acoustic, labels, fitting)
        frame_scores[checking] = predict(base[checking], acoustic[checking], *model)
    frame_threshold = max(limit_threshold(frame_scores, mask & (labels == "speech"), PROTECTED_LIMIT),
                          limit_threshold(frame_scores, mask & (labels != "gap"), NONPAUSE_LIMIT))
    frames = summarize(frame_scores[mask], frame_threshold, labels[mask], parents[mask], ends[mask], gaps[mask])
    if frames != prior_frames["frame_at_trigger_threshold"] or frame_threshold != prior_frames["frame_threshold"]:
        raise ValueError("The grouped frame trigger must reproduce the existing fit")

    spans = first_packet_groups(active, quiet, parents, packets)
    proposed = buffered_centers(spans, base[:, 0])[method["placement"]]
    triggered = proposed[span_triggers(frame_scores, spans, frame_threshold)["any_frame"]]
    base_at_cut = np.zeros((len(base), base.shape[1] + 4))
    base_at_cut[:, :base.shape[1]] = base
    base_at_cut[proposed, base.shape[1]:] = span_acoustics(spans, base)
    teacher_features, alignment = teacher_targets(args, teacher, parents, ends, proposed)

    def primary_cut(features, state, categories, rows):
        return fit_model(features, state, categories, rows[rows < count])

    original = score_cuts(primary_cut, base_at_cut, acoustic, labels, proposed, folds)
    direct = score_cuts(primary_cut, np.column_stack((base_at_cut, teacher_features)), acoustic, labels, proposed, folds)
    student, errors = student_cut_scores(base_at_cut, acoustic, labels, proposed, teacher_features, count, parents, folds)
    results = {}
    for name, scores in (("original", original), ("offline_phone_oracle", direct), ("packet_only_student", student)):
        cutoff = speech_threshold(scores, triggered, labels)
        results[name] = {"threshold": finite_threshold(cutoff),
                         **evaluate_actions(scores, cutoff, triggered, labels, parents, gaps)}
    if results["original"] != {name: prior_cut[name] for name in ("threshold", "detected_sites", "actions")}:
        raise ValueError("The baseline cut decisions must match the expanded trigger-only fit")
    selected = results["packet_only_student"]["detected_sites"] >= current["required_sites"] and (
        results["packet_only_student"]["detected_sites"] > results["original"]["detected_sites"]
    )
    weights = {}
    if selected:
        state = fit_student(base_at_cut, acoustic, teacher_features, proposed)
        pca, scaler, ridge = state
        predicted = crossfit_student(base_at_cut, acoustic, teacher_features, parents, proposed)
        cut = primary_cut(np.column_stack((base_at_cut, predicted)), acoustic, labels, proposed)
        weights = {"student": {"pca_mean": pca.mean_.tolist(), "pca_components": pca.components_.tolist(),
                               "feature_mean": scaler.mean_.tolist(), "feature_scale": scaler.scale_.tolist(),
                               "coefficients": ridge.coef_.tolist(), "intercept": ridge.intercept_.tolist()},
                   "cut": model_weights(*cut)}
    write_json(args.out, {
        "scope": "Phone teacher and packet-only student on the unchanged 64-script grouped validation",
        "source_sha256": digest(Path(__file__)), "trigger_fit_sha256": args.fit_sha256, "teacher_sha256": args.teacher_sha256,
        "supplemental_clips": extra, "target_names": (*PHONE_FEATURES, *(BOUNDARY_FEATURES if alignment else ())),
        "teacher_prediction": errors, "dictionary_sha256": args.dictionary_sha256,
        "alignment_source_sha256": digest(Path(__file__).with_name("align_native_pause_phones.py")) if alignment else None,
        "word_alignment": alignment,
        "frame_protection": frames["categories"], "results": results, "student_selected": selected, "weights": weights,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("stock", "registration", "ctc", "whisper-plan", "whisper", "supplemental", "coverage", "fit", "baseline", "teacher"):
        parser.add_argument(f"--{name}", type=Path, required=True)
        parser.add_argument(f"--{name}-sha256", required=True)
    for name in ("voice", "source"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--dictionary", type=Path)
    parser.add_argument("--dictionary-sha256")
    parser.add_argument("--out", type=Path, required=True)
    parser.set_defaults(split="train")
    args = parser.parse_args()
    if bool(args.dictionary) != bool(args.dictionary_sha256):
        parser.error("A pronunciation dictionary requires its exact digest")
    train(args)
