"""Fit native voicing protection from unchanged stock pitch windows."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json


RATE = 24_000
HOP = 480
FLOORS_HZ = (10., 20., 35., 50., 65., 80.)


def observe(task):
    import librosa
    import soundfile
    import torch

    from native_voicing import FEATURE_NAMES, SPECTRAL_FEATURE_NAMES, voicing_features

    key, path, waveform_sha, samples, calls, focus, spectral = task
    if digest(path) != waveform_sha or samples % HOP:
        raise ValueError(f"archived stock word waveform changed: {key}")
    pcm, rate = soundfile.read(path, dtype="float32")
    if pcm.shape != (samples,) or rate != RATE:
        raise ValueError(f"archived stock word waveform geometry changed: {key}")
    f0, voiced, _ = librosa.pyin(pcm, sr=RATE, fmin=65, fmax=475, frame_length=1536, hop_length=HOP // 2)
    emitted_voicing = (voiced & np.isfinite(f0))[1::2]
    count = samples // HOP
    if len(emitted_voicing) != count:
        raise ValueError(f"pitch tracker clock differs from the native mel clock: {key}")
    original_f0 = np.full(count, np.nan)
    names = FEATURE_NAMES + SPECTRAL_FEATURE_NAMES if spectral else FEATURE_NAMES
    features = np.zeros((count, len(names)))
    for item in calls:
        offset = item["offset_frame"]
        # Only use the first prediction a controller can see before committing the frame.
        pitch = np.asarray(item["pitch_hz"])
        if not pitch.size:
            continue
        positions = offset + np.arange(len(pitch))
        available = (positions < count) & (positions * HOP + HOP // 2 >= item["committed_samples"])
        indices = positions[available]
        unseen = ~np.isfinite(original_f0[indices])
        original_f0[indices[unseen]] = pitch[available][unseen]
        ready_features = voicing_features(torch.from_numpy(pitch)[None])[0].numpy()
        if spectral:
            mel_features = np.asarray(item["spectral_features"])
            if mel_features.shape != (len(pitch), len(SPECTRAL_FEATURE_NAMES)) or not np.isfinite(mel_features).all():
                raise ValueError(f"spectral features differ from the pitch frame clock: {key}")
            ready_features = np.column_stack((ready_features, mel_features))
        features[indices[unseen]] = ready_features[available][unseen]
    centers = (np.arange(count) + .5) * HOP / RATE
    windows = focus["windows_s"]
    in_context = np.logical_or.reduce([(centers >= start) & (centers < stop) for start, stop in windows])
    in_focus = (np.arange(count) >= focus["start_frame"]) & (np.arange(count) < focus["stop_frame"])
    return key, {region: (original_f0[mask], emitted_voicing[mask], features[mask])
                 for region, mask in (("focus", in_focus), ("neighborhood", in_context & ~in_focus))}


def metrics(voiced, truth, scored):
    true_voiced = int(truth.sum())
    true_unvoiced = int((~truth).sum())
    voiced_retained = int((voiced & truth).sum())
    suppressed_unvoiced = int((~voiced & ~truth).sum())
    return {"frames": len(truth), "observed": int(scored.sum()), "reference_voiced": true_voiced,
            "reference_unvoiced": true_unvoiced, "voiced_retained": voiced_retained,
            "unvoiced_suppressed": suppressed_unvoiced, "voiced_recall": voiced_retained / true_voiced,
            "balanced_accuracy": (voiced_retained / true_voiced + suppressed_unvoiced / true_unvoiced) / 2}


def fit_classifier(readings, minimum_recall, floor, names):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler

    data = {}
    for split in ("train", "validation"):
        blocks = readings[split, "focus"]
        f0, labels, features = (np.concatenate([values[index] for values in blocks]) for index in range(3))
        groups = np.concatenate([np.full(len(block[0]), i) for i, block in enumerate(blocks)])
        data[split] = f0, labels, features[:, :len(names)], groups
    f0, labels, features, groups = data["train"]
    script_weight = 1 / np.bincount(groups)[groups]

    def train(indices):
        scaler = StandardScaler().fit(features[indices], sample_weight=script_weight[indices])
        model = LogisticRegression(C=.5, max_iter=200).fit(scaler.transform(features[indices]), labels[indices],
                                                          sample_weight=script_weight[indices] / script_weight[indices].mean())
        return scaler, model

    probabilities = np.empty(len(features))
    for learn, test in GroupKFold(n_splits=4).split(features, labels, groups=groups):
        scaler, model = train(learn)
        probabilities[test] = model.predict_proba(scaler.transform(features[test]))[:, 1]
    allowed = np.isfinite(f0) & (f0 > floor)
    candidates = []
    for cutoff in np.unique(probabilities[allowed]):
        result = metrics(allowed & (probabilities >= cutoff), labels, np.isfinite(f0))
        if result["voiced_recall"] >= minimum_recall:
            candidates.append((cutoff, result))
    if not candidates:
        return None
    cutoff, training = max(candidates, key=lambda row: (row[1]["balanced_accuracy"], row[0]))
    scaler, model = train(np.arange(len(features)))
    reserve_f0, reserve_labels, reserve_features, _ = data["validation"]
    predicted = model.predict_proba(scaler.transform(reserve_features))[:, 1]
    reserved = metrics((reserve_f0 > floor) & (predicted >= cutoff), reserve_labels, np.isfinite(reserve_f0))
    return {"features": names, "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
            "coefficients": model.coef_[0].tolist(), "intercept": float(model.intercept_[0]),
            "minimum_probability": float(cutoff), "out_of_fold": training, "reserved": reserved}


def run(args):
    from native_voicing import FEATURE_NAMES, SPECTRAL_FEATURE_NAMES

    directives = read_pinned(args.directives, args.directives_sha256)
    plan = read_pinned(args.trajectories, directives["trajectories_sha256"])
    ready = read_pinned(args.ready, args.ready_sha256)
    if (ready["trajectories_sha256"] != directives["trajectories_sha256"] or ready["sample_rate_hz"] != RATE
            or ready["hop_samples"] != HOP or ready["native_pcm_exact"] != len(plan["trajectories"])):
        raise ValueError("voicing calibration requires the same exact original Talker replays")
    feature_sha = digest(Path(__file__).with_name("native_voicing.py"))
    spectral_sha = ready.get("spectral_feature_source_sha256")
    if spectral_sha and spectral_sha != feature_sha:
        raise ValueError("captured spectral features must use the frozen runtime extraction")
    floor = float(ready["voiced_floor_hz"])
    choices = sorted({floor, *(value for value in FLOORS_HZ if value >= floor)})
    cases = {key: value for key, value in directives["cases"].items() if value["focus"]}
    tasks = []
    for key, row in cases.items():
        native, item = ready["trajectories"][key], plan["trajectories"][key]
        if native["waveform_sha256"] != item["waveform_sha256"] or item["waveform_sha256"] != row["stock_sha256"]:
            raise ValueError(f"stock voicing source mismatch on {key}")
        tasks.append((key, Path(item["path"]).with_suffix(".wav"), item["waveform_sha256"], item["samples"],
                      native["calls"], row["focus"], bool(spectral_sha)))
    readings = defaultdict(list)
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        for i, (key, features) in enumerate(pool.map(observe, tasks, chunksize=2), 1):
            for region, values in features.items():
                readings[cases[key]["cohort"], region].append(values)
            print(f"progress {i}/{len(tasks)} observed stock {key}", flush=True)
    cohorts = {}
    for (cohort, region), blocks in readings.items():
        predicted = np.concatenate([item[0] for item in blocks])
        truth = np.concatenate([item[1] for item in blocks])
        scored = np.isfinite(predicted)
        cohorts.setdefault(cohort, {})[region] = {str(value): metrics(predicted > value, truth, scored) for value in choices}
    training = cohorts["train"]["focus"]
    recall = min(.95, training[str(floor)]["voiced_recall"])
    eligible = [value for value in choices if training[str(value)]["voiced_recall"] >= recall]
    selected = max(eligible, key=lambda value: (training[str(value)]["balanced_accuracy"], -value))
    classifiers = {"pitch": fit_classifier(readings, recall, floor, FEATURE_NAMES)}
    if spectral_sha:
        classifiers["pitch_and_mel"] = fit_classifier(readings, recall, floor, FEATURE_NAMES + SPECTRAL_FEATURE_NAMES)
    valid = {name: model for name, model in classifiers.items() if model}
    selected_features = max(valid, key=lambda name: valid[name]["out_of_fold"]["balanced_accuracy"], default=None)
    classifier = valid.get(selected_features)
    selected_mode = ("classifier" if classifier and classifier["out_of_fold"]["balanced_accuracy"] > training[str(selected)]["balanced_accuracy"]
                     else "floor")
    write_json(args.out, {"scope": "Original HiFT pre-commit pitch against pYIN voicing on unchanged stock waveforms.",
                          "source_sha256": digest(Path(__file__)), "directive_sha256": args.directives_sha256,
                          "ready_sha256": args.ready_sha256, "native_floor_hz": floor, "selected_floor_hz": selected,
                          "minimum_training_voiced_recall": recall, "cases": len(cases), "cohorts": cohorts,
                          "selected_mode": selected_mode, "classifier": classifier, "selected_features": selected_features,
                          "classifier_variants": classifiers, "feature_source_sha256": feature_sha})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("directives", "trajectories", "ready", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("directives", "ready"):
        cli.add_argument(f"--{name}-sha256", required=True)
    run(cli.parse_args())
