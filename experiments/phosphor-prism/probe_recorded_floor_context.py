"""Test whether the current floor's audio helps distinguish annotated dialogue acts at onset."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import wave

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from audit_ami_backchannels import FRAME, LEAD, RATE, TAIL, digest


HORIZONS_MS = (120, 240)
FALSE_CUT_LIMIT = 0.05
COHORTS = {"ami": ("Assess", "Backchannel"), "icsi": ("floor_grab", "backchannel")}
FREQUENCY_BANDS_HZ = (80, 160, 300, 550, 900, 1_500, 2_500, 4_000, 7_000)
FREQUENCY_HZ = np.fft.rfftfreq(512, d=1 / RATE)
FILTERS = [(FREQUENCY_HZ >= low) & (FREQUENCY_HZ < high)
           for low, high in zip(FREQUENCY_BANDS_HZ, FREQUENCY_BANDS_HZ[1:])]


def prefix(files, row, channel, horizon):
    frames = LEAD + horizon * RATE // 1_000
    with wave.open(str(files[row["meeting"], channel]), "rb") as audio:
        audio.setpos(row["window_start"])
        pcm = audio.readframes(frames)
    if len(pcm) != frames * 2:
        raise ValueError("truncated causal audio prefix")
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768


def acoustic(samples):
    frames = samples.reshape(-1, FRAME)
    power = np.abs(np.fft.rfft(frames * np.hanning(FRAME), n=512)) ** 2
    bands = np.column_stack([np.log1p(power[:, band].sum(axis=1)) for band in FILTERS])
    rms = np.log1p(np.linalg.norm(frames, axis=1))
    features = np.column_stack((bands, rms))
    earlier, recent = features[:LEAD // FRAME], features[LEAD // FRAME:]
    return np.concatenate((recent.mean(axis=0), recent.std(axis=0),
                           recent.mean(axis=0) - earlier[-8:].mean(axis=0), recent.max(axis=0)))


def evaluate(scores, target, cutoff):
    positive = scores >= cutoff
    return {
        "target_retained": int(positive[target].sum()), "target_total": int(target.sum()),
        "backchannel_cuts": int(positive[~target].sum()), "backchannel_total": int((~target).sum()),
        "auc": float(roc_auc_score(target, scores)),
    }


def threshold(scores, target):
    negative = np.sort(scores[~target])
    allowed = int(len(negative) * FALSE_CUT_LIMIT)
    return float(np.nextafter(negative[-allowed - 1], np.inf))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "media", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--cohort", choices=sorted(COHORTS), default="ami")
    args = parser.parse_args()
    audited = json.loads(args.audit.read_text())
    if digest(args.media) != audited["headset_inventory_sha256"]:
        raise ValueError("the supplied headset inventory differs from the audited input")
    files = {}
    for asset in json.loads(args.media.read_text())["tracks"]:
        path = args.media.parent / asset["path"]
        if digest(path) != asset["sha256"]:
            raise ValueError(f"changed headset input: {path.name}")
        files[asset["meeting"], asset["channel"]] = path
    positive_label, negative_label = COHORTS[args.cohort]
    rows = [row for row in audited["rows"] if row["other_channel"] is not None
            and row["label"] in (positive_label, negative_label)]
    identities = np.asarray([row["meeting"] for row in rows])
    meetings = sorted(set(identities))
    if len(meetings) < 3:
        raise ValueError("three or more disjoint meetings are required for training, calibration and test")
    target = np.asarray([row["label"] == positive_label for row in rows])
    for row in rows:
        with wave.open(str(files[row["meeting"], row["actor_channel"]]), "rb") as audio:
            audio.setpos(row["window_start"])
            full = audio.readframes(LEAD + TAIL)
        if sha256(full).hexdigest() != row["window_sha256"]:
            raise ValueError("actor PCM differs from the audited VAD input")
    result = {
        "scope": "Offline classification at a known annotated onset. Features stop at the given horizon. "
                 "Meetings are disjoint across fit, calibration and test. Acoustic live transfer remains unmeasured.",
        "target": positive_label, "no_cut_label": negative_label,
        "excluded_without_a_single_other_channel": len(audited["rows"]) - len(rows),
        "input_sha256": args_input_pins(args),
        "calibration_false_cut_limit": FALSE_CUT_LIMIT, "folds": {}, "counts": {},
    }
    for horizon in HORIZONS_MS:
        own = np.stack([acoustic(prefix(files, row, row["actor_channel"], horizon)) for row in rows])
        floor = np.stack([acoustic(prefix(files, row, row["other_channel"], horizon)) for row in rows])
        views = {"actor": own, "actor_and_floor": np.column_stack((own, floor))}
        folds = []
        for i, heldout in enumerate(meetings):
            calibration = meetings[(i + 1) % len(meetings)]
            test = identities == heldout
            val = identities == calibration
            train = ~(test | val)
            fold = {"training_meetings": sorted(set(identities[train])), "calibration_meeting": calibration,
                    "test_meeting": heldout, "methods": {}}
            for method, features in views.items():
                model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=500, class_weight="balanced"))
                model.fit(features[train], target[train])
                scores = model.decision_function(features[val])
                cutoff = threshold(scores, target[val])
                fold["methods"][method] = {"cutoff": cutoff, "validation": evaluate(scores, target[val], cutoff),
                                           "test": evaluate(model.decision_function(features[test]), target[test], cutoff)}
            folds.append(fold)
        result["folds"][str(horizon)] = folds
        result["counts"][str(horizon)] = {}
        for method in views:
            totals = Counter()
            for fold in folds:
                totals.update({field: value for field, value in fold["methods"][method]["test"].items() if field != "auc"})
            result["counts"][str(horizon)][method] = totals
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


def args_input_pins(args):
    return {field: digest(getattr(args, field)) for field in ("audit", "media")}


if __name__ == "__main__":
    main()
