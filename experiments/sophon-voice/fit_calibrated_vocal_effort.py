"""Fit a gain-independent vocal effort readout on calibrated, matched speech."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path, PurePosixPath
import re
from zipfile import ZipFile

import numpy as np
import soundfile
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from audit_opening_breath import digest, write_json
from probe_perceived_strength import FEATURE_NAMES, features


GRADES = ("soft", "normal", "loud", "very_loud")
TAKE = re.compile(r"sp(?P<speaker>\d+)_s(?P<session>[12])_sen(?P<script>\d+)_(?P<grade>soft|normal|loud|very[_ -]?loud)", re.I)
LABELS = "Metadata_with_labels_SENT_fullband.csv"


def field_key(value):
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def index(archive):
    metadata, = (name for name in archive.namelist() if PurePosixPath(name).name.casefold() == LABELS.casefold())
    reader = csv.DictReader(StringIO(archive.read(metadata).decode("utf-8-sig")))
    headers = {field_key(name): name for name in reader.fieldnames}
    filename = headers["filename"]
    spl = headers["leqcf"]
    labels = {}
    duplicate_labels = 0
    for row in reader:
        basename = PurePosixPath(row[filename].replace("\\", "/")).name.casefold().removesuffix(".wav")
        value = float(row[spl])
        if not np.isfinite(value) or (basename in labels and labels[basename] != row):
            raise ValueError("Expected one consistent finite calibrated C-weighted SPL label per utterance")
        duplicate_labels += basename in labels
        labels[basename] = row
    groups = defaultdict(dict)
    unlabelled = []
    observed = set()
    for name in archive.namelist():
        path = PurePosixPath(name)
        match = TAKE.fullmatch(path.stem)
        if path.suffix.lower() != ".wav" or match is None:
            continue
        basename = path.stem.casefold()
        if basename not in labels:
            unlabelled.append(name)
            continue
        speaker, session, script = (int(match[field]) for field in ("speaker", "session", "script"))
        grade = "very_loud" if match["grade"].casefold().startswith("very") else match["grade"].casefold()
        bucket = groups[speaker, script, session]
        if grade in bucket:
            raise ValueError(f"Repeated calibrated utterance for {speaker}/{script}/{session}/{grade}")
        bucket[grade] = {"member": name, "db_spl": float(labels[basename][spl])}
        observed.add(basename)
    inventory = {"labelled_utterances": len(labels), "identical_label_duplicates": duplicate_labels,
                 "unlabelled_wavs": unlabelled, "labels_without_audio": sorted(labels.keys() - observed)}
    return metadata, spl, groups, inventory


def fold(values, tag, training_count):
    ordered = sorted(values, key=lambda value: sha256(f"avid-source-fold-v1/{tag}/{value}".encode()).digest())
    return set(ordered[:training_count]), set(ordered[training_count:])


def extract(item):
    key, raw = item
    signal, rate = soundfile.read(BytesIO(raw), dtype="float64")
    normalized, recorded = features(signal, rate)
    if len(normalized) != len(FEATURE_NAMES) or not np.isfinite(np.r_[normalized, recorded]).all():
        raise ValueError(f"Nonfinite vocal-effort features: {key}")
    return key, normalized, recorded


def matrices(groups, profiles):
    trained, recorded, calibrated = [], [], []
    for _, takes in groups:
        rows = [profiles[takes[grade]["member"]] for grade in GRADES]
        values = np.stack([row[0] for row in rows])
        power = np.array([row[1] for row in rows])
        spl = np.array([takes[grade]["db_spl"] for grade in GRADES])
        trained.append(values - values[1])
        recorded.append((power - power[1])[:, None])
        calibrated.append(spl - spl[1])
    return np.stack(trained), np.stack(recorded), np.stack(calibrated)


def fit(values, targets):
    flattened = values.reshape(-1, values.shape[-1])
    scaler = StandardScaler(with_mean=False).fit(flattened)
    model = Ridge(alpha=10., fit_intercept=False).fit(scaler.transform(flattened), targets.ravel())
    return model.coef_ / scaler.scale_


def metrics(estimate, target):
    keep = np.arange(len(GRADES)) != 1
    change = np.diff(target, axis=1)
    informative = change != 0
    ranks = (change * np.diff(estimate, axis=1) > 0) & informative
    return {"mae_db": float(np.mean(np.abs(estimate[:, keep] - target[:, keep]))),
            "ranked_adjacent": int(ranks.sum()), "measured_adjacent": int(informative.sum()),
            "non_neutral_takes": int(target[:, keep].size)}


def run(args):
    if digest(args.archive) != args.archive_sha256:
        raise ValueError("Use the pinned original full-band archive")
    args.out.mkdir(mode=0o700)
    with ZipFile(args.archive) as archive:
        metadata, spl_column, groups, inventory = index(archive)
        actors = fold({speaker for speaker, _, _ in groups}, "actor", 35)
        scripts = fold({script for _, script, _ in groups}, "script", 15)
        selected = [[(key, takes) for key, takes in sorted(groups.items())
                     if key[0] in actors[side] and key[1] in scripts[side] and key[2] == side + 1
                     and takes.keys() == set(GRADES)] for side in (0, 1)]
        if not all(selected) or not all(actors) or not all(scripts):
            raise ValueError("Require complete quartets with disjoint actors, scripts and sessions")
        names = {take["member"] for cohort in selected for _, takes in cohort for take in takes.values()}
        write_json(args.out / "cohorts.json", {"archive_sha256": args.archive_sha256, "inventory": inventory,
                   "fitting": selected[0], "held": selected[1]})
        profiles = {}
        tasks = ((key, archive.read(key)) for key in sorted(names))
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for count, (key, normalized, recorded) in enumerate(pool.map(extract, tasks, chunksize=2), 1):
                profiles[key] = normalized, recorded
                print(f"Measured AVID utterances {count}/{len(names)}", flush=True)
        source_sha = sha256(archive.read(metadata)).hexdigest()
    fitting, held = (matrices(cohort, profiles) for cohort in selected)
    slopes = [fit(values, fitting[-1]) for values in fitting[:2]]
    effort = held[0] @ slopes[0]
    raw_level = held[1] @ slopes[1]
    rng = np.random.default_rng(20261214)
    perturbations = rng.choice([-6., 6.], size=held[-1].shape)
    relative_gain = perturbations - perturbations[:, 1:2]
    challenged_level = (held[1] + relative_gain[..., None]) @ slopes[1]
    result = {
        "scope": "Exploratory source-only vocal effort calibration from measured within-speaker SPL differences",
        "archive_sha256": args.archive_sha256, "metadata_sha256": source_sha, "spl_column": spl_column,
        "grades": GRADES, "features": FEATURE_NAMES, "total_archive_groups": len(groups),
        "cohorts_sha256": digest(args.out / "cohorts.json"),
        "fit_and_held": [{"groups": len(cohort), "actors": sorted(actors[side]), "scripts": sorted(scripts[side]), "session": side + 1}
                         for side, cohort in enumerate(selected)],
        "coefficients": {"normalized_speech": slopes[0].tolist(), "recorded_level": slopes[1].tolist()},
        "held_results": {"normalized_speech": metrics(effort, held[-1]), "recorded_level": metrics(raw_level, held[-1]),
                         "recorded_level_under_analytic_gain": metrics(challenged_level, held[-1])},
    }
    write_json(args.out / "report.json", result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--archive-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    run(parser.parse_args())
