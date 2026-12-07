"""Join the VIVAE core waveforms to published independent listener judgments."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
from itertools import product
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
import soundfile

from audit_opening_breath import digest, read_pinned, write_json


LEVELS = ("low", "moderate", "strong", "peak")
EMOTIONS = ("achievement", "anger", "fear", "pain", "pleasure", "surprise")
MIN_INTENSITY_GAP = .5
MIN_EMOTION_RECOGNITION = 50.


def listener_pair(a, b):
    both_recognized = min(a["listener_emotion_accuracy_pct"], b["listener_emotion_accuracy_pct"]) >= MIN_EMOTION_RECOGNITION
    delta = b["listener_intensity_mean"] - a["listener_intensity_mean"]
    directions = [b["listener_intensity_by_experiment"][experiment] - a["listener_intensity_by_experiment"][experiment]
                  for experiment in ("Exp1", "Exp3")]
    if not both_recognized:
        status = "ambiguous_emotion"
    elif abs(delta) < MIN_INTENSITY_GAP or any(value * delta <= 0 for value in directions):
        status = "uncertain_intensity_order"
    else:
        status = "directed"
    return {"a": a["id"], "b": b["id"], "actor": a["speaker"], "fold": a["fold"], "emotion": a["emotion"],
            "level_a": a["acted_intensity"], "level_b": b["acted_intensity"], "status": status,
            "mean_listener_intensity_delta": delta,
            "intensity_deltas_by_experiment": dict(zip(("Exp1", "Exp3"), directions, strict=True)),
            "stronger": (b["id"] if delta > 0 else a["id"]) if status == "directed" else None}


def run(args):
    source = read_pinned(args.ratings / "receipt.json", args.ratings_sha256)
    csv_path = args.ratings / source["ratings"]
    if source["project"] != "jmh5t" or digest(csv_path) != source["ratings_sha256"]:
        raise ValueError("expected the original VIVAE study listener ratings")
    if digest(args.archive) != args.archive_sha256:
        raise ValueError("the original VIVAE archive changed")
    with csv_path.open(newline="") as stream:
        records = list(csv.DictReader(stream))
    speakers = sorted({row["Speaker ID"] for row in records},
                      key=lambda actor: sha256(f"vivae-strength-v1:{actor}".encode()).digest())
    if len(speakers) != 10 or len(records) != 480:
        raise ValueError("expected the complete rated VIVAE core cohort")
    folds = {actor: "train" if index < 6 else "validation" if index < 8 else "test"
             for index, actor in enumerate(speakers)}
    args.out.mkdir(mode=0o700)
    (args.out / "audio").mkdir()
    joined = []
    with ZipFile(args.archive) as z:
        names = set(z.namelist())
        core = {Path(name).name for name in names if name.startswith("VIVAE/core_set/") and name.endswith(".wav")}
        official = {row["File name"] for row in records}
        if len(official) != len(records) or official != core:
            raise ValueError("listener stimulus IDs do not match the original core WAV files")
        for row in records:
            name = row["File name"]
            match = re.fullmatch(r"(S\d{2})_([a-z]+)_([a-z]+)_\d+\.wav", name)
            if not match:
                raise ValueError(f"invalid stimulus name {name}")
            actor, emotion, level = match.groups()
            if (actor, emotion, level) != (row["Speaker ID"], row["Emotion expressed"], row["Intensity expressed"]):
                raise ValueError(f"stimulus metadata changed for {name}")
            if emotion not in EMOTIONS or level not in LEVELS or row["Stimulus ID"] != Path(name).stem:
                raise ValueError(f"stimulus is outside its rated category: {name}")
            member = f"VIVAE/full_set/{name}"
            audio = z.read(member)
            if audio != z.read(f"VIVAE/core_set/{name}"):
                raise ValueError(f"core and full archive bytes differ for {name}")
            geometry = soundfile.info(io.BytesIO(audio))
            if geometry.format != "WAV" or geometry.samplerate != 44100 or geometry.channels != 1:
                raise ValueError(f"unexpected VIVAE sample clock for {name}")
            file = f"audio/{name}"
            with (args.out / file).open("xb") as stream:
                stream.write(audio)
            joined.append({"id": row["Stimulus ID"], "speaker": actor, "fold": folds[actor], "emotion": emotion,
                           "acted_intensity": level, "audio": file, "audio_sha256": sha256(audio).hexdigest(),
                           "source_member": member, "frames": geometry.frames, "sample_rate_hz": geometry.samplerate,
                           "duration_s": geometry.duration, "published_duration_value": float(row["Stimulus duration (ms)"]),
                           "listener_intensity_mean": float(row["Intensity rating (M, all)"]),
                           "listener_intensity_sd": float(row["Intensity rating (sd, all)"]),
                           "listener_intensity_by_experiment": {exp: float(row[f"Intensity rating (M, {exp})"])
                                                                for exp in ("Exp1", "Exp3")},
                           "listener_emotion_accuracy_pct": float(row["Emotion classification accuracy (%)"]),
                           "listener_authenticity_mean": float(row["Authenticity rating (M, all)"]),
                           "listener_arousal_mean": float(row["Arousal rating (M)"]),
                           "listener_valence_mean": float(row["Valence rating (M)"])})
    grouped = defaultdict(list)
    for row in joined:
        grouped[row["speaker"], row["emotion"], row["acted_intensity"]].append(row)
    if len(grouped) != 240 or any(len(rows) != 2 for rows in grouped.values()):
        raise ValueError("expected two matched items for every core speaker, cue, and stated intensity")
    contrasts = []
    for actor, emotion in product(sorted(folds), EMOTIONS):
        for lo, hi in zip(LEVELS, LEVELS[1:]):
            contrasts.extend(listener_pair(a, b) for a, b in product(grouped[actor, emotion, lo], grouped[actor, emotion, hi]))
    summary = defaultdict(Counter)
    for row in contrasts:
        summary[row["emotion"]][row["status"]] += 1
    ratios = np.array([item["published_duration_value"] / item["duration_s"] for item in joined])
    write_json(args.out / "manifest.json", {
        "scope": "Noncommercial research controls, no voice enrollment or deployable ancestry",
        "audio_license": "CC BY-NC 4.0", "archive_sha256": args.archive_sha256, "ratings_receipt_sha256": args.ratings_sha256,
        "ratings_csv_sha256": source["ratings_sha256"], "folds": folds,
        "thresholds": {"minimum_recognition_pct": MIN_EMOTION_RECOGNITION, "minimum_intensity_gap": MIN_INTENSITY_GAP},
        "duration_from_original_sample_clock": True,
        "published_duration_numeric_units_per_second": [float(ratios.min()), float(np.median(ratios)), float(ratios.max())],
        "contrasts_by_emotion": summary, "samples": joined, "contrasts": contrasts,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("ratings", "archive"):
        parser.add_argument(f"--{name}", required=True, type=Path)
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    run(parser.parse_args())
