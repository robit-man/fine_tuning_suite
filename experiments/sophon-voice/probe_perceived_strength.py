"""Evaluate perceived intensity against levels and gain-independent speech features."""

import argparse
from collections import Counter, defaultdict
import os
from pathlib import Path
from random import Random

import librosa
import numpy as np
import soundfile
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from audit_opening_breath import digest, read_pinned, write_json


FEATURE_NAMES = (
    "active_duration_s", "voiced_fraction", "f0_median_log2", "f0_spread_octaves",
    "spectral_centroid_median_hz", "relative_rms_db_spread",
)
CHALLENGE_DB = 6.0
ACOUSTIC_RATE = 16_000
ACOUSTIC_HOP = 160
ACOUSTIC_WINDOW = 1024


def rms_frames(signal, rate):
    if rate != ACOUSTIC_RATE:
        signal = librosa.resample(signal, orig_sr=rate, target_sr=ACOUSTIC_RATE)
    if signal.ndim != 1 or not np.isfinite(signal).all() or len(signal) < ACOUSTIC_WINDOW:
        raise ValueError("strength features need finite mono speech")
    pad = ACOUSTIC_WINDOW // 2
    frames = librosa.util.frame(np.pad(signal, (pad, pad)), frame_length=ACOUSTIC_WINDOW, hop_length=ACOUSTIC_HOP)
    rms = np.sqrt(np.mean(frames ** 2, axis=0))
    peak = np.quantile(rms, .9)
    if peak <= 1e-6:
        raise ValueError("the admitted strength clip is effectively silent")
    active = rms / peak >= .1
    return signal, rms, peak, active


def relative_rms_spread(rms, peak, active):
    quiet, strong = np.quantile(20 * np.log10(rms[active] / peak), [.1, .9])
    return strong - quiet


def speech_frames(signal, rate):
    signal, rms, peak, active = rms_frames(signal, rate)
    normalized = signal / peak
    pitch, voiced, _ = librosa.pyin(normalized, sr=ACOUSTIC_RATE, fmin=65, fmax=475,
                                    frame_length=ACOUSTIC_WINDOW, hop_length=ACOUSTIC_HOP)
    periodic = active & voiced & np.isfinite(pitch)
    return normalized, rms, peak, pitch, active, periodic


def features(signal, rate):
    normalized, rms, peak, pitch, active, periodic = speech_frames(signal, rate)
    loudness = float(20 * np.log10(peak))
    centroid = librosa.feature.spectral_centroid(y=normalized, sr=ACOUSTIC_RATE, n_fft=ACOUSTIC_WINDOW,
                                                 hop_length=ACOUSTIC_HOP)[0]
    low, mid, high = (np.quantile(np.log2(pitch[periodic]), [.1, .5, .9]) if periodic.any() else (0., 0., 0.))
    return np.asarray([active.sum() * ACOUSTIC_HOP / ACOUSTIC_RATE, periodic.sum() / active.sum(), mid, high - low,
                       float(np.median(centroid[active])), relative_rms_spread(rms, peak, active)]), loudness


def fit(pairs, feature_map, include_level):
    rows, objectives = [], []
    for row in pairs:
        delta, loudness, winner = representation(row, feature_map)
        values = np.r_[delta, loudness] if include_level else delta
        rows.extend((values, -values))
        objectives.extend((winner, 1 - winner))
    scaler = StandardScaler().fit(rows)
    model = LogisticRegression(C=.3, fit_intercept=False, random_state=20261207, max_iter=200)
    model.fit(scaler.transform(rows), objectives)
    coefficients = model.coef_[0] / scaler.scale_
    return coefficients


def representation(row, data):
    a, b = (row[side]["id"] for side in ("a", "b"))
    features_a, rms_a = data[a]
    features_b, rms_b = data[b]
    return features_b - features_a, rms_b - rms_a, int(row["stronger"] == b)


def score_pairs(rows, data, normalized, with_level):
    results = []
    rng = Random(428701)
    for row in rows:
        delta, loudness, winner = representation(row, data)
        challenge = loudness + rng.choice((-CHALLENGE_DB, CHALLENGE_DB))
        scores = {"prompted_order": 1., "loudness_only": loudness, "normalized_prosody": float(delta @ normalized),
                  "prosody_and_level": float(np.r_[delta, loudness] @ with_level),
                  "level_only_gain_challenge": challenge,
                  "prosody_and_level_gain_challenge": float(np.r_[delta, challenge] @ with_level)}
        target = 2 * winner - 1
        results.append({"actor": row["actor"], "emotion": row["emotion"], "a": row["a"]["id"], "b": row["b"]["id"],
                        "stronger": row["stronger"], "concordance": {
                            name: 1. if value * target > 0 else 0. if value * target < 0 else .5
                            for name, value in scores.items()}})
    return results


def summarize(rows):
    if not rows:
        return {"pairs": 0}
    scores = {key: float(np.mean([row["concordance"][key] for row in rows])) for key in rows[0]["concordance"]}
    groups = defaultdict(list)
    for row in rows:
        groups[row["actor"]].append(row)
    actors = list(groups)
    delta = None
    if len(actors) > 1:
        rng = Random(20261209)
        samples = []
        for _ in range(2000):
            drawn = [r for actor in rng.choices(actors, k=len(actors)) for r in groups[actor]]
            samples.append(float(np.mean([row["concordance"]["normalized_prosody"] - row["concordance"]["loudness_only"]
                                          for row in drawn])))
        delta = np.quantile(samples, [.025, .975]).tolist()
    return {"pairs": len(rows), "actors": len(actors), "by_emotion": Counter(row["emotion"] for row in rows),
            "concordance": scores, "normalized_minus_loudness_actor_bootstrap_95": delta}


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("this offline acoustic probe requires explicit CPU scope")
    source = read_pinned(args.pairs, args.pairs_sha256)
    if args.corpus == "vivae":
        source = {
            "pairs": [{**row, "a": {"id": row["a"]}, "b": {"id": row["b"]}} for row in source["contrasts"]],
            "audio": {row["id"]: {"file": row["audio"], "sha256": row["audio_sha256"],
                                  "sample_rate_hz": row["sample_rate_hz"], "samples": row["frames"]}
                      for row in source["samples"]},
        }
    folds = {name: [row for row in source["pairs"] if row["fold"] == name and row["status"] == "directed"]
             for name in ("train", "validation", "test")}
    actors = [{row["actor"] for row in rows} for rows in folds.values()]
    if any(not actor_set for actor_set in actors) or len(set.union(*actors)) != sum(map(len, actors)):
        raise ValueError("pair evidence requires nonempty actor-disjoint folds")
    values = {}
    invariance = None
    names = {row[side]["id"] for rows in folds.values() for row in rows for side in ("a", "b")}
    for name in sorted(names):
        evidence = source["audio"][name]
        path = args.pairs.parent / evidence["file"]
        if digest(path) != evidence["sha256"]:
            raise ValueError(f"changed admitted clip {name}")
        signal, rate = soundfile.read(path, dtype="float32")
        if rate != evidence["sample_rate_hz"] or len(signal) != evidence["samples"]:
            raise ValueError(f"changed waveform geometry {name}")
        values[name] = features(signal, rate)
        if invariance is None:
            changed, rms = features(signal * .25, rate)
            np.testing.assert_allclose(changed, values[name][0], rtol=1e-5, atol=1e-5)
            invariance = {"clip": name, "normalized_max_abs_delta": float(np.max(abs(changed - values[name][0]))),
                          "measured_rms_delta_db": rms - values[name][1]}
    normalized = fit(folds["train"], values, include_level=False)
    with_level = fit(folds["train"], values, include_level=True)
    result = {}
    for name, rows in folds.items():
        scores = score_pairs(rows, values, normalized, with_level)
        result[name] = {**summarize(scores), "rows": scores}
    development = [*folds["train"], *folds["validation"]]
    out_of_actor = []
    for actor in sorted({row["actor"] for row in development}):
        comparison = [row for row in development if row["actor"] == actor]
        training = [row for row in development if row["actor"] != actor]
        out_of_actor.extend(score_pairs(comparison, values, fit(training, values, include_level=False),
                                        fit(training, values, include_level=True)))
    write_json(args.out, {"scope": "Research-only comparison to audio-only listener rankings, with paired actor holdouts",
                          "corpus": args.corpus, "pairs_sha256": args.pairs_sha256, "feature_names": FEATURE_NAMES,
                          "normalized_coefficients": normalized.tolist(), "with_rms_coefficients": with_level.tolist(),
                          "single_audio_gain_invariance": invariance, "analytic_gain_challenge_db": CHALLENGE_DB,
                          "folds": result, "development_out_of_actor": {
                              **summarize(out_of_actor), "rows": out_of_actor}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", required=True, type=Path)
    parser.add_argument("--pairs-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--corpus", choices=("crema-d", "vivae"), default="crema-d")
    run(parser.parse_args())
