"""Fit a human breath-frame probe and stage independently protected review ranges."""

import argparse
from collections import Counter
from itertools import groupby
from math import gcd
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import soundfile

from audit_opening_breath import digest, read_pinned, words, write_json


RATE, HOP = 16_000, 320
FRAME_S = HOP / RATE
WORD_MARGIN_S = .12
MIN_CONFIDENCE = .70
MAX_CLOCK_DISAGREEMENT_S = .12
MIN_RUN_FRAMES = 3
BANDS = (0, 250, 700, 2000, 4000, RATE // 2 + 1)


def features(audio):
    """Measure centred 40 ms frames on the existing 20 ms label grid."""
    padded = np.pad(audio, (HOP // 2, HOP))
    frames = np.lib.stride_tricks.sliding_window_view(padded, HOP * 2)[::HOP]
    centered = frames - frames.mean(axis=1, keepdims=True)
    windowed = centered * np.hanning(HOP * 2)
    density = np.abs(np.fft.rfft(windowed)) ** 2 + 1e-12
    freq = np.fft.rfftfreq(HOP * 2, 1 / RATE)
    energy = np.sqrt((centered**2).mean(axis=1))
    power = energy.clip(min=1e-7)
    reference_rms = max(1e-7, np.quantile(power, .75))
    autocorr = np.fft.irfft(np.abs(np.fft.rfft(centered, n=HOP * 4)) ** 2)
    return np.column_stack((
        20 * np.log10(power / reference_rms),
        np.mean(np.signbit(centered[:, 1:]) != np.signbit(centered[:, :-1]), axis=1),
        np.max(autocorr[:, 36:241], axis=1) / autocorr[:, 0].clip(min=1e-9),
        np.exp(np.log(density).mean(axis=1)) / density.mean(axis=1),
        *(np.log(density[:, (freq >= low) & (freq < high)].sum(axis=1) / density.sum(axis=1))
          for low, high in zip(BANDS[:-1], BANDS[1:], strict=True)),
    )), energy


def fit_probe(manifest, cache):
    if digest(cache) != manifest["frames_sha256"] or manifest["sample_rate_hz"] != RATE or manifest["label_hop_samples"] != HOP:
        raise ValueError("unexpected ICSI breath-frame source")
    groups = {name: [] for name in ("train", "calibration", "test")}
    talkers = [set(speakers) for speakers in manifest["speaker_splits"].values()]
    if len(set.union(*talkers)) != sum(map(len, talkers)):
        raise ValueError("source speakers overlap across splits")
    with np.load(cache, allow_pickle=False) as archive:
        for row in manifest["rows"]:
            key, split = row["key"], row["split"]
            if row["speaker"] not in manifest["speaker_splits"][split]:
                raise ValueError("breath target changed its source speaker split")
            data, _ = features(archive[f"{key}-pcm"].astype(np.float64) / 32768)
            labels = archive[f"{key}-labels"]
            limit = min(len(data), len(labels))
            keep = (labels[:limit] >= 0) & (np.arange(limit) > 0) & (np.arange(limit) < limit - 1)
            groups[split].append((data[:limit][keep], labels[:limit][keep] == 0))
    datasets = {name: tuple(np.concatenate(chunk) for chunk in zip(*items, strict=True)) for name, items in groups.items()}
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=0))
    model.fit(*datasets["train"])
    x, y = datasets["calibration"]
    negatives = np.sort(model.predict_proba(x)[:, 1][~y])
    # Set the acceptance threshold on the calibration speaker's voiced negatives.
    threshold = float(np.nextafter(negatives[int(.95 * len(negatives))], np.inf))
    results = {}
    for name, (x, y) in datasets.items():
        score = model.predict_proba(x)[:, 1]
        positive = score >= threshold
        results[name] = {"breath_proxy_frames": int(y.sum()), "voiced_frames": int((~y).sum()),
                         "accepted_breath_proxy": int((positive & y).sum()), "accepted_voiced": int((positive & ~y).sum()),
                         "frame_auroc": float(roc_auc_score(y, score))}
    scale, regression = model.steps[0][1], model.steps[1][1]
    return model, {"probability_threshold": threshold, "frame_results": results,
                   "mean": scale.mean_.tolist(), "scale": scale.scale_.tolist(),
                   "weights": regression.coef_[0].tolist(), "bias": float(regression.intercept_[0])}


def review_ranges(path, clip, model, threshold):
    audio, rate = soundfile.read(path, dtype="float64", always_2d=True)
    factor = gcd(rate, RATE)
    signal = resample_poly(audio.mean(axis=1), RATE // factor, rate // factor)
    frame_data, rms = features(signal)
    clock = (np.arange(len(rms)) + .5) * FRAME_S
    confidence = model.predict_proba(frame_data)[:, 1]
    # Include the feature window at both ends in the protected-clock check.
    safe = (clock >= FRAME_S) & (clock + FRAME_S <= clip)
    selected = safe & (confidence >= threshold) & (rms >= 10 ** (-55 / 20))
    intervals = []
    for accepted, run in groupby(range(len(clock)), key=lambda index: selected[index]):
        positions = list(run)
        if accepted and len(positions) >= MIN_RUN_FRAMES:
            first, last = positions[0], positions[-1]
            intervals.append({"start_s": round(first * FRAME_S, 4), "end_s": round((last + 1) * FRAME_S, 4),
                              "frame_minimum_score": float(confidence[positions].min()),
                              "rms_p90": float(np.quantile(rms[positions], .9))})
    return intervals


def evaluate(source, manifest, ctc, whisper, model, threshold, ctc_margin=None):
    decoded = {row["id"]: row for row in whisper["rows"]}
    timed = {row["parent"]: row for row in ctc["rows"]}
    if (len(decoded) != len(manifest["review"]) or len(timed) != len(decoded)
            or decoded.keys() != timed.keys() or len({row["parent"] for row in manifest["review"]}) != len(decoded)):
        raise ValueError("the held-out recognizers require identical, unique source parents")
    rows, counts = [], {name: Counter() for name in ("opening", "unmarked")}
    for row in manifest["review"]:
        parent, label, playback = (row[key] for key in ("parent", "review_stratum", "playback"))
        transcript = words(row["annotation"])
        w, c = decoded[parent], timed[parent]
        audio = source.parent / playback["file"]
        if (digest(audio) != playback["sha256"] or w["input_sha256"] != playback["sha256"]
                or c["hash"] != playback["sha256"] or c["label"] != label
                or words(w["reference"]) != transcript or c["expected_prefix"] != transcript[:2]):
            raise ValueError(f"held-out annotation, audio or decoder identity mismatch for {parent}")
        result = {"parent": parent, "speaker": row["speaker"], "stratum": label,
                  "annotation": row["annotation"], "source_wav": str(audio), "source_sha256": playback["sha256"],
                  "status": "opening_words_unconfirmed", "candidate_intervals": []}
        prefix = transcript[:2]
        first = w["words"][0] if w["words"] else None
        if (len(prefix) == 2 and words(w["transcript"])[:2] == prefix and c["prefix_matches"] and c["timing"]
                and c["timing"]["emission_posterior_mean"] >= MIN_CONFIDENCE and first
                and words(first["word"]) == prefix[:1]):
            first_w, first_c = first["start_s"], c["timing"]["first_word_emission_s"]
            result.update(whisper_start_s=first_w, ctc_emission_s=first_c)
            if abs(first_w - first_c) <= MAX_CLOCK_DISAGREEMENT_S:
                end = min(first_w, first_c) - WORD_MARGIN_S
                result["clock_basis"] = "recognizer_agreement"
            elif ctc_margin is not None:
                end = first_c - ctc_margin
                result["clock_basis"] = "icsi_ctc_delay_review"
            else:
                end = None
                result["status"] = "opening_clocks_disagree"
            if end is not None:
                result["protected_from_s"] = max(0, end)
                result["status"] = "pre_word_window_too_short"
                if end >= FRAME_S * (MIN_RUN_FRAMES + 3):
                    result["candidate_intervals"] = review_ranges(audio, end, model, threshold)
                    result["status"] = "candidate_for_listening" if result["candidate_intervals"] else "no_acoustic_candidate"
        counts[label][result["status"]] += 1
        rows.append(result)
    return {"counts": counts, "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("icsi", "expresso", "ctc", "whisper", "catalog"):
        parser.add_argument(f"--{name}", nargs=2, required=True, metavar=("PATH", "SHA256"))
    parser.add_argument("--clock-errors", nargs=2, metavar=("PATH", "SHA256"),
                        help="Also offer CTC-based review ranges using measured ICSI timing errors")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    inputs = {name: (Path(getattr(args, name)[0]), getattr(args, name)[1])
              for name in ("icsi", "expresso", "ctc", "whisper", "catalog")}
    if args.clock_errors:
        inputs["clock_errors"] = (Path(args.clock_errors[0]), args.clock_errors[1])
    loaded = {name: read_pinned(*item) for name, item in inputs.items()}
    if loaded["ctc"]["input_sha256"] != inputs["expresso"][1] or loaded["whisper"]["catalog_sha256"] != inputs["catalog"][1]:
        raise ValueError("the recognizers must cover the pinned held-out audio")
    model, fit = fit_probe(loaded["icsi"], inputs["icsi"][0].with_name("frames.npz"))
    margin = None
    if args.clock_errors:
        clock = loaded["clock_errors"]
        if clock["aligner_sha256"] != loaded["ctc"]["aligner_sha256"]:
            raise ValueError("CTC clock errors require the recognizer used on Expresso")
        late_error = clock["results"]["ctc"]["max_late_error_s"]
        if not np.isfinite(late_error):
            raise ValueError("CTC timing calibration requires a measured error")
        margin = WORD_MARGIN_S + max(0., late_error)
    write_json(args.out, {
        "scope": "Human breath proxy fit on ICSI. Expresso ranges are suggestions for independent review, with a protected lexical suffix. Unmarked clips may contain breaths.",
        "input_sha256": {name: source[1] for name, source in inputs.items()}, "fit": fit, "ctc_review_margin_s": margin,
        **evaluate(inputs["expresso"][0], loaded["expresso"], loaded["ctc"], loaded["whisper"], model,
                   fit["probability_threshold"], margin),
    })
