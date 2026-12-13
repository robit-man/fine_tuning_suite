"""Fit a causal laughter readout and compare it with the frozen isolated-event classifier."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile
from audit_opening_breath import digest, read_pinned, write_json
from fit_point_cue_detector import features
from joblib import load
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def trailing_features(signal, rate, ticks, spec):
    window = round(rate * spec["window_s"])
    local = np.stack([features(signal[end - window : end], rate)[0][0] for end in ticks])
    if (activity := spec.get("activity_controls")) is None:
        return local

    reference_samples = round(rate * activity["reference_s"])
    energy = np.r_[0.0, np.cumsum(np.square(signal, dtype=np.float64))]
    window_start = ticks - window
    reference_start = np.maximum(0, window_start - reference_samples)
    window_power = (energy[ticks] - energy[window_start]) / window
    reference_power = (energy[window_start] - energy[reference_start]) / np.maximum(1, window_start - reference_start)
    reference_power = np.where(window_start > 0, reference_power, window_power)
    levels = 10 * np.log10(np.maximum(window_power, 1e-14))
    relative = levels - 10 * np.log10(np.maximum(reference_power, 1e-14))
    return np.column_stack((local, levels, relative))


def recordings(fold, plan, audio, clips, spec):
    for source in plan["rows"]:
        if source["split"] != fold:
            continue
        item = audio[source["id"]]
        path = clips / item["wav"]
        if item["status"] != "success" or digest(path) != item["sha256"]:
            raise ValueError(f"Missing original PCM for {source['id']}")
        pcm, rate = soundfile.read(path, dtype="float32", always_2d=True)
        if rate != item["sample_rate_hz"] or len(pcm) != item["source_samples"][1] - item["source_samples"][0]:
            raise ValueError(f"Publisher sample clock changed for {source['id']}")
        offset = item["source_samples"][0] / rate
        window, hop = (round(rate * spec[key]) for key in ("window_s", "hop_s"))
        signal = pcm.mean(axis=1)
        ticks = np.arange(window, len(signal) + 1, hop)
        local = trailing_features(signal, rate, ticks, spec)
        quiet = None
        silence = spec.get("activity_controls", {}).get("digital_silence_s", 0)
        if fold in ("train", "validation") and silence:
            appended = np.pad(signal, (0, round(rate * silence)))
            # Exclude transition windows that still contain the original event.
            quiet_ticks = np.arange(len(signal) + window, len(appended) + 1, hop)
            quiet = trailing_features(appended, rate, quiet_ticks, spec)
        event = source["event_interval_s"]
        yield {"id": source["id"], "label": source["label"],
               "word_end": source["speech"][-1]["interval_s"][1] - offset,
               "event": (event[0] - offset, event[1] - offset) if event else None,
               "times": ticks / rate, "features": local, "signal": signal, "rate": rate, "quiet": quiet}


def detection(row, times, probabilities, threshold, grace):
    # The human annotation supplies the last-word boundary for this diagnostic.
    decisions = times[(times >= row["word_end"]) & (probabilities >= threshold)]
    event = row["event"]
    if event is None:
        return {"false_alarm": bool(len(decisions)), "earliest_s": float(decisions[0]) if len(decisions) else None}
    hits = decisions[(decisions >= event[0]) & (decisions <= event[1] + grace)]
    return {"hit": bool(len(hits)), "premature": bool(np.any(decisions < event[0])),
            "first_hit_delay_s": float(hits[0] - event[0]) if len(hits) else None}


def run(args):
    spec = read_pinned(args.registration, args.registration_sha256)
    if activity := spec.get("activity_controls"):
        silence = activity["digital_silence_s"]
        if activity["reference_s"] <= 0 or (silence != 0 and silence < spec["window_s"]):
            raise ValueError("Silence controls must fill a causal analysis window")
    plan = read_pinned(args.plan, spec["plan_sha256"])
    receipts = read_pinned(args.capture, spec["capture_sha256"])
    if receipts["plan_sha256"] != spec["plan_sha256"]:
        raise ValueError("The waveform manifest must bind the same plan")
    audio = {row["id"]: row for row in receipts["attempts"]}
    if audio.keys() != {row["id"] for row in plan["rows"]}:
        raise ValueError("The waveform manifest must cover every registered reading")
    if {row["label"] for row in plan["rows"]} != {"laughter", "plain"}:
        raise ValueError("The laughter comparison requires marked laughter and matched plain speech")

    values, labels = [], []
    training_silence = 0
    for row in recordings("train", plan, audio, args.capture.parent, spec):
        times, event = row["times"], row["event"]
        if event is None:
            yes = np.zeros_like(times, dtype=bool)
            no = np.ones_like(times, dtype=bool)
        else:
            onset, offset = event
            overlap = np.minimum(times, offset) - np.maximum(times - spec["window_s"], onset)
            minimum = min(spec["train_positive_overlap_s"], spec["train_positive_fraction_of_short_event"] * (offset - onset))
            yes = (times <= offset) & (overlap >= minimum)
            no = overlap <= 0
        values.extend(row["features"][yes | no])
        labels.extend(yes[yes | no])
        if row["quiet"] is not None:
            values.extend(row["quiet"])
            labels.extend([False] * len(row["quiet"]))
            training_silence += len(row["quiet"])
    fit = make_pipeline(StandardScaler(), LogisticRegression(C=.1, class_weight="balanced", max_iter=200))
    fit.fit(values, labels)
    print("1/3 Fit the acoustic readout on training speakers", flush=True)

    negatives = []
    validation_silence = 0
    for row in recordings("validation", plan, audio, args.capture.parent, spec):
        good = row["times"] >= row["word_end"]
        if row["event"] is not None:
            good &= row["times"] < row["event"][0]
        negatives.extend(fit.predict_proba(row["features"])[:, 1][good])
        if row["quiet"] is not None:
            negatives.extend(fit.predict_proba(row["quiet"])[:, 1])
            validation_silence += len(row["quiet"])
    threshold = float(np.nextafter(max(negatives), np.inf))
    scaler = fit.named_steps["standardscaler"]
    classifier = fit.named_steps["logisticregression"]
    args.out.mkdir(mode=0o700)
    checkpoint = args.out / "terminal-laugh-readout.npz"
    np.savez(checkpoint, mean=scaler.mean_, scale=scaler.scale_, coef=classifier.coef_,
             bias=classifier.intercept_, threshold=threshold)
    print("2/3 Seal the checkpoint and validation threshold", flush=True)

    stock = Path(spec["baseline_directory"])
    model_spec = read_pinned(stock / "summary.json", spec["baseline_sha256"])
    path = stock / "classifier.joblib"
    if digest(path) != model_spec["classifier_sha256"]:
        raise ValueError("Earlier isolated classifier changed")
    isolated = load(path)
    column = list(isolated.classes_).index("laughter")
    results = []
    for row in recordings("heldout", plan, audio, args.capture.parent, spec):
        old_features, spans, _ = features(row["signal"], row["rate"])
        results.append({"id": row["id"], "label": row["label"], "event": row["event"], "word_end": row["word_end"],
                        "isolated": detection(row, np.asarray(spans)[:, 1], isolated.predict_proba(old_features)[:, column],
                                              model_spec["cutoffs"]["laughter"], spec["hit_grace_s"]),
                        "contextual": detection(row, row["times"], fit.predict_proba(row["features"])[:, 1],
                                                threshold, spec["hit_grace_s"])})
    metrics = {arm: {key: sum(row[arm].get(key, False) for row in results) for key in ("hit", "false_alarm", "premature")}
               for arm in ("isolated", "contextual")}
    counts = {fold: dict(Counter(r["label"] for r in plan["rows"] if r["split"] == fold))
              for fold in ("train", "validation", "heldout")}
    write_json(args.out / "terminal-laugh-fit.json", {"registration_sha256": args.registration_sha256,
               "checkpoint_sha256": digest(checkpoint), "counts": counts, "training_frames": dict(Counter(map(int, labels))),
               "validation_negatives": len(negatives), "threshold": threshold, "metrics": metrics, "rows": results,
               "activity_controls": spec.get("activity_controls"),
               "training_silence_frames": training_silence, "validation_silence_frames": validation_silence})
    print("3/3 Complete the independently held human speech comparison", flush=True)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("registration", "plan", "capture", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--registration-sha256", required=True)
    run(parser.parse_args())
