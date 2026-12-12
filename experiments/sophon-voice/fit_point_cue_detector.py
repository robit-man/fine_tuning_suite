"""Fit an acoustic laugh and sigh detector on isolated human events and read speech."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from math import floor, gcd
from pathlib import Path
from tarfile import open as open_tar

import numpy as np
from scipy.signal import resample_poly
import soundfile

from audit_opening_breath import digest, read_pinned, write_json
from training_suite.observatory.client import report


CUES = ("laughter", "sigh")
ISOLATED_CLASSES = (*CUES, "cough", "sneeze", "sniff", "throat clearing")
FOLDS = ("fit", "calibration", "check")
CAP = dict(zip(FOLDS, (600, 120, 120)))
RATE = 16_000
FRAME = 400
HOP = 160
WINDOW = 64
STRIDE = 24
BANDS_HZ = [0, 120, 220, 350, 500, 720, 1020, 1450, 2050, 2900, 4100, 5800, RATE / 2 + 1]
FREQUENCY = np.fft.rfftfreq(FRAME, 1 / RATE)
BAND_MASKS = np.column_stack([(FREQUENCY >= lo) & (FREQUENCY < hi) for lo, hi in zip(BANDS_HZ, BANDS_HZ[1:])])
TAPER = np.hanning(FRAME)
STAGE = "expression-point-cue-detector"
FALSE_ALARM_TARGET = .05


def order_key(item):
    return sha256(f"point-cue-20261212/{item}".encode()).digest()


def register(args):
    isolated = read_pinned(args.isolated, args.isolated_sha256)
    members = Path(isolated["index"])
    listing = args.isolated.parent / "inputs.jsonl"
    if digest(members) != isolated["index_sha256"] or digest(listing) != isolated["inputs_sha256"]:
        raise ValueError("The source event inventory changed")
    groups = defaultdict(set)
    for line in listing.read_text().splitlines():
        row = json.loads(line)
        groups[row["diagnostic_split"]].add(row["speaker_group"])
    if groups["training"] & groups["development"]:
        raise ValueError("The registered isolated development speakers overlap training")
    events = defaultdict(list)
    for line in members.read_text().splitlines():
        row = json.loads(line)
        speaker = row["speaker_group"]
        if speaker not in groups["training"] | groups["development"] or row["category"] not in ISOLATED_CLASSES:
            raise ValueError("Unexpected isolated contributor or cue class")
        fold = "fit" if speaker in groups["training"] else (
            "calibration" if order_key(speaker)[0] < 128 else "check")
        events[fold, row["category"]].append({**row, "id": row["source_file"], "speaker": speaker,
                                              "fold": fold, "label": row["category"], "domain": "isolated"})
    rows = []
    for fold in FOLDS:
        for category in ISOLATED_CLASSES:
            candidates = events[fold, category]
            if len(candidates) < CAP[fold]:
                raise ValueError(f"Insufficient {fold} {category} events")
            rows.extend(sorted(candidates, key=lambda row: order_key(row["id"]))[:CAP[fold]])

    speech = read_pinned(args.speech, args.speech_sha256)["samples"]
    development = sorted({row["speaker_id"] for row in speech if row["split"] == "dev"}, key=order_key)
    calibration = set(development[:len(development) // 2])
    for row in speech:
        speaker = row["speaker_id"]
        if row["split"] not in ("train", "dev") or row["transform"] != "preserve-24khz":
            raise ValueError("Ordinary speech must be a registered original train or development WAV")
        fold = "fit" if row["split"] == "train" else "calibration" if speaker in calibration else "check"
        rows.append({"id": row["id"], "speaker": speaker, "domain": "read speech", "label": "speech",
                     "fold": fold, **row["audio"]})
    speakers = {fold: {row["speaker"] for row in rows if row["fold"] == fold} for fold in FOLDS}
    if any(not speakers[fold] or any(speakers[fold] & speakers[other] for other in FOLDS if other != fold) for fold in FOLDS):
        raise ValueError("Every detector fold must have distinct speakers")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("The detector manifest contains duplicate recording identities")
    write_json(args.out, {"scope": "Exploratory cue classification, with speaker-disjoint calibration and check sets",
                          "isolated_sha256": args.isolated_sha256, "source_inventory": isolated["snapshot"],
                          "source_inventory_sha256": isolated["snapshot_sha256"],
                          "speech_sha256": args.speech_sha256, "speech_root": str(args.speech.parent.resolve()),
                          "rows": rows})


def features(signal, rate):
    """Summarize 640 ms windows without using whole-clip duration or absolute gain."""
    if rate != RATE:
        common = gcd(rate, RATE)
        signal = resample_poly(signal, RATE // common, rate // common)
    signal = signal.astype(np.float32, copy=False)
    original_samples = len(signal)
    if original_samples < FRAME:
        raise ValueError("Waveform is shorter than one analysis frame")
    samples = np.lib.stride_tricks.sliding_window_view(signal, FRAME)[::HOP]
    rms = np.sqrt(np.mean(samples ** 2, axis=1))
    spectrum = np.abs(np.fft.rfft(samples * TAPER, axis=1)) ** 2
    power = spectrum @ BAND_MASKS
    bands = np.log10((power + 1e-7) / (power.sum(axis=1, keepdims=True) + 1e-7 * len(BANDS_HZ)))
    crossing = np.mean(np.signbit(samples[:, :-1]) != np.signbit(samples[:, 1:]), axis=1)
    loudness = np.maximum(np.log10(np.maximum(rms, 1e-7) / max(rms.max(), 1e-7)), -5.)
    frame_features = np.column_stack((loudness, crossing, bands))
    starts = range(0, max(1, len(samples) - WINDOW + 1), STRIDE)
    starts = sorted({*starts, max(0, len(samples) - WINDOW)})
    summaries, spans, peak = [], [], []
    for start in starts:
        stop = min(start + WINDOW, len(samples))
        part = frame_features[start:stop]
        variation = np.abs(np.diff(part, axis=0)).mean(axis=0) if len(part) > 1 else np.zeros(part.shape[1])
        summaries.append(np.concatenate((part.mean(axis=0), part.std(axis=0), variation,
                                         np.quantile(part, [.15, .85], axis=0).ravel())))
        spans.append((start * HOP / RATE, min(original_samples, (stop - 1) * HOP + FRAME) / RATE))
        peak.append(float(np.quantile(rms[start:stop], .70)))
    return np.asarray(summaries, dtype=np.float32), spans, np.asarray(peak, dtype=np.float32)


def extract(args):
    manifest = read_pinned(args.manifest, args.manifest_sha256)
    inventory = Path(manifest["source_inventory"])
    files = read_pinned(inventory, manifest["source_inventory_sha256"])["files"]
    shards = {"vocalsound/" + row["path"]: row for row in files if row["path"].endswith(".tar")}
    groups = defaultdict(list)
    for row in manifest["rows"]:
        groups[row.get("shard")].append(row)
    total = len(manifest["rows"])
    args.out.mkdir(mode=0o700)
    scope = {"curriculum": "phosphor-voice", "stage": STAGE, "kind": "dataset",
             "title": "Extract speaker-disjoint cue detector features", "total": total, "unit": "clips",
             "resources": ["cpu", f"path:{args.out}"]}
    workflow = "phosphor-voice-point-cue-detector-features"
    values, summary, excluded = [], [], []
    cursor = 0
    report(workflow, **scope, status="running", done=0, log="Verifying all isolated shards and original human speech WAVs.")

    def save(row, stream):
        nonlocal cursor
        try:
            signal, rate = soundfile.read(stream, dtype="float32", always_2d=True)
            feat, _, peak = features(signal.mean(axis=1), rate)
        except (soundfile.LibsndfileError, ValueError) as exc:
            excluded.append({"id": row["id"], "fold": row["fold"], "label": row["label"], "error": str(exc)})
            return
        summary.append({"id": row["id"], "start": cursor, "end": cursor + len(feat),
                        "salient_window": int(np.argmax(peak)), "quiet_window": int(np.argmin(peak))})
        values.append(feat)
        cursor += len(feat)

    try:
        for shard in sorted(key for key in groups if key is not None):
            path = inventory.parent / shard
            spec = shards[shard]
            if path.stat().st_size != spec["size"] or digest(path) != spec["sha256"]:
                raise ValueError(f"Source shard changed: {shard}")
            with open_tar(path, "r:") as archive:
                for row in groups[shard]:
                    with archive.extractfile(row["audio"]) as member:
                        save(row, BytesIO(member.read()))
            report(workflow, **scope, status="running", done=len(summary) + len(excluded),
                   log=f"Verified and measured {shard}.")
        for row in groups[None]:
            path = Path(manifest["speech_root"]) / row["path"]
            if digest(path) != row["sha256"]:
                raise ValueError(f"Speech control changed: {row['id']}")
            save(row, path)
        arrays = args.out / "windows.npz"
        np.savez_compressed(arrays, windows=np.concatenate(values))
        write_json(args.out / "index.json", {"manifest_sha256": args.manifest_sha256, "windows_sha256": digest(arrays),
                                             "scored": summary, "excluded": excluded})
    except Exception as exc:
        report(workflow, **scope, status="failed", done=len(summary) + len(excluded), log=str(exc))
        raise
    report(workflow, **scope, status="done", done=total, passed=len(summary), failed=len(excluded),
           log=f"Saved waveform features for {len(summary)} of {total} registered detector clips.")


def alarm_cutoff(probabilities, target=FALSE_ALARM_TARGET):
    """Choose the least restrictive empirical cutoff that stays within the false-alarm budget."""
    ordered = np.sort(probabilities)
    if not len(ordered) or not 0 <= target < 1 or not np.isfinite(ordered).all():
        raise ValueError("The cutoff requires finite negative probabilities and a valid rate")
    tied = ordered[-1 - floor(target * len(ordered))]
    return float(np.nextafter(tied, np.inf))


def fit(args):
    from importlib.metadata import version
    from joblib import dump
    from sklearn.ensemble import ExtraTreesClassifier

    manifest = read_pinned(args.manifest, args.manifest_sha256)
    index = read_pinned(args.features / "index.json", args.features_sha256)
    array_path = args.features / "windows.npz"
    if index["manifest_sha256"] != args.manifest_sha256 or digest(array_path) != index["windows_sha256"]:
        raise ValueError("Feature extraction and its detector registration must match")
    with np.load(array_path, allow_pickle=False) as payload:
        values = payload["windows"]
    info = {row["id"]: row for row in manifest["rows"]}
    extracted = index["scored"]
    identities = [row["id"] for row in extracted + index["excluded"]]
    if len(identities) != len(info) or set(identities) != set(info):
        raise ValueError("Feature receipt must include every registered clip exactly once")
    fit_x, fit_y = [], []
    last_end = 0
    for row in extracted:
        item = info[row["id"]]
        start, end = row["start"], row["end"]
        if start != last_end or not start < end <= len(values):
            raise ValueError("Feature ranges must cover the original array in order")
        last_end = end
        if item["fold"] != "fit":
            continue
        windows = {row["salient_window"]}
        if item["label"] == "speech":
            windows.add(row["quiet_window"])
        for offset in sorted(windows):
            if not 0 <= offset < end - start:
                raise ValueError("Training window is outside its original recording")
            fit_x.append(values[start + offset])
            fit_y.append(item["label"])
    if last_end != len(values) or set(fit_y) != set((*ISOLATED_CLASSES, "speech")):
        raise ValueError("The pinned feature array or fitting class coverage is incomplete")

    args.out.mkdir(mode=0o700)
    scope = {"curriculum": "phosphor-voice", "stage": STAGE, "kind": "train", "unit": "phases", "total": 3,
             "title": "Fit and independently measure laugh and sigh recognition", "resources": ["cpu", f"path:{args.out}"]}
    workflow = "phosphor-voice-point-cue-detector-fit"
    report(workflow, **scope, status="running", done=0, log=f"Fitting trees on {len(fit_x)} original waveform windows.")
    try:
        model = ExtraTreesClassifier(n_estimators=160, max_depth=18, min_samples_leaf=3, n_jobs=2,
                                     class_weight="balanced", random_state=20261212)
        model.fit(fit_x, fit_y)
        report(workflow, **scope, status="running", done=1, log="Model fit complete. Calibrating from speaker-disjoint clips.")
        class_indices = [list(model.classes_).index(cue) for cue in CUES]
        observations = []
        for row in extracted:
            item = info[row["id"]]
            if item["fold"] == "fit":
                continue
            predictions = model.predict_proba(values[row["start"]:row["end"]])[:, class_indices].max(axis=0)
            observations.append({"id": row["id"], "scores": dict(zip(CUES, predictions.tolist()))})
        domains = ("isolated", "read speech")
        cutoffs = {cue: max(alarm_cutoff([row["scores"][cue] for row in observations
                                         if info[row["id"]]["fold"] == "calibration"
                                         and info[row["id"]]["domain"] == domain and info[row["id"]]["label"] != cue])
                            for domain in domains) for cue in CUES}
        report(workflow, **scope, status="running", done=2, log="Cutoffs frozen. Scoring the independent speakers.")
        totals = Counter((row["fold"], row["label"]) for row in info.values())
        decisions = Counter()
        for row in observations:
            item = info[row["id"]]
            row["alarms"] = {cue: row["scores"][cue] >= cutoffs[cue] for cue in CUES}
            for cue in CUES:
                decisions[item["fold"], item["label"], cue, "scored"] += 1
                decisions[item["fold"], item["label"], cue, "triggered"] += row["alarms"][cue]
        counts = [{"fold": fold, "label": label, "cue": cue, "registered": total,
                   "scored": decisions[fold, label, cue, "scored"],
                   "triggered": decisions[fold, label, cue, "triggered"]}
                  for (fold, label), total in sorted(totals.items()) if fold != "fit" for cue in CUES]
        model_path = args.out / "classifier.joblib"
        dump(model, model_path)
        write_json(args.out / "summary.json", {
            "scope": "Weak isolated-clip classes and ordinary read speech. Classifier windows provide triage for listening.",
            "manifest_sha256": args.manifest_sha256, "features_sha256": args.features_sha256,
            "classifier_sha256": digest(model_path), "scikit_learn": version("scikit-learn"),
            "false_alarm_target": FALSE_ALARM_TARGET, "cutoffs": cutoffs, "fitted_windows": len(fit_x),
            "counts": counts, "observations": observations, "excluded": index["excluded"],
        })
    except Exception as exc:
        report(workflow, **scope, status="failed", log=str(exc))
        raise
    report(workflow, **scope, status="done", done=3,
           log="Model, frozen alarm cutoffs, and independent per-class counts are sealed.")


def transfer(args):
    from joblib import load

    fitted = read_pinned(args.model / "summary.json", args.model_sha256)
    classifier = args.model / "classifier.joblib"
    if digest(classifier) != fitted["classifier_sha256"]:
        raise ValueError("The cue classifier differs from the sealed fit")
    model = load(classifier)
    clocks = read_pinned(args.context, args.context_sha256)
    panel = read_pinned(args.context_panel, clocks["registration_sha256"])["review"]
    originals = {row["parent"]: row for row in panel}
    native = read_pinned(args.native, args.native_sha256)
    captures = {row["id"]: row for row in native["rows"]}
    pairs = [row for row in native["rows"] if row["arm"] == "cue"]
    total = len(pairs) + len(clocks["rows"])
    scope = {"curriculum": "phosphor-voice", "stage": STAGE, "kind": "eval", "unit": "cues", "total": total,
             "title": "Apply frozen cue detection to contextual human and matched Talker speech", "resources": ["cpu"]}
    workflow = "phosphor-voice-point-cue-detector-transfer"
    report(workflow, **scope, status="running", done=0, log="Checking frozen cue scores on contextual and native PCM.")

    predictions = {}

    def measure(path, pin, cue, gap=None):
        if path not in predictions:
            if digest(path) != pin:
                raise ValueError(f"Transfer audio changed: {path.name}")
            signal, rate = soundfile.read(path, always_2d=True, dtype="float32")
            acoustic, intervals, _ = features(signal.mean(axis=1), rate)
            predictions[path] = (pin, np.asarray(intervals), model.predict_proba(acoustic))
        expected, intervals, probabilities = predictions[path]
        if expected != pin:
            raise ValueError("One transfer source has conflicting digests")
        if gap is not None:
            overlap = np.minimum(intervals[:, 1], gap[1]) - np.maximum(intervals[:, 0], gap[0])
            positions = np.flatnonzero(overlap >= .5 * np.diff(intervals, axis=1).ravel())
        else:
            positions = np.arange(len(intervals))
        if not len(positions):
            return None
        scores = probabilities[:, list(model.classes_).index(cue)]
        best = positions[int(np.argmax(scores[positions]))]
        score = float(scores[best])
        return {"score": score, "triggered": score >= fitted["cutoffs"][cue], "window_s": intervals[best].tolist()}

    try:
        results = []
        for row in clocks["rows"]:
            source = originals[row["recording"]]
            audio = source["playback"]
            if audio["sha256"] != row["audio_sha256"]:
                raise ValueError("Contextual audio differs from the independent word-clock receipt")
            cue, gap = row["cue"], row["word_protected_gap_s"]
            detected = (measure(args.context_panel.parent / audio["file"], audio["sha256"], cue, gap)
                        if gap is not None else None)
            results.append({"id": row["recording"], "fold": row["fold"], "cue": cue, "gap_s": gap,
                            "speaker": source["speaker"], "proposal_status": row["status"], "detector": detected})
        report(workflow, **scope, status="running", done=len(results),
               log="Scored contextual candidates with enough overlap inside the protected word interval.")
        native_results = []
        for take in pairs:
            plain = captures[f"{take['case']}-plain"]
            cue = take["cue"]
            native_results.append({"id": take["id"], "cue": cue, **{
                name: measure(args.native.parent / row["path"], row["sha256"], cue) if row["status"] == "captured" else None
                for name, row in (("marked", take), ("plain", plain))
            }})
        write_json(args.out, {"scope": "Native whole-clip and human word-guarded cue proposals using frozen thresholds.",
                              "model_sha256": args.model_sha256, "native_sha256": args.native_sha256,
                              "context_sha256": args.context_sha256, "human": results, "native": native_results})
    except Exception as exc:
        report(workflow, **scope, status="failed", log=str(exc))
        raise
    report(workflow, **scope, status="done", done=total,
           log="Complete contextual and matched native transfer receipts. A triggered window is a listening proposal.")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(required=True)
    for name, handler, inputs in (("register", register, ("isolated", "speech")),
                                  ("extract", extract, ("manifest",)),
                                  ("fit", fit, ("manifest", "features")),
                                  ("transfer", transfer, ("model", "context", "native"))):
        command = commands.add_parser(name)
        command.add_argument("--out", required=True, type=Path)
        for field in inputs:
            command.add_argument(f"--{field}", required=True, type=Path)
            command.add_argument(f"--{field}-sha256", required=True)
        if name == "transfer":
            command.add_argument("--context-panel", required=True, type=Path)
        command.set_defaults(run=handler)
    arguments = cli.parse_args()
    arguments.run(arguments)
