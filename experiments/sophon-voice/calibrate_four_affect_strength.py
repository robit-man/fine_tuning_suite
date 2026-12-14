"""Calibrate each learned affect direction using fitting-only rendered audio."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import os
from pathlib import Path

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from calibrate_native_delivery_strength import capture_index, ordered_steps
from score_native_delivery import measure, paired_change


ARMS = ("stock", "0", "25", "50", "75", "100", "125", "150", "175", "200")
STANDARD = ("0", "50", "100", "150")


def load(path):
    return read_pinned(path, digest(path))


def reference(path):
    return {"path": str(path), "sha256": digest(path)}


def prepare(out, fit, source, hold, audit):
    optimizer_file = fit / "registration.json"
    fit_file = fit / "fit/summary.json"
    weights = fit / "fit/conditions.safetensors"
    source_file = source / "registration.json"
    contrast_file = source / "four-affect-targets.json"
    audio_file = source / "audio.json"
    optimizer, fitted, inventory, contrast, audio, held = (load(path) for path in
        (optimizer_file, fit_file, source_file, contrast_file, audio_file, hold))
    if (fitted["registration_sha256"] != digest(optimizer_file) or fitted["audit_sha256"] != digest(audit)
            or fitted["best"]["condition_sha256"] != digest(weights) or contrast["registration_sha256"] != digest(source_file)
            or contrast["capture_sha256"] != digest(audio_file) or set(fitted["styles"]) != set(held["styles"])):
        raise ValueError("Calibration must use the sealed optimizer, matched source and native condition")
    train = [optimizer["links"][identity] for identity in optimizer["groups"]["train"] if identity.startswith("esd4-")]
    readers = {row["speaker_id"] for row in train}
    reserved = [row for rows in held["cohorts"].values() for row in rows]
    reserved_scripts = {row["script_sha256"] for row in reserved}
    reserved_readers = {row["speaker"] for row in reserved}
    if len(readers) != 4 or readers & reserved_readers or any(row["text_sha256"] in reserved_scripts for row in train):
        raise ValueError("Calibration requires four fitting readers and no reserved readers or scripts")
    admitted = {(row["case"], row["direction"]): row for row in contrast["rows"] if row["admitted_twin_clock"]}
    cases = {row["id"]: row for row in inventory["cases"]}
    audio_index = {(row["case"], row["style"]): row for row in audio["audio"]}
    panels = {}
    for style in fitted["styles"]:
        registered, panel = {}, []
        for reader in sorted(readers):
            candidates = [row for row in train if (row["speaker_id"], row["style"]) == (reader, style)]
            candidates.sort(key=lambda row: sha256(f"phosphor-affect-strength-20261213/{row['text_sha256']}".encode()).digest())
            if len(candidates) < 2:
                raise ValueError(f"Insufficient independent training scripts for {reader}/{style}")
            for item in candidates[:2]:
                identity = item["native_reference"]
                original = cases[identity]
                paired = admitted[identity, style]
                if (original["script_sha256"] != item["text_sha256"] or paired["reader"] != reader
                        or paired["script_sha256"] != item["text_sha256"]):
                    raise ValueError("An optimizer anchor changed its recorded actor or script")
                takes = {}
                for label, direction in (("neutral", "neutral"), ("directed", style)):
                    row = audio_index[identity, direction]
                    path = source / row["file"]
                    if row["speaker"] != reader or row["script_sha256"] != item["text_sha256"] or digest(path) != row["sha256"]:
                        raise ValueError("Calibration human reference provenance mismatch")
                    takes[label] = {"path": str(path), "sha256": row["sha256"]}
                panel.append([identity, "en", original["text"]])
                registered[identity] = {"text_sha256": item["text_sha256"], "fold": reader, **takes}
        panel_path = out / f"{style}.json"
        write_json(panel_path, panel)
        panels[style] = {"panel": reference(panel_path), "cases": registered}
    by_reader = {reader: [row["contrast"] for row in admitted.values() if row["reader"] == reader
                          and row["script_sha256"] not in reserved_scripts] for reader in sorted(readers)}
    write_json(out / "registration.json", {"scope": "Fitting-only graded waveform calibration with held-reader folds",
              "seed": held["seed"], "arms": ARMS, "baseline": STANDARD, "panels": panels,
              "minimum_ordered_fraction": held["minimum_adjacent_strength_order"],
              "max_word_error_increase_pp": held["max_word_error_increase_pp"], "feature_names": contrast["features"],
              "acoustic_scale_inputs_by_reader": by_reader,
              "sources": {"fit": reference(fit_file), "conditions": reference(weights), "native_audit": reference(audit),
                          "optimizer": reference(optimizer_file), "fitting_contrasts": reference(contrast_file), "hold": reference(hold)}})


def fractions(directions, generated, scale):
    guide, keep = paired_change(*directions, scale)
    shifts = {}
    for arm, observed in generated.items():
        change, use = paired_change(generated["stock"], observed, scale)
        keep &= use
        shifts[arm] = change
    guide = guide[keep]
    length = float(guide @ guide)
    return {arm: {"target_fraction": float(delta[keep] @ guide / length) if length else None}
            for arm, delta in shifts.items()}


def choose(rows, candidates):
    def rank(schedule):
        return (sum(ordered_steps(row, schedule) for row in rows),
                -sum(abs(int(actual)-int(default)) for actual, default in zip(schedule, STANDARD, strict=True)))

    return max(candidates, key=rank)


def fold_calibration(registration, rows, measured):
    by_reader = registration["acoustic_scale_inputs_by_reader"]
    candidates = [("0", *grades) for grades in combinations(ARMS[2:], 3)]
    output = {}
    for style in registration["panels"]:
        selected = [row for row in rows if row["style"] == style]
        folds = []
        for held in (None, *by_reader):
            train = [vector for reader, vectors in by_reader.items() if reader != held for vector in vectors]
            scale = np.quantile(np.abs(train), .75, axis=0)
            scale[-1] = 0
            scored = []
            for row in selected:
                key = row["style"], row["id"]
                human, candidate = measured[key]
                scored.append({"case": row["id"], "script": row["script"], "reader": row["fold"],
                               "arms": fractions(human, candidate, scale)})
            schedule = choose([row for row in scored if row["reader"] != held], candidates)
            if held is None:
                proposal = schedule
                continue
            check = [row for row in scored if row["reader"] == held]
            if len(check) != 2:
                raise ValueError("Each held-reader fold needs its two registered cases")
            folds.append({"reader": held, "schedule": schedule, "cases": check, "adjacent": 3 * len(check),
                          "ordered": sum(ordered_steps(row, schedule) for row in check),
                          "original_ordered": sum(ordered_steps(row, STANDARD) for row in check)})
        output[style] = {"folds": folds, "proposed_schedule": proposal,
                         **{key: sum(fold[key] for fold in folds) for key in ("adjacent", "ordered", "original_ordered")}}
    return output


def score(out, capture, pin, voice):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Affect calibration uses CPU waveform analysis")
    plan = read_pinned(out / "registration.json", pin)
    rows, settings, captures = capture_index(plan, capture, plan["sources"], voice)
    files = {}
    for row in rows:
        for key in ("neutral", "directed"):
            item = row[key]
            files[Path(item["path"])] = item["sha256"]
        for item in row["arms"].values():
            files[item["waveform"]] = item["waveform_sha256"]
        if row["arms"]["stock"]["waveform_sha256"] != row["arms"]["0"]["waveform_sha256"]:
            raise ValueError("A new calibration zero-strength waveform differs from the original")
    with ProcessPoolExecutor(max_workers=4) as pool:
        features = {}
        for index, (path, result) in enumerate(zip(files, pool.map(measure, files.items()), strict=True), 1):
            features[path] = result
            print(f"measure {index}/{len(files)} {path.name}", flush=True)
    measured = {(row["style"], row["id"]): ([features[Path(row[label]["path"])] for label in ("neutral", "directed")],
                {arm: features[item["waveform"]] for arm, item in row["arms"].items()}) for row in rows}
    styles = fold_calibration(plan, rows, measured)
    threshold = plan["minimum_ordered_fraction"]
    admitted = (all(item["ordered"] >= threshold * item["adjacent"] for item in styles.values())
                and sum(item["ordered"] for item in styles.values()) > sum(item["original_ordered"] for item in styles.values()))
    write_json(out / "calibration.json", {"scope": "Fitting-only acoustic calibration. Word-retention admission is separate.",
               "registration_sha256": pin, "captures": captures, "native_settings": settings, "by_style": styles,
               "training_acoustic_gate_passed": admitted})


def preflight():
    import librosa
    from probe_perceived_strength import features

    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Affect calibration uses CPU waveform analysis")
    print(f"Native acoustic preflight loaded {features.__module__} and {librosa.pyin.__name__} with librosa {librosa.__version__}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("prepare", "score", "preflight"))
    for field in ("out", "fit", "source", "hold", "audit", "capture"):
        parser.add_argument(f"--{field}", required=field == "out", type=Path)
    parser.add_argument("--registration-sha256")
    parser.add_argument("--voice-sha256")
    args = parser.parse_args()
    if args.step == "prepare":
        prepare(args.out, args.fit, args.source, args.hold, args.audit)
    elif args.step == "score":
        score(args.out, args.capture, args.registration_sha256, args.voice_sha256)
    else:
        preflight()
