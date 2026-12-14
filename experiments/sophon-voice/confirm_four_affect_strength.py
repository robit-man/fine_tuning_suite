"""Check words after held-reader native affect strength calibration."""

import argparse
from collections import defaultdict
from pathlib import Path
import re

import numpy as np
import soundfile

from audit_opening_breath import digest, read_pinned, write_json
from calibrate_four_affect_strength import ARMS, STANDARD
from calibrate_native_delivery_strength import capture_index
from training_suite.evals.transcription import word_error_rate


def pinned(reference):
    return read_pinned(Path(reference["path"]), reference["sha256"])


def checked_schedule(schedule):
    if (len(schedule) != len(STANDARD) or schedule[0] != "0"
            or any(arm not in ARMS[1:] for arm in schedule)
            or sorted(set(schedule), key=int) != schedule):
        raise ValueError("Expected zero and three strictly increasing registered gain levels")
    return schedule


def signed_panels(registration, acoustic):
    if set(registration["panels"]) != set(acoustic["by_style"]):
        raise ValueError("Calibrated directions differ from the registered panels")
    indexed = {}
    for style, panel in registration["panels"].items():
        observed = acoustic["by_style"][style]
        checked_schedule(observed["proposed_schedule"])
        folds = {fold["reader"]: fold for fold in observed["folds"]}
        readers = {case["fold"] for case in panel["cases"].values()}
        if set(folds) != readers or len(folds) != len(observed["folds"]):
            raise ValueError(f"Missing or duplicate reader fold in {style}")
        for reader, fold in folds.items():
            expected = {case: row["text_sha256"] for case, row in panel["cases"].items() if row["fold"] == reader}
            seen = {row["case"]: row["script"] for row in fold["cases"] if row["reader"] == reader}
            if len(expected) != 2 or seen != expected or len(fold["cases"]) != len(seen):
                raise ValueError(f"Incomplete held-reader pairing for {style}/{reader}")
            schedule = checked_schedule(fold["schedule"])
            for case in expected:
                indexed[style, case] = {"stock": "stock", "held_reader": schedule[2], "original": STANDARD[2],
                                        "proposed": observed["proposed_schedule"][2]}
    return indexed


def write_inputs(root, out, registration_sha, acoustic_sha):
    registration = read_pinned(root / "registration.json", registration_sha)
    acoustic = read_pinned(root / "calibration.json", acoustic_sha)
    if not acoustic["training_acoustic_gate_passed"] or acoustic["registration_sha256"] != registration_sha:
        raise ValueError("Word confirmation requires the exact passing acoustic calibration")
    choices = signed_panels(registration, acoustic)
    sources = registration["sources"]
    fit = pinned(sources["fit"])
    captures, settings, capture_digests = capture_index(registration, root / "render", sources, fit["voice_sha256"])
    if acoustic["captures"] != capture_digests or acoustic["native_settings"] != settings:
        raise ValueError("Native rendering receipts changed after acoustic selection")

    clips, cases = {}, []
    for row in captures:
        style, case = row["style"], row["id"]
        selected = {}
        for label, gain in choices[style, case].items():
            item = row["arms"][gain]
            filename = item["waveform"].resolve()
            expected = item["waveform_sha256"]
            if digest(filename) != expected:
                raise ValueError(f"Native waveform changed after acoustic selection: {filename}")
            key = expected, row["text"], row["language"]
            if key not in clips:
                info = soundfile.info(filename)
                clips[key] = {"id": f"fit-voice-{len(clips)+1:03}", "text": row["text"],
                              "language": row["language"], "waveform_sha256": expected,
                              "file": str(filename.relative_to(root)), "samples": info.frames,
                              "sample_rate_hz": info.samplerate, "max_arrival_gap_ms": None}
            selected[label] = {"gain": gain, "clip": clips[key]["id"]}
        cases.append({"style": style, "case": case, "reader": row["fold"], "script": row["script"], "arms": selected})
    ctc_catalog = root / "strength-word-ctc.json"
    whisper_catalog = root / "strength-word-whisper.json"
    write_json(ctc_catalog, {"review": [
        {"parent": clip["id"], "annotation": clip["text"], "review_stratum": "fitting-only",
         "speaker": "phosphor-default", "playback": {"file": clip["file"], "sha256": clip["waveform_sha256"]}}
        for clip in clips.values()]})
    write_json(whisper_catalog, {"cases": list(clips.values())})
    write_json(out / "registration.json", {
        "scope": "Original native PCM on fitting readers excluded from their own gain selection",
        "inputs": {str(path): digest(path) for path in (ctc_catalog, whisper_catalog, root / "calibration.json",
                                                        root / "registration.json")},
        "fit": sources["fit"], "conditions": sources["conditions"], "hold": sources["hold"],
        "cases": cases, "clips": len(clips), "max_word_error_increase_pp": registration["max_word_error_increase_pp"],
        "proposed_schedules": {style: report["proposed_schedule"] for style, report in acoustic["by_style"].items()},
    })


def clock_transcripts(receipt, clips, clock):
    fields = {"ctc": ("parent", "file", "hash", "decoded"),
              "whisper": ("id", None, "input_sha256", "transcript")}
    identity, filename, waveform, transcript = fields[clock]
    rows = {row[identity]: row for row in receipt["rows"]}
    if set(rows) != set(clips) or len(rows) != len(receipt["rows"]):
        raise ValueError(f"{clock} must score every registered audio identity once")
    for case, clip in clips.items():
        row = rows[case]
        if (row[waveform] != clip["waveform_sha256"] or not isinstance(row[transcript], str)
                or (filename and row[filename] != clip["file"])
                or (clock == "whisper" and (row["reference"] != clip["text"] or row["language"] != clip["language"]))):
            raise ValueError(f"{clock} waveform or lexical reference changed for {case}")
    return {case: row[transcript] for case, row in rows.items()}


def word_change(cases, arm):
    groups = defaultdict(lambda: np.zeros(2, dtype=int))
    totals = {"stock": 0, arm: 0}
    for row in cases:
        baseline, candidate = (row["edits"][key] for key in ("stock", arm))
        groups[row["script"]] += (candidate - baseline, row["reference_words"])
        totals["stock"] += baseline
        totals[arm] += candidate
    sample = np.array(list(groups.values()))
    rng = np.random.default_rng(20261211)
    bootstrap = sample[rng.integers(0, len(sample), size=(4000, len(sample)))].sum(axis=1)
    edits, words = sample.sum(axis=0)
    return {"cases": len(cases), "reference_words": int(words), "script_clusters": len(groups),
            "word_edits": totals, "change_pp": float(100 * edits / words),
            "change_ci95_pp": (100 * np.quantile(bootstrap[:, 0] / bootstrap[:, 1], [.025, .975])).tolist()}


def decide(root, out, pin, aligner_sha, asr_sha):
    plan = read_pinned(out / "registration.json", pin)
    inputs = plan["inputs"]
    ctc, catalog = root / "strength-word-ctc.json", root / "strength-word-whisper.json"
    clips = {row["id"]: row for row in read_pinned(catalog, inputs[str(catalog)])["cases"]}
    read_pinned(ctc, inputs[str(ctc)])
    for path in (root / "calibration.json", root / "registration.json"):
        read_pinned(path, inputs[str(path)])
    reports = {"ctc": out / "ctc/summary.json", "whisper": out / "whisper.json"}
    ctc_rows, whisper_rows = (pinned({"path": path, "sha256": digest(path)}) for path in reports.values())
    if (ctc_rows["aligner_sha256"] != aligner_sha or ctc_rows["input_sha256"] != inputs[str(ctc)]
            or whisper_rows["asr_model_sha256"] != asr_sha or whisper_rows["catalog_sha256"] != inputs[str(catalog)]
            or ctc_rows["device"] != "cpu" or whisper_rows["device"] != "cpu"
            or whisper_rows["temperature_fallback"]):
        raise ValueError("Word clocks did not use the registered CPU decoding paths")

    threshold = plan["max_word_error_increase_pp"]
    results = {}
    for clock, receipt in (("ctc", ctc_rows), ("whisper", whisper_rows)):
        transcripts = clock_transcripts(receipt, clips, clock)
        scored = []
        for case in plan["cases"]:
            reference = clips[case["arms"]["stock"]["clip"]]["text"]
            words = len(re.findall(r"\w+", reference.casefold()))
            if any(clips[item["clip"]]["text"] != reference for item in case["arms"].values()):
                raise ValueError("Paired strengths must have the same reference text")
            edits = {arm: round(words * word_error_rate(reference, transcripts[item["clip"]]))
                     for arm, item in case["arms"].items()}
            scored.append({**case, "edits": edits, "reference_words": words})
        changes = {arm: word_change(scored, arm) for arm in ("held_reader", "original", "proposed")}
        results[clock] = {"all": changes, "by_direction": {
            style: {arm: word_change([row for row in scored if row["style"] == style], arm) for arm in changes}
            for style in plan["proposed_schedules"]},
            "held_reader_gate_passed": changes["held_reader"]["change_ci95_pp"][1] <= threshold,
            "paired_rows": scored}
    passed = all(report["held_reader_gate_passed"] for report in results.values())
    decision = out / "decision.json"
    write_json(decision, {"registration_sha256": pin, "max_word_error_increase_pp": threshold,
                          "clock_reports": {str(path): digest(path) for path in reports.values()},
                          "clocks": results, "fitting_word_gate_passed": passed})
    if passed:
        write_json(out / "affect-strength-schedule.json", {
            "scope": "Fitting gates only. Requires separate development, reserve, and voice transfer qualification.",
            "requested_percent": [int(item) for item in STANDARD],
            "effective_percent_by_direction": {style: [int(arm) for arm in checked_schedule(schedule)]
                                               for style, schedule in plan["proposed_schedules"].items()},
            "fit": plan["fit"], "conditions": plan["conditions"], "hold": plan["hold"],
            "acoustic_sha256": inputs[str(root / "calibration.json")], "word_decision_sha256": digest(decision),
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_subparsers(dest="step", required=True)
    prepare = action.add_parser("prepare")
    prepare.add_argument("--registration-sha256", required=True)
    prepare.add_argument("--acoustic-sha256", required=True)
    confirm = action.add_parser("decide")
    confirm.add_argument("--word-registration-sha256", required=True)
    confirm.add_argument("--aligner-sha256", required=True)
    confirm.add_argument("--asr-sha256", required=True)
    for command in (prepare, confirm):
        command.add_argument("--root", required=True, type=Path)
        command.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.step == "prepare":
        write_inputs(args.root.resolve(), args.out, args.registration_sha256, args.acoustic_sha256)
    else:
        decide(args.root.resolve(), args.out, args.word_registration_sha256, args.aligner_sha256, args.asr_sha256)
