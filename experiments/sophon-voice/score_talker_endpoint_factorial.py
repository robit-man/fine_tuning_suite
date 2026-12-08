"""Verify and score crossed lexical handoff and endpoint guard replays."""

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

import numpy as np
import soundfile

from audit_guarded_openings import opening
from audit_opening_breath import digest, read_pinned, words, write_json
from inspect_talker_lexical_edits import min_edits


ARMS = ("stock", "stop-consensus", "lexical-handoff", "handoff-stop-consensus")
STOP_PAIRS = ((ARMS[0], ARMS[1]), (ARMS[2], ARMS[3]))
FACTORIAL_PAIRS = (*STOP_PAIRS, (ARMS[0], ARMS[2]), (ARMS[0], ARMS[3]))
SAMPLE_RATE = 24000
ENERGY_FRAME = SAMPLE_RATE // 50
KEEP_ENERGY_ABOVE = 10 ** (-50 / 20)
ENDPOINT_TOLERANCE_S = .20


def read_lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def capture(root, proof, item):
    key = item["id"]
    receipt, sessions, markers, arm = proof
    stream = receipt[key]
    expected_input = item["text"] if "text" in item else "".join(text for _, text in item["schedule"])
    if stream["submitted_input"] != expected_input:
        raise ValueError(f"submitted input differs from the panel for {key}/{arm}")
    start, end = stream["started_at"], stream["started_at"] + stream["end_seconds"]
    linked = [row for row in sessions if start <= row["created_at"] <= row["finished_at"] <= end]
    if not linked or not any(row["frames"] for row in linked):
        raise ValueError(f"missing native session for {key}/{arm}")
    path = root / arm / f"{key}-{arm}.wav"
    if soundfile.info(path).frames != stream["samples"]:
        raise ValueError(f"PCM does not match the client receipt for {key}/{arm}")
    return {"file": str(path.relative_to(root)), "sha256": digest(path), "samples": stream["samples"],
            "first_pcm_ms": stream["first_pcm"] * 1000, "pcm_after_cancel": stream["samples_after_cancel"],
            "guarded_sessions": sum(int(row["guard_applied"]) for row in linked),
            "compiled_handoff": sum(start <= time <= end for time in markers),
            "frame_trace": [[row["frames"], row["frames_sha256"]] for row in linked],
            "schedule": [[row["adapter_windows"], row["decoder_batches"]] for row in linked]}


def stage(root, panel, panel_sha256, *, arms=ARMS):
    cases, whisper, ctc = [], [], []
    registered = {}
    expected = {item["id"] for item in panel["cases"]}
    for arm in arms:
        directory = root / arm
        seen = read_lines(directory / f"{arm}.jsonl")
        receipts = {row["case"]: row for row in seen}
        if len(seen) != len(expected) or receipts.keys() != expected:
            raise ValueError(f"missing client cases in {arm}")
        sessions = read_lines(directory / "native-schedule.jsonl")
        markers = [float(line.split()[-1]) for line in (directory / "worker.log").read_text().splitlines()
                   if line.startswith("LEXICAL_HANDOFF_COMPILED ")]
        registered[arm] = (receipts, sessions, markers, arm)
    unique = {}
    for item in panel["cases"]:
        key = item["id"]
        reference = item["reference"]
        variants = {arm: capture(root, registered[arm], item) for arm in arms}
        for arm, result in variants.items():
            if item["role"] == "cancel":
                continue
            signature = (reference, result["sha256"])
            if signature not in unique:
                identifier = f"factorial-{len(unique):03d}"
                unique[signature] = identifier
                whisper.append({"id": identifier, "file": result["file"], "text": reference,
                                "language": item["language"], "waveform_sha256": result["sha256"],
                                "samples": result["samples"], "max_arrival_gap_ms": None})
                ctc.append({"parent": identifier, "annotation": reference, "review_stratum": item["cohort"],
                            "speaker": "baked-three-recording-voice",
                            "playback": {"file": result["file"], "sha256": result["sha256"]}})
            result["score_id"] = unique[signature]
        cases.append({"id": key, "reference": reference, "role": item["role"], "cohort": item["cohort"],
                      "terminal_event": item.get("text", "").rstrip().endswith(("[laughter]", "[sigh]")),
                      "arms": variants})
    write_json(root / "whisper-catalog.json", {"cases": whisper})
    write_json(root / "ctc-catalog.json", {"review": ctc})
    write_json(root / "factorial-catalog.json", {"panel_sha256": panel_sha256, "cases": cases,
                                                 "whisper_sha256": digest(root / "whisper-catalog.json"),
                                                 "ctc_sha256": digest(root / "ctc-catalog.json")})


def tail_metrics(path, reference, whisper, ctc):
    last = reference[-2:]
    endpoints = []
    for spans in (whisper["words"], ctc["word_spans"]):
        tokens = [(token, row["end_s"]) for row in spans for token in words(row["word"])]
        if [token for token, _ in tokens[-len(last):]] != last:
            return None
        endpoints.append(tokens[-1][1])
    if abs(endpoints[0] - endpoints[1]) > ENDPOINT_TOLERANCE_S:
        return None
    signal, rate = soundfile.read(path, dtype="float32")
    if rate != SAMPLE_RATE or signal.ndim != 1:
        raise ValueError(f"expected native PCM for endpoint comparison at {path}")
    cut = round(max(endpoints) * rate)
    if not 0 < cut <= len(signal):
        return None
    tail = signal[cut:]
    windows = tail[:len(tail) // ENERGY_FRAME * ENERGY_FRAME].reshape(-1, ENERGY_FRAME)
    active_windows = (np.sqrt(np.mean(windows ** 2, axis=1)) >= KEEP_ENERGY_ABOVE).sum()
    return {"last_word_end_s": max(endpoints), "tail_s": len(tail) / rate,
            "tail_energy_above_minus_50_dbfs_s": float(active_windows) * ENERGY_FRAME / rate}


def lexical_metrics(root, arm, reference, left, right):
    if (left["input_sha256"] != arm["sha256"] or right["hash"] != arm["sha256"]
            or words(left["reference"]) != reference or right["expected_prefix"] != reference[:2]):
        raise ValueError("recognition and native waveform identities differ")
    path = root / arm["file"]
    if digest(path) != arm["sha256"]:
        raise ValueError(f"recorded waveform changed for {path}")
    transcripts = {"whisper": left["transcript"], "ctc": right["decoded"]}
    ending = reference[-2:]
    return {"transcripts": transcripts,
            "both_first": all(opening(reference, heard)["status"] == "first_word" for heard in transcripts.values()),
            "both_ending": all(words(heard)[-len(ending):] == ending for heard in transcripts.values()),
            "edits": {decoder: len(min_edits(reference, words(heard))) for decoder, heard in transcripts.items()},
            "endpoint": tail_metrics(path, reference, left, right)}


def compare(before, after):
    left, right = before["endpoint"], after["endpoint"]
    return {"frames_exact": before["frame_trace"] == after["frame_trace"],
            "schedule_exact": before["schedule"] == after["schedule"],
            "pcm_exact": before["sha256"] == after["sha256"],
            "duration_ms_delta": (after["samples"] - before["samples"]) * 1000 / SAMPLE_RATE,
            "first_pcm_ms_delta": after["first_pcm_ms"] - before["first_pcm_ms"],
            "both_first_lost": before["both_first"] and not after["both_first"],
            "both_first_gained": after["both_first"] and not before["both_first"],
            "both_ending_lost": before["both_ending"] and not after["both_ending"],
            "both_ending_gained": after["both_ending"] and not before["both_ending"],
            "whisper_edit_delta": after["edits"]["whisper"] - before["edits"]["whisper"],
            "ctc_edit_delta": after["edits"]["ctc"] - before["edits"]["ctc"],
            "tail_s_delta": right["tail_s"] - left["tail_s"] if left and right else None}


def score(root, catalog, whisper, ctc, *, pairs=FACTORIAL_PAIRS):
    if (catalog["whisper_sha256"] != whisper["catalog_sha256"]
            or catalog["ctc_sha256"] != ctc["input_sha256"]):
        raise ValueError("recognizers scored different waveform catalogs")
    w = {row["id"]: row for row in whisper["rows"]}
    c = {row["parent"]: row for row in ctc["rows"]}
    expected = {arm["score_id"] for case in catalog["cases"] if case["role"] != "cancel"
                for arm in case["arms"].values()}
    if not len(whisper["rows"]) == len(ctc["rows"]) == len(expected) or not w.keys() == c.keys() == expected:
        raise ValueError("both decoders must cover the frozen factorial panel")
    totals = {}
    tail_pairs = {}
    for row in catalog["cases"]:
        by_arm = row["arms"]
        if row["role"] == "cancel":
            continue
        reference = words(row["reference"])
        for arm in by_arm.values():
            arm.update(lexical_metrics(root, arm, reference, w[arm["score_id"]], c[arm["score_id"]]))
        row["comparisons"] = {}
        for base, variant in pairs:
            pair = f"{base}--{variant}"
            delta = compare(by_arm[base], by_arm[variant])
            row["comparisons"][pair] = delta
            groups = ["all", row["role"]]
            if row["terminal_event"]:
                groups.append("terminal-event")
            if by_arm[variant]["guarded_sessions"]:
                groups.append("guard-activated")
            for scope in groups:
                totals.setdefault(scope, {}).setdefault(pair, Counter()).update({
                    "cases": 1, "guarded": int(by_arm[variant]["guarded_sessions"] > 0),
                    **{metric: int(value) for metric, value in delta.items() if type(value) is bool},
                    "whisper_edit_delta": delta["whisper_edit_delta"],
                    "ctc_edit_delta": delta["ctc_edit_delta"],
                    "same_frames_changed_schedule": int(delta["frames_exact"] and not delta["schedule_exact"]),
                    "same_frames_and_schedule_changed_pcm": int(delta["frames_exact"] and delta["schedule_exact"]
                                                               and not delta["pcm_exact"]),
                })
                if delta["tail_s_delta"] is not None:
                    tail_pairs.setdefault(scope, {}).setdefault(pair, []).append(delta["tail_s_delta"])
    write_json(root / "factorial-results.json", {
        "scope": "Original native Talker and Suite speech client, measured at digital PCM.",
        "totals": totals,
        "tail_seconds_delta": {scope: {pair: {"cases": len(values), "median": median(values)}
                                       for pair, values in groups.items()}
                               for scope, groups in tail_pairs.items()},
        "cases": catalog["cases"],
    })


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("stage", "score"))
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--stop-only", action="store_true", help="compare stock and stop-consensus only")
    for name in ("panel", "catalog", "whisper", "ctc"):
        cli.add_argument(f"--{name}", nargs=2, metavar=("FILE", "SHA256"))
    args = cli.parse_args()

    def read(name):
        pair = getattr(args, name)
        if pair is None:
            cli.error(f"--{name} is required for {args.phase}")
        return read_pinned(Path(pair[0]), pair[1])

    if args.phase == "stage":
        stage(args.root, read("panel"), args.panel[1], arms=STOP_PAIRS[0] if args.stop_only else ARMS)
    else:
        score(args.root, read("catalog"), read("whisper"), read("ctc"),
              pairs=STOP_PAIRS[:1] if args.stop_only else FACTORIAL_PAIRS)
