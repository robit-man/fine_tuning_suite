"""Select original-waveform joint controls using word spans and the recorded join clock."""

from argparse import ArgumentParser
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, write_json
from capture_joint_graded_controls import CENTER, GRID, scale_controls
from fit_graded_packet_protection import packet_contrast
from fit_graded_source_controls import GRADES, SCALE
from package_expression_returns import word_voice


def acoustic_words(take, directory, spans):
    from audit_voiced_grain import inventory

    audio = inventory(directory / take["file"], take["sha256"])
    result = {}
    for index, span in spans.items():
        observation = word_voice(audio, span)
        if observation is not None:
            result[index] = np.array([12. * np.log2(observation["median_f0_hz"]), observation["hnr_median_db"]])
    return result


def measurements(args, capture):
    ctc_path, whisper_path = args.clocks / "ctc/summary.json", args.clocks / "whisper.json"
    ctc = read_pinned(ctc_path, args.ctc_sha256)
    whisper = read_pinned(whisper_path, args.whisper_sha256)
    if (ctc["input_sha256"] != digest(args.clocks / "ctc-input.json")
            or whisper["catalog_sha256"] != digest(args.clocks / "whisper-input.json")
            or ctc["device"] != "cpu" or whisper["device"] != "cpu" or whisper["temperature_fallback"]):
        raise ValueError("Use the two independent word clocks bound to the original fitting PCM")
    offsets = {row["parent"]: row for row in ctc["rows"]}
    words = {row["id"]: row for row in whisper["rows"]}
    rows = []
    for case in capture["rows"]:
        stock = case["takes"]["stock"]
        a, b = offsets[stock["archived_id"]], words[stock["archived_id"]]
        if stock["sha256"] != a["hash"] or stock["sha256"] != b["input_sha256"] or case["text"] != b["reference"]:
            raise ValueError(f"Fitting clocks do not describe the same stock audio for {case['id']}")
        spans = {index: span for index, span in supported_words(case["text"], a, b).items()
                 if str(index) in case["targets"]}
        baseline = acoustic_words(stock, args.capture, spans)
        baseline_packet = packet_contrast(args.capture / stock["file"], stock["sha256"], joins=case["vocoder_joins"])
        if baseline_packet is None:
            raise ValueError(f"Missing stock packet support for {case['id']}")
        lookup, bands, scans = {stock["sha256"]: baseline}, {stock["sha256"]: baseline_packet}, {}
        for grade in GRADES:
            scans[grade] = {}
            for arm, take in case["takes"][grade].items():
                pin = take["sha256"]
                if pin not in lookup:
                    lookup[pin] = acoustic_words(take, args.capture, spans)
                    bands[pin] = packet_contrast(args.capture / take["file"], pin, joins=case["vocoder_joins"])
                if bands[pin] is None or any(bands[pin][field] != baseline_packet[field] for field in ("on", "between")):
                    raise ValueError(f"Native join support changed for {case['id']} at {grade} {arm}")
                scans[grade][arm] = (lookup[pin], bands[pin]["contrast_db"])
            if scans[grade].keys() != GRID.keys():
                raise ValueError("Every joint probe needs the same complete control grid")
        shared = sorted(set(baseline).intersection(*(set(reading) for grid in scans.values()
                                                     for reading, _ in grid.values())))
        target = np.array([case["targets"][str(index)][:2] for index in shared]).reshape(-1, 2, 2)
        target = (target / SCALE[None, :, None]).transpose(2, 0, 1)
        denomin = float(np.square(target[1]).sum())
        results = {}
        for i, grade in enumerate(GRADES):
            measured = {}
            for arm, (observed, packet) in scans[grade].items():
                shift = np.array([observed[j] - baseline[j] for j in shared]).reshape(-1, 2) / SCALE
                measured[arm] = {"endpoint": float(np.abs(shift - target[i]).mean()) if len(shared) else None,
                                 "projection": float((shift * target[1]).sum() / denomin) if denomin else None,
                                 "packet_db": packet, "paired_packet_db": packet - scans[grade][CENTER][1]}
            results[grade] = measured
        rows.append({"id": case["id"], "family": case["text_sha256"], "style": case["style"],
                     "registered_words": len(baseline), "shared_words": len(shared), "joins": baseline_packet["on"],
                     "metrics": results})
        print(f"measured {len(rows)}/{len(capture['rows'])} {case['id']}", flush=True)
    return rows


def score(rows, choices):
    packet = [[], []]
    endpoints = [defaultdict(list), defaultdict(list)]
    ordered = supported = 0
    for row in rows:
        pair = choices(row)
        light, strong = readings = [row["metrics"][grade][arm] for grade, arm in zip(GRADES, pair, strict=True)]
        for i, item in enumerate(readings):
            packet[i].append(item["paired_packet_db"])
            if item["endpoint"] is not None:
                endpoints[i][row["family"]].append(item["endpoint"])
        if light["projection"] is not None and strong["projection"] is not None:
            supported += 2
            ordered += int(light["projection"] > 1e-8) + int(strong["projection"] > light["projection"] + 1e-8)
    if not all(endpoints):
        raise ValueError("No calibrated words have common support across all grid controls")
    return {"ordered": ordered, "steps": supported,
            "endpoint": [float(np.mean([np.mean(values) for values in grade.values()])) for grade in endpoints],
            "paired_packet_db": [float(np.median(grade)) for grade in packet]}


def screen(rows, minimum_coverage):
    baseline = score(rows, lambda _: (CENTER, CENTER))
    registered = sum(row["registered_words"] for row in rows)
    shared = sum(row["shared_words"] for row in rows)
    coverage = shared / registered if registered else 0.
    candidates = []
    for pair in product(GRID, repeat=2):
        stats = score(rows, lambda _: pair)
        delta = stats["paired_packet_db"]
        eligible = (coverage >= minimum_coverage and stats["ordered"] >= baseline["ordered"]
                    and all(a <= b + 1e-12 for a, b in zip(stats["endpoint"], baseline["endpoint"], strict=True))
                    and max(delta) <= 1e-12 and min(delta) < -1e-12)
        candidates.append({"controls": pair, "eligible": eligible, **stats})
    ranked = sorted((item for item in candidates if item["eligible"]),
                    key=lambda item: (sum(item["paired_packet_db"]), -item["ordered"], item["controls"]))
    return {**baseline, "registered_words": registered, "shared_words": shared}, candidates, ranked


def interactions(rows, grade):
    added, unchanged = [], []
    for row in rows:
        entries = row["metrics"][grade]
        for left, right in product((0, 2), repeat=2):
            actual = entries[f"pitch{left}-contrast{right}"]["paired_packet_db"]
            prediction = (entries[f"pitch{left}-contrast1"]["paired_packet_db"]
                          + entries[f"pitch1-contrast{right}"]["paired_packet_db"])
            added.append(abs(actual - prediction))
            unchanged.append(abs(actual))
    return {"recordings": len(added), "median_additive_error_db": float(np.median(added)),
            "median_no_change_error_db": float(np.median(unchanged))}


def fit(args):
    capture = read_pinned(args.capture / "summary.json", args.capture_sha256)
    policy = read_pinned(args.policy, args.policy_sha256)["policy"]
    minimum_coverage = policy["min_common_word_fraction"]
    if capture["grid"] != {name: list(factors) for name, factors in GRID.items()}:
        raise ValueError("The fit requires the complete preregistered joint control grid")
    rows = measurements(args, capture)
    baseline, candidates, ranked = screen(rows, minimum_coverage)
    families = sorted({row["family"] for row in rows})
    choices = {}
    for family in families:
        fitting = [row for row in rows if row["family"] != family]
        _, _, valid = screen(fitting, minimum_coverage)
        choices[family] = valid[0]["controls"] if valid else (CENTER, CENTER)
    transfer = score(rows, lambda row: choices[row["family"]])
    best = ranked[0]["controls"] if ranked else None
    write_json(args.out, {"scope": "Fitting-only joint native acoustic screen at frozen stock word spans",
                          "capture_sha256": args.capture_sha256, "policy_sha256": args.policy_sha256,
                          "baseline": baseline, "candidates": candidates,
                          "families": len(families), "omitted_family_choices": choices,
                          "omitted_family_transfer": transfer, "selected": best,
                          "interaction": {grade: interactions(rows, grade) for grade in GRADES}, "rows": rows})
    if best is not None:
        base = read_pinned(args.fit, capture["fit_sha256"])
        commands = {style: {grade: scale_controls(arms[grade], GRID[arm]).tolist()
                            for grade, arm in zip(GRADES, best, strict=True)}
                    for style, arms in base["commands"].items()}
        write_json(args.candidate, {**base, "scope": "Joint native controls chosen on emitted fitting audio",
                                    "commands": commands, "selection_sha256": digest(args.out)})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("capture", "clocks", "fit", "policy", "out", "candidate"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("capture-sha256", "ctc-sha256", "whisper-sha256", "policy-sha256"):
        parser.add_argument("--" + name, required=True)
    fit(parser.parse_args())
