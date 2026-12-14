"""Measure waveform effort targets on the pinned matched optimizer speech."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import os
from pathlib import Path
from statistics import median

import torch

from audit_opening_breath import read_pinned, write_json
from fit_waveform_vocal_effort import FEATURES, decode, features


@torch.no_grad()
def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Register targets with explicit CPU scope")
    torch.set_num_threads(1)
    calibration = read_pinned(args.calibration, args.calibration_sha256)
    if not calibration["accepted_for_native_gradient_preflight"] or calibration["features"] != list(FEATURES):
        raise ValueError("Require a qualified pinned waveform effort calibration")
    coefficients = torch.tensor(calibration["coefficients"], dtype=torch.float64)
    original = read_pinned(args.targets, args.targets_sha256)
    files = {}
    for row in original["rows"]:
        if set(row["source"]) != {"neutral", row["style"]}:
            raise ValueError("Each effort target requires only its original directed and neutral recordings")
        for take in row["source"].values():
            path = Path(take["file"])
            if files.setdefault(path, take["sha256"]) != take["sha256"]:
                raise ValueError(f"Conflicting original audio digests for {path}")
    scores = {}
    for index, (path, digest) in enumerate(sorted(files.items()), 1):
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != digest:
            raise ValueError(f"Original matched waveform changed: {path}")
        scores[str(path)] = float(features(decode(raw)) @ coefficients)
        print(f"Measured target waveforms {index}/{len(files)}", flush=True)
    rows = []
    by_split = defaultdict(lambda: defaultdict(list))
    old_score = defaultdict(lambda: defaultdict(list))
    for row in original["rows"]:
        takes = row["source"]
        delta = scores[takes[row["style"]]["file"]] - scores[takes["neutral"]["file"]]
        by_split[row["split"]][row["style"]].append(delta)
        old_score[row["split"]][row["style"]].append(row["target_effort_proxy_db"])
        rows.append({key: row[key] for key in ("case", "split", "style", "actor", "script_sha256",
                                               "native_reference", "source")}
                    | {"waveform_effort_delta_db": delta})
    stats = {}
    for split, styles in by_split.items():
        stats[split] = {
            style: {"pairs": len(values), "median_db": median(values),
                    "same_direction_as_feature_proxy": sum(a * b > 0 for a, b in zip(values, old_score[split][style], strict=True)),
                    "feature_proxy_median_db": median(old_score[split][style])}
            for style, values in styles.items()
        }
    counts = Counter(row["case"] for row in rows)
    if set(counts.values()) != {1} or original["waveforms"] != len(scores):
        raise ValueError("Waveform targets must preserve the registered cases and source recordings")
    write_json(args.out, {
        "scope": "Calibrated gain-independent waveform changes for original word-admitted optimizer pairs",
        "calibration_sha256": args.calibration_sha256, "source_targets_sha256": args.targets_sha256,
        "native_registration_sha256": original["sources"]["optimizer_registration"],
        "frozen_hold_sha256": original["sources"]["frozen_hold"],
        "waveforms": len(scores), "splits": stats, "rows": rows,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("calibration", "targets", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("calibration", "targets"):
        parser.add_argument(f"--{name}-sha256", required=True)
    run(parser.parse_args())
