"""Measure word retention and delivery after crossing stock and directed decoder components."""

from argparse import ArgumentParser
from pathlib import Path
import wave

import numpy as np

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, write_json
from compare_native_expression import read_clocks, word_catalog
from training_suite.evals.transcription import word_error_counts


ARMS = {"retained": "stock", "failed": "directed",
        "code": "stock_codes", "residual": "stock_residual"}
GRADES = {"light": 0, "strong": 1}


def inputs(root):
    path = root / "codec-probe/summary.json"
    probe_pin = digest(path)
    probe = read_pinned(path, probe_pin)
    grid = read_pinned(root / "fitting-pairs.json", probe["drift_sha256"])
    plan = read_pinned(root / "registration.json", grid["plan_sha256"])
    fitting = read_pinned(root / "fitting-verdict.json", grid["score_sha256"])
    cases = {row["id"]: row for row in plan["rows"] if row["split"] == "train"}
    if (grid.get("comparison") != "stock-factorial" or grid["capture_sha256"] != probe["capture_sha256"]
            or fitting["capture_sha256"] != grid["capture_sha256"] or len(grid["pairs"]) != len(probe["rows"])
            or grid["conditioned_takes"] != len(grid["pairs"]) + len(grid["unmatched"])):
        raise ValueError("The factorial replay must cover all registered same-timeline fitting pairs")
    paired = {f'{row["script"]}-{row["condition"]}': row for row in grid["pairs"]}
    for rendered in probe["rows"]:
        row = paired.pop(rendered["script"])
        if (rendered["retained"] != f'{row["script"]}-stock'
                or rendered["text"] != cases[row["script"]]["text"] or set(rendered["arms"]) != ARMS.keys()):
            raise ValueError("The stock factorial changed a registered component or case")
    if paired:
        raise ValueError("Some exact-timeline pairs were skipped")
    known = word_catalog(root / "fitting-clock")
    return probe, probe_pin, grid, cases, known


def catalog(root, out):
    probe, pin, _, _, known = inputs(root)
    out.mkdir(mode=0o700)
    known_bytes = {}
    for identifier, entry in known.items():
        known_bytes.setdefault((entry["text"], entry["waveform_sha256"]), identifier)
    new_by_key, aliases, ctc, whisper = {}, {}, [], []
    for row in probe["rows"]:
        for arm in ARMS:
            item = row["arms"][arm]
            identifier = f'{row["id"]}-{arm}'
            pcm = root / "codec-probe" / item["file"]
            checksum = item["sha256"]
            if digest(pcm) != checksum:
                raise ValueError(f"Original replay waveform changed for {identifier}")
            key = row["text"], checksum
            original_id = row["retained"] if arm == "retained" else row["script"] if arm == "failed" else None
            if original_id is not None:
                original = known[original_id]
                if key != (original["text"], original["waveform_sha256"]):
                    raise ValueError("An unmodified component control changed the original PCM")
            else:
                original_id = known_bytes.get(key)
            if original_id is not None:
                aliases[identifier] = {"cohort": "fitting", "id": original_id}
                continue
            if key not in new_by_key:
                new_by_key[key] = identifier
                (out / item["file"]).hardlink_to(pcm)
                with wave.open(str(pcm), "rb") as stream:
                    if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (24000, 1, 2):
                        raise ValueError("Use the original native PCM geometry")
                    samples = stream.getnframes()
                ctc.append({"parent": identifier, "speaker": "default-clone", "annotation": row["text"],
                            "review_stratum": ARMS[arm], "playback": {"file": item["file"], "sha256": checksum}})
                whisper.append({"id": identifier, "file": item["file"], "text": row["text"], "sample_rate_hz": 24000,
                                "samples": samples, "waveform_sha256": checksum, "language": "en", "max_arrival_gap_ms": None})
            aliases[identifier] = {"cohort": "hybrid", "id": new_by_key[key]}
    write_json(out / "ctc-input.json", {"review": ctc})
    write_json(out / "whisper-input.json", {"cases": whisper})
    write_json(out / "aliases.json", {"probe_sha256": pin, "new_waveforms": len(whisper), "rows": aliases})


def compare_case(target, anchors, audio, scale):
    from score_graded_native_delivery import measures

    values, goals = [], []
    for index, desired in target.items():
        measurements = [measures(anchors[arm].get(index), audio[arm]) for arm in ARMS.values()]
        for axis, expected in enumerate(desired):
            observed = [item[axis] for item in measurements]
            if any(value is None or not np.isfinite(value) for value in observed):
                continue
            values.append([(value - observed[0]) / scale[axis] for value in observed])
            goals.append(expected / scale[axis])
    if not values:
        return {"registered_cells": len(target) * len(scale), "common_cells": 0, "arms": {}}
    values = np.asarray(values).T
    signed = np.asarray(goals)
    norm = float(signed @ signed)
    return {
        "registered_cells": len(target) * len(scale), "common_cells": len(signed),
        "arms": {
            arm: {"signed_projection": float(v @ signed / norm) if norm > 1e-12 else None,
                  "mean_absolute_scaled_error": float(np.abs(v - signed).mean())}
            for arm, v in zip(ARMS.values(), values, strict=True)
        },
    }


def score(root, clocks, out, scale_path, scale_pin):
    from audit_voiced_grain import inventory
    from score_graded_native_delivery import AXES, provider_targets

    probe, pin, grid, cases, known = inputs(root)
    aliases = read_pinned(clocks / "aliases.json", digest(clocks / "aliases.json"))
    scale = np.asarray(read_pinned(scale_path, scale_pin)["policy"]["axis_scales"], dtype=float)
    if aliases["probe_sha256"] != pin or scale.shape != (len(AXES),) or not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Invalid replay aliases or acoustic scale")
    hybrid = word_catalog(clocks)
    sources = {"fitting": read_clocks(root / "fitting-clock", known),
               "hybrid": read_clocks(clocks, hybrid) if hybrid else ({}, {})}
    rows = []
    acoustic_cache = {}
    for row in probe["rows"]:
        key, grade = row["script"].rsplit("-", 1)
        case = cases[key]
        anchors, audio, edits = {}, {}, {}
        for original, arm in ARMS.items():
            item = row["arms"][original]
            alias = aliases["rows"][f'{row["id"]}-{original}']
            ctc, whisper = (clock[alias["id"]] for clock in sources[alias["cohort"]])
            checksum = item["sha256"]
            if not checksum == ctc["hash"] == whisper["input_sha256"]:
                raise ValueError("The acoustic and lexical measurements must share original PCM")
            pcm = root / "codec-probe" / item["file"]
            if checksum not in acoustic_cache:
                acoustic_cache[checksum] = inventory(pcm, checksum)
            elif digest(pcm) != checksum:
                raise ValueError("An exact duplicate no longer holds the verified PCM")
            audio[arm] = acoustic_cache[checksum]
            anchors[arm] = supported_words(case["text"], ctc, whisper)
            edits[arm] = [word_error_counts(case["text"], text)[0]
                          for text in (ctc["decoded"], whisper["transcript"])]
        target = {index: value[:, GRADES[grade]] for index, value in provider_targets(case).items()}
        rows.append({"id": key, "grade": grade, "style": case["style"], "edits": edits,
                     "changed_emitted_codes": row["different_codes"], **compare_case(target, anchors, audio, scale)})
    write_json(out, {
        "scope": "Fitting-only stock, directed and native component swaps on the same decoder clocks",
        "probe_sha256": pin, "scale_sha256": scale_pin, "registered_grades": grid["conditioned_takes"],
        "matched_grades": len(rows), "unmatched": grid["unmatched"],
        "new_scored_waveforms": len(hybrid), "rows": rows,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    mode = parser.add_subparsers(required=True, dest="mode")
    prepare = mode.add_parser("catalog")
    prepare.add_argument("--out", type=Path, required=True)
    evaluate = mode.add_parser("score")
    for name in ("clocks", "out", "scale"):
        evaluate.add_argument(f"--{name}", type=Path, required=True)
    evaluate.add_argument("--scale-sha256", required=True)
    args = parser.parse_args()
    if args.mode == "catalog":
        catalog(args.root, args.out)
    else:
        score(args.root, args.clocks, args.out, args.scale, args.scale_sha256)
