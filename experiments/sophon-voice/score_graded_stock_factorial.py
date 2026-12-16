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


def preferred_hybrid(row):
    if row["common_cells"] < 8:
        return None
    stock, directed = (row["arms"].get(arm, {}) for arm in ("stock", "directed"))
    if directed.get("signed_projection") is None:
        return None
    choices = []
    for arm in ("stock_codes", "stock_residual"):
        result = row["arms"][arm]
        if (row["edits"][arm] == [0, 0] and result["signed_projection"] > max(0., directed["signed_projection"])
                and result["mean_absolute_scaled_error"] < min(stock["mean_absolute_scaled_error"],
                                                               directed["mean_absolute_scaled_error"])):
            choices.append(arm)
    return min(choices, key=lambda arm: row["arms"][arm]["mean_absolute_scaled_error"], default=None)


def targets(root, labels_path, labels_pin, score_pins, out):
    labels = read_pinned(labels_path, labels_pin)
    scores = {}
    selected = []
    for cohort, score_pin in zip(("original", "additional"), score_pins, strict=True):
        directory = root / cohort
        probe, pin, grid, cases, _ = inputs(directory)
        measured = read_pinned(directory / "factorial-score.json", score_pin)
        source = next(row for row in labels["emitted_acoustic_sources"] if row["cohort"] == cohort)
        endpoints = read_pinned(Path(source["path"]), source["sha256"])
        acoustic = {(row["id"], row["grade"]): row for row in endpoints["rows"]}
        if (pin != measured["probe_sha256"] or grid["grading_fit_sha256"] != labels["parent_fit_sha256"]
                or endpoints["registration_sha256"] != grid["plan_sha256"]
                or endpoints["score_sha256"] != grid["score_sha256"]):
            raise ValueError("Hybrid targets must bind the fitting-only replay and existing emitted grades")
        emitted = {row["script"]: row for row in probe["rows"]}
        if len(measured["rows"]) != len(emitted):
            raise ValueError("A registered factorial replay lacks a measurement")
        capture = read_pinned(directory / "fitting/summary.json", grid["capture_sha256"])
        takes = {take["id"]: take for take in capture["rows"]}
        for row in measured["rows"]:
            key, grade = row["id"], row["grade"]
            replay = emitted.pop(f"{key}-{grade}")
            arm = preferred_hybrid(row)
            if arm is None or (key, grade) not in acoustic:
                continue
            endpoint = acoustic[key, grade]
            original, stock = (takes[replay[field]] for field in ("script", "retained"))
            pcm = replay["arms"]["code" if arm == "stock_codes" else "residual"]
            waveform = directory / "codec-probe" / pcm["file"]
            if (row["style"] != cases[key]["style"] or row["edits"]["directed"] != [0, 0]
                    or endpoint["stock"]["sha256"] != stock["waveform_sha256"]
                    or endpoint["conditioned"]["sha256"] != original["waveform_sha256"]
                    or digest(waveform) != pcm["sha256"]):
                raise ValueError("Hybrid labels must preserve verified original waveform and grade identities")
            selected.append({
                "cohort": cohort, "id": key, "grade": grade, "style": row["style"], "arm": arm,
                "directed_latent_sha256": original["latent_sha256"], "stock_latent_sha256": stock["latent_sha256"],
                "native_code_changes": replay["different_codes"], "common_cells": row["common_cells"],
                "measures": row["arms"], "edits": row["edits"][arm], "waveform_sha256": pcm["sha256"],
            })
        scores[cohort] = {"score_sha256": score_pin, "probe_sha256": pin, "matched": len(probe["rows"]),
                          "registered": grid["conditioned_takes"]}
    write_json(out, {"scope": "Fitting-only word-exact hybrid directions improving both shared acoustic measures",
                     "labels_sha256": labels_pin, "minimum_common_cells": 8, "sources": scores, "rows": selected})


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
    choose = mode.add_parser("targets")
    for name in ("labels", "out"):
        choose.add_argument(f"--{name}", type=Path, required=True)
    choose.add_argument("--labels-sha256", required=True)
    choose.add_argument("--score-sha256", nargs=2, required=True, metavar=("ORIGINAL", "ADDITIONAL"))
    args = parser.parse_args()
    if args.mode == "catalog":
        catalog(args.root, args.out)
    elif args.mode == "score":
        score(args.root, args.clocks, args.out, args.scale, args.scale_sha256)
    else:
        targets(args.root, args.labels, args.labels_sha256, args.score_sha256, args.out)
