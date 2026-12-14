"""Measure clone retention and natural-whisper calibration on sealed Talker takes."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from audit_opening_breath import digest, read_pinned, write_json
from score_baked_speaker_catalog import embeds, enrollment_vector


LEVELS = ("stock", "previous-half", "previous-unit", "expanded-half", "expanded-unit")
PROMPTED_LEVELS = ("stock", "existing_half", "existing_full", "student_half", "student_full")


def changes(values, reference):
    delta = np.asarray(values) - np.asarray(reference)
    rng = np.random.default_rng(20261213)
    indices = rng.integers(0, len(delta), (4000, len(delta)))
    interval = np.quantile(np.median(delta[indices], axis=1), [.025, .975])
    return {"pairs": len(delta), "median_delta": float(np.median(delta)),
            "conditional_script_bootstrap_95": interval.tolist(), "decreased": int(np.count_nonzero(delta < 0))}


def score(args):
    run = args.run.resolve(strict=True)
    levels = PROMPTED_LEVELS if args.prompted else LEVELS
    clone_minimum = None
    if args.prompted:
        rendered = read_pinned(run / "rendered.json", args.comparison_sha256)
        registration = read_pinned(run / "registration.json", args.human_sha256)
        original = read_pinned(run / "native/source.json", args.stock_source_sha256)
        if (registration["cohort"] != "independent" or rendered["registration_sha256"] != args.human_sha256
                or original["panel_sha256"] != registration["panel_sha256"]):
            raise ValueError("Prompted speaker scoring requires the same independent render and human registration")
        if "candidate_lock_sha256" in registration:
            candidate_sha = registration["candidate_lock_sha256"]
            candidate = read_pinned(run / "projection-registration.json", candidate_sha)
            levels = ("stock", "existing_half", "existing_full", "projected_norm_half", "projected_norm_full")
            clone_minimum = candidate["paired_median_enrollment_delta_from_stock_minimum"]
            if (rendered.get("projection_registration_sha256") != candidate_sha
                    or tuple(candidate["native_arms"]) != levels or candidate["native_arms"] != registration["native_arms"]
                    or registration["clone_delta_minimum"] != clone_minimum):
                raise ValueError("The original paired clone gate and its five arms must match the candidate lock")
        takes = [{"case": row["id"], "level": level, **track}
                 for row in rendered["rows"] for level, track in row["arms"].items()]
        comparison = {"cases": len(rendered["rows"]), "audio_tracks": len(takes), "rows": takes}
        human = {"rows": [{"id": row["id"], "actor": row["actor"], **row["reference"]} for row in registration["cases"]]}
    else:
        comparison = read_pinned(run / "pilot-decision.json", args.comparison_sha256)
        human = read_pinned(run / "source.json", args.human_sha256)
        original = read_pinned(run / "stock/source.json", args.stock_source_sha256)
    if (torch.cuda.is_available() or digest(args.speaker_model) != args.speaker_model_sha256
            or digest(args.voice) != original["voice_sha256"]):
        raise ValueError("Use the pinned Talker enrollment and CPU speaker scorer")
    expected = {row["id"]: row for row in human["rows"]}
    if len(expected) != len(human["rows"]) or len(expected) != comparison["cases"]:
        raise ValueError("Human calibration must contain one pair for each frozen case")

    torch.set_num_threads(2)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(args.speaker_model), sess_options=options, providers=["CPUExecutionProvider"])
    enrollment = enrollment_vector(args.voice)

    def waveform(path, expected_digest):
        if digest(path) != expected_digest:
            raise ValueError(f"Original waveform changed: {path}")
        return embeds(session, path)

    by_case = defaultdict(dict)
    for index, row in enumerate(comparison["rows"], start=1):
        path = (run / row["file"]).resolve(strict=True)
        case, level = row["case"], row["level"]
        if case not in expected or not path.is_relative_to(run) or level in by_case[case]:
            raise ValueError("Invalid source or duplicate entry in the native comparison")
        by_case[case][level] = waveform(path, row["sha256"])
        print(f"Native embeddings {index}/{comparison['audio_tracks']}", flush=True)
    if set(by_case) != set(expected) or any(takes.keys() != set(levels) for takes in by_case.values()):
        raise ValueError("Every frozen case must have all five unique recordings")

    rows = []
    for index, (case, takes) in enumerate(sorted(by_case.items()), start=1):
        stock = takes["stock"]
        pair = expected[case]
        neutral, whispered = (waveform(Path(pair[role]["file"]), pair[role]["sha256"]) for role in ("neutral", "directed"))
        rows.append({"case": case, "actor": pair["actor"], "human_neutral_to_whisper_cosine": float(neutral @ whispered),
                     "takes": {level: {"enrollment_cosine": float(vector @ enrollment),
                                       "paired_stock_cosine": 1. if level == "stock" else float(vector @ stock)}
                               for level, vector in takes.items()}})
        print(f"Human pairs {index}/{len(expected)}", flush=True)

    stock = [row["takes"]["stock"]["enrollment_cosine"] for row in rows]
    summary = {}
    for level in levels:
        takes = [row["takes"][level] for row in rows]
        scores = [take["enrollment_cosine"] for take in takes]
        entry = {"median_enrollment_cosine": float(np.median(scores)),
                 "median_paired_stock_cosine": float(np.median([take["paired_stock_cosine"] for take in takes])),
                 "enrollment_change_from_stock": changes(scores, stock)}
        if level.startswith("expanded-"):
            other = level.replace("expanded-", "previous-", 1)
            entry["enrollment_change_from_previous_fit"] = changes(scores, [row["takes"][other]["enrollment_cosine"] for row in rows])
        if level.startswith(("student_", "projected_norm_")):
            other = f"existing_{level.rsplit('_', 1)[1]}"
            entry["enrollment_change_from_existing_profile"] = changes(
                scores, [row["takes"][other]["enrollment_cosine"] for row in rows])
        summary[level] = entry
    actors = sorted({row["actor"] for row in rows})
    calibrated = {actor: [row["human_neutral_to_whisper_cosine"] for row in rows if row["actor"] == actor] for actor in actors}
    receipt = {
        "scope": "Fixed default clone identity diagnostic. Human pairs show how this scorer responds to natural whisper from the same actor.",
        "case_count": len(rows), "native_waveforms": comparison["audio_tracks"], "human_waveforms": 2 * len(rows),
        "comparison_sha256": args.comparison_sha256, "source_sha256": args.human_sha256,
        "stock_source_sha256": args.stock_source_sha256, "voice_sha256": original["voice_sha256"],
        "speaker_model_sha256": args.speaker_model_sha256, "onnxruntime": ort.__version__,
        "strengths": summary, "human_calibration": {actor: {"pairs": len(values), "median_cosine": float(np.median(values))}
                                                    for actor, values in calibrated.items()}, "rows": rows,
    }
    if clone_minimum is not None:
        deltas = {level: summary[level]["enrollment_change_from_stock"]["median_delta"] for level in levels[-2:]}
        receipt["clone_gate"] = {"minimum_median_delta": clone_minimum, "from_stock": deltas,
                                 "pass": all(value >= clone_minimum for value in deltas.values())}
    write_json(args.out, receipt)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prompted", action="store_true", help="Use the sealed independent prompted comparison")
    for key in ("run", "speaker-model", "voice", "out"):
        parser.add_argument(f"--{key}", required=True, type=Path)
    for key in ("comparison", "human", "stock-source", "speaker-model"):
        parser.add_argument(f"--{key}-sha256", required=True)
    score(parser.parse_args())
