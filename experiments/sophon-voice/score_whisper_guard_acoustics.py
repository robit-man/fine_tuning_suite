"""Check strength and clone retention on registered guard replays before the word decisions."""

from argparse import ArgumentParser
from collections import defaultdict
from math import ceil
from pathlib import Path
from statistics import median

import onnxruntime as ort
import torch

from audit_opening_breath import digest, read_pinned, write_json
from score_baked_speaker_catalog import embeds, enrollment_vector
from score_native_whisper_transfer import GUARD_ARMS, acoustic_contrasts, measure_audio, native_catalog
from score_whisper_identity import changes


def score(args):
    run = args.run.resolve(strict=True)
    prior = read_pinned(args.prior, args.prior_sha256)
    speaker = args.speaker_model
    if torch.cuda.is_available() or digest(speaker) != args.speaker_model_sha256:
        raise ValueError("Use the pinned CPU speaker scorer")
    voice = read_pinned(run / "stock/source.json", args.stock_source_sha256)["voice_sha256"]
    if digest(args.voice) != voice:
        raise ValueError("The baked speaker must match the original Talker replay")
    registration, rows = native_catalog(run, compare_guards=True, verify_catalog=False)
    human = read_pinned(run / "human-voicing.json", args.human_sha256)
    cases = {entry["id"] for entry in registration["cases"]}
    if (set(human["rows"]) != cases or prior["cases"] != len(cases)
            or human["source_sha256"] != registration["source_inventory"]["sha256"]):
        raise ValueError("Use the original matched human references on the whole development panel")
    original = {(row["case"], row["level"]): row for row in prior["rows"]}
    torch.set_num_threads(2)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(speaker), sess_options=options, providers=["CPUExecutionProvider"])
    envelope = enrollment_vector(args.voice)
    embeddings = defaultdict(dict)
    identical = 0
    for index, ((case, level), row) in enumerate(rows.items(), 1):
        path = (run / row["file"]).resolve(strict=True)
        if not path.is_relative_to(run):
            raise ValueError(f"Unexpected recording path for {row['id']}")
        if level.startswith("balanced-guard-"):
            row.update(measure_audio(path))
        else:
            reference = original[case, level.replace("previous-guard-", "expanded-", 1)]
            if row["sha256"] != reference["sha256"]:
                raise ValueError(f"The frozen previous guard audio changed for {row['id']}")
            row.update({name: reference[name] for name in ("active_fraction_voiced", "rms_dbfs")})
            identical += 1
        embeddings[case][level] = embeds(session, path)
        print(f"Native guard acoustics {index}/{len(rows)}", flush=True)

    levels = {}
    for level in embeddings[min(cases)]:
        stock = [float(embeddings[case]["stock"] @ envelope) for case in sorted(cases)]
        directed = [float(embeddings[case][level] @ envelope) for case in sorted(cases)]
        levels[level] = {
            "median_enrollment_cosine": median(directed),
            "median_paired_stock_cosine": median(float(takes[level] @ takes["stock"]) for takes in embeddings.values()),
            "enrollment_change_from_stock": changes(directed, stock),
        }
        if level.startswith("balanced-guard-"):
            previous = level.replace("balanced-guard-", "previous-guard-", 1)
            baseline = [float(embeddings[case][previous] @ envelope) for case in sorted(cases)]
            levels[level]["enrollment_change_from_previous_guard"] = changes(directed, baseline)
    guards = {}
    for arm in GUARD_ARMS:
        ordered, errors, contrasts = acoustic_contrasts(rows, cases, human["rows"], arm)
        guards[arm] = {"ordered": ordered, "voicing_error": errors, "cases": contrasts}
    write_json(args.out, {
        "scope": "Original Talker development PCM. Acoustic strength and CAM++ speaker diagnostics.",
        "cases": len(cases), "native_waveforms": len(rows), "previous_guard_pcm_exact": identical,
        "minimum_ordered": ceil(len(cases) * registration["gates"]["minimum_ordered_case_fraction"]),
        "speaker_model_sha256": args.speaker_model_sha256, "voice_sha256": voice, "human_sha256": args.human_sha256,
        "prior_sha256": args.prior_sha256, "strengths": levels, "guards": guards, "rows": list(rows.values()),
        "capture_sha256": {arm: digest(run / arm / "capture.json") for arm in GUARD_ARMS},
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("run", "prior", "speaker-model", "voice", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("prior", "stock-source", "speaker-model", "human"):
        cli.add_argument(f"--{name}-sha256", required=True)
    score(cli.parse_args())
