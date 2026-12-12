"""Collect a second clock on registered delivery recordings."""

from argparse import ArgumentParser
from pathlib import Path
import subprocess

import numpy as np

from audit_opening_breath import digest, read_pinned, words, write_json
from fit_emitted_pause_boundary import clock_labels, inventory, HISTORY, HOP, RATE
from score_shared_talker import WaveformScorer
from training_suite.training.sophon_voice.data import transcript_digest


def register(args):
    plan = read_pinned(args.training_plan, args.training_plan_sha256)
    manifest = read_pinned(args.manifest, args.manifest_sha256)
    ctc = read_pinned(args.ctc, args.ctc_sha256)
    registration = read_pinned(args.registration, args.registration_sha256)
    if ctc["input_sha256"] != args.manifest_sha256:
        raise ValueError("The original human CTC clock has different inputs")
    scripts = {}
    for reference in plan["references"].values():
        for contrast in reference["contrast_rows"]:
            if contrast["split"] != "train" or contrast["text_sha256"] != reference["text_sha256"]:
                raise ValueError("Expected aligned contrasts from the registered human training set")
            for role in ("neutral", "directed"):
                key = contrast[role]
                identity = contrast["speaker_id"], contrast["text_sha256"]
                if scripts.setdefault(key, identity) != identity:
                    raise ValueError(f"Conflicting human training evidence for {key}")
    readings = {row["parent"]: row for row in ctc["rows"]}
    records = {row["parent"]: row for row in manifest["review"]}
    if not (len(readings) == len(ctc["rows"]) == len(records) == len(manifest["review"])
            and scripts.keys() == readings.keys() == records.keys()):
        raise ValueError("The paired training plan, human waveforms and CTC clock must have identical inventories")

    excluded = {script for split, script in inventory(registration).values() if split != "train"}
    rows, omissions = [], []
    root = args.manifest.parent.resolve()
    for key, row in records.items():
        speaker, script = scripts[key]
        clock = readings[key]
        relative = Path(row["playback"]["file"])
        if relative.is_absolute() or ".." in relative.parts or str(relative) != clock["file"]:
            raise ValueError(f"Unexpected path in the pinned human audio manifest: {key}")
        audio = (root / relative).resolve(strict=True)
        if (speaker != row["speaker"] or speaker != clock["speaker"]
                or digest(audio) != row["playback"]["sha256"] or clock["hash"] != row["playback"]["sha256"]):
            raise ValueError(f"Human clock or waveform differs from the training registration: {key}")
        if script in excluded or transcript_digest(row["annotation"]) in excluded:
            omissions.append(key)
        else:
            rows.append({**row, "script_sha256": script, "seconds": clock["seconds"], "path": str(audio)})
    write_json(args.out, {"scope": "Human delivery training recordings with all native optimizer scripts excluded",
                          "inputs": {name: getattr(args, name + "_sha256")
                                     for name in ("training_plan", "manifest", "ctc", "registration")},
                          "source_sha256": digest(Path(__file__)), "excluded_optimizer_recordings": omissions, "rows": rows})


def capture(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    if plan["inputs"]["ctc"] != args.ctc_sha256:
        raise ValueError("The human capture plan pins a different CTC clock")
    ctc = read_pinned(args.ctc, args.ctc_sha256)
    existing = {row["parent"]: row for row in ctc["rows"]}
    origin = plan.get("audio_origin", "human training")
    scorer = WaveformScorer(args)
    args.out.mkdir(mode=0o700)
    results = []
    for index, row in enumerate(plan["rows"], 1):
        key = row["parent"]
        path, checksum = Path(row["path"]), row["playback"]["sha256"]
        reference = words(row["annotation"])
        if checksum != existing[key]["hash"] or digest(path) != checksum:
            raise ValueError(f"Registered pause waveform changed: {key}")
        try:
            reading = scorer.score(path, checksum, row["annotation"], len(reference), "en", row["seconds"], timestamps=True)
        except (RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
            result = {"status": "failed", "error": str(exc)}
        else:
            # The eligible time grid depends only on the duration. No PCM features are fitted in this step.
            ends = np.arange(HISTORY, round(row["seconds"] * RATE) // HOP + 1) * HOP
            kinds, _, gaps = clock_labels(ends, reference, existing[key], reading)
            result = {"status": "scored", "consensus_internal_gaps": gaps,
                      "consensus_pause_frames": int((kinds == "gap").sum()), **reading}
            (args.out / "ready").touch(exist_ok=True)
        results.append({"parent": key, "sha256": checksum, "style": row["review_stratum"], **result})
        print(f"progress {index}/{len(plan['rows'])} {result['status']} {key}", flush=True)
    write_json(args.out / "summary.json", {"scope": f"Independent Whisper timings on original {origin} PCM",
                                           "plan_sha256": args.plan_sha256, "ctc_sha256": args.ctc_sha256,
                                           "asr_sha256": args.asr_sha256, "compute_type": scorer.compute_type,
                                           "source_sha256": digest(Path(__file__)), "rows": results})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(required=True)
    for name, handler, inputs in (("register", register, ("training-plan", "manifest", "ctc", "registration")),
                                  ("capture", capture, ("plan", "ctc", "asr", "voice", "speaker-model"))):
        command = sub.add_parser(name)
        for source in inputs:
            command.add_argument("--" + source, type=Path, required=True)
            command.add_argument("--" + source + "-sha256", required=True)
        command.add_argument("--out", type=Path, required=True)
        if name == "capture":
            command.add_argument("--asr-device", choices=("cpu", "cuda"), required=True)
        command.set_defaults(handler=handler)
    args = cli.parse_args()
    args.handler(args)
