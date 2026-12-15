"""Measure speaker similarity and periodicity on every original-level diagnostic replay."""

from argparse import ArgumentParser
from pathlib import Path

import audit_voiced_grain as voice
import numpy as np
import score_baked_speaker_catalog as speaker
from audit_opening_breath import digest, read_pinned, write_json


def run(args):
    if (
        digest(args.speaker) != args.speaker_sha256
        or digest(args.voice) != args.voice_sha256
        or speaker.torch.cuda.is_available()
    ):
        raise ValueError("Require the registered CPU speaker scorer and enrollment")
    data = read_pinned(args.renders, args.renders_sha256)
    if len(data["rows"]) != 32 or len({r["id"] for r in data["rows"]}) != 32:
        raise ValueError("Unexpected panel")
    speaker.torch.set_num_threads(2)
    options = speaker.ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = speaker.ort.InferenceSession(
        str(args.speaker), sess_options=options, providers=["CPUExecutionProvider"]
    )
    reference = speaker.enrollment_vector(args.voice)
    rows = []
    labels = ("stock", "half", "full")
    for i, r in enumerate(data["rows"]):
        result = {"id": r["id"]}
        for j, name in enumerate(labels, 1):
            entry = r["arms"][name]
            if (
                Path(entry["file"]).name != entry["file"]
                or entry["file"] != r["id"] + "-" + name + ".wav"
            ):
                raise ValueError("Incorrect WAV name")
            path = args.renders.parent / entry["file"]
            details = voice.inventory(path, entry["sha256"])
            if round(details["duration_s"] * 24000) != r["samples"]:
                raise ValueError("Clock changed")
            features = voice.window(details, 0, details["duration_s"])
            if not features:
                raise ValueError("No measurable voiced speech")
            vector = speaker.embeds(session, path)
            if name == "stock":
                stock = vector
            result[name] = {
                **features,
                "enrollment": float(vector @ reference),
                "stock_similarity": float(vector @ stock),
                "near_full_scale": details["near_full_scale"],
            }
            print(f"{i * 3 + j}/96 {r['id']} {name}", flush=True)
        rows.append(result)
    totals = {}
    for name in labels:
        diff = np.array(
            [r[name]["enrollment"] - r["stock"]["enrollment"] for r in rows]
        )
        totals[name] = {
            **{
                k: sum(r[name][k] for r in rows)
                for k in (
                    "frames",
                    "pitch_jumps_over_three_semitones",
                    "pitch_jump_opportunities",
                    "near_full_scale",
                )
            },
            **{
                k: float(np.median([r[name][k] for r in rows]))
                for k in ("hnr_median_db", "enrollment", "stock_similarity")
            },
            "median_enrollment_delta": float(np.median(diff)),
            "worst_enrollment_delta": float(diff.min()),
            "median_hnr_delta": float(
                np.median(
                    [
                        r[name]["hnr_median_db"] - r["stock"]["hnr_median_db"]
                        for r in rows
                    ]
                )
            ),
        }
    write_json(
        args.out,
        {
            "code_sha256": digest(Path(__file__)),
            "renders_sha256": args.renders_sha256,
            "speaker_sha256": args.speaker_sha256,
            "voice_sha256": args.voice_sha256,
            "helpers": [digest(Path(m.__file__)) for m in (voice, speaker)],
            "scope": "Per-utterance CAM++ cosine and voiced periodicity on the original PCM. Pitch changes are tracker observations. No listener or release decision.",
            "arms": totals,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for k in ("speaker", "voice", "renders"):
        cli.add_argument("--" + k, type=Path, required=True)
        cli.add_argument("--" + k + "-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
