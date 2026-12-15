"""Measure coarse audio-event evidence on original recordings without the cue text."""

from argparse import ArgumentParser
import csv
from pathlib import Path

import numpy as np
import onnxruntime as ort
from scipy.signal import resample_poly

from audit_opening_breath import digest, read_pinned, write_json
from label_transition_context import checked_audio


CLASSES = (
    "Speech",
    "Whispering",
    "Laughter",
    "Giggle",
    "Snicker",
    "Belly laugh",
    "Chuckle, chortle",
    "Sigh",
    "Breathing",
    "Gasp",
    "Cough",
    "Crying, sobbing",
)
CONTEXT = 15600
STEP = 7680


def run(args):
    source = read_pinned(args.catalog, args.catalog_sha256)
    if (
        digest(args.model) != args.model_sha256
        or digest(args.classes) != args.classes_sha256
    ):
        raise ValueError("Changed audio-event model or class map")
    with args.classes.open(newline="") as stream:
        classes = {
            row["display_name"]: int(row["index"]) for row in csv.DictReader(stream)
        }
    indices = [classes[label] for label in CLASSES]
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(args.model),
        sess_options=session_options,
        providers=["CPUExecutionProvider"],
    )
    name = session.get_inputs()[0].name
    output = []
    takes = source["captures"] if "captures" in source else source["rows"]
    for row in takes:
        file = row.get("file", row.get("path"))
        audio = checked_audio(args.catalog.parent, file, row["sha256"])
        if len(audio) != row["samples"]:
            raise ValueError("Changed sample count")
        pcm16 = resample_poly(audio, 2, 3).astype(np.float32)
        scores = session.run(None, {name: pcm16})[0]
        if (
            scores.ndim != 2
            or scores.shape[1] != len(classes)
            or not np.isfinite(scores).all()
        ):
            raise ValueError("Unexpected audio event scores")
        frames = []
        for i, values in enumerate(scores[:, indices]):
            start = i * STEP
            end = min(len(pcm16), start + CONTEXT)
            if start >= end:
                raise ValueError("Audio event model emitted a frame outside the input")
            frames.append(
                dict(
                    start=start, end=end, scores=values.astype(float).round(6).tolist()
                )
            )
        output.append(dict(id=row["id"], sha256=row["sha256"], frames=frames))
        print(f"{len(output)}/{len(takes)} audio event scores", flush=True)
    write_json(
        args.out,
        dict(
            model="yamnet-audioset",
            catalog_sha256=args.catalog_sha256,
            model_sha256=args.model_sha256,
            classes_sha256=args.classes_sha256,
            labels=CLASSES,
            rate_hz=16000,
            window_samples=CONTEXT,
            hop_samples=STEP,
            rows=output,
        ),
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("catalog", "model", "classes", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("catalog", "model", "classes"):
        cli.add_argument(f"--{name}-sha256", required=True)
    run(cli.parse_args())
