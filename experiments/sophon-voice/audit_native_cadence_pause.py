"""Check a frozen pause predictor on complete native-generated speech."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file
from scipy.special import expit
from tokenizers import Tokenizer

from audit_opening_breath import digest, read_pinned, words, write_json
from fit_native_cadence_pause import (
    BOUNDARY_PAD, PREVIOUS_FRAME_RANK, PROJECTION_SEED, SECONDS_PER_CODE,
    evaluate, labeled_contexts, previous_frame_projection,
)
from fit_native_cadence_targets import MIN_POSTERIOR
from prepare_talker_word_alignment import anchors_on_reference
from probe_native_cadence import RATE


def run(args):
    fit = read_pinned(args.fit, args.fit_sha256)
    renders = read_pinned(args.renders, args.renders_sha256)
    ctc = read_pinned(args.ctc / "ctc/summary.json", args.ctc_sha256)
    mapping_path = args.ctc / "mapping.json"
    mapping = json.loads(mapping_path.read_bytes())
    registration = read_pinned(args.registration, fit["registration_sha256"])
    if (mapping.keys() != renders["cases"].keys() or set(mapping) != set(registration["groups"]["validation"])
            or ctc["input_sha256"] != digest(args.ctc / "ctc-input.json")
            or digest(args.tokenizer) != fit["tokenizer_sha256"] or fit["boundary_pad_seconds"] != BOUNDARY_PAD
            or fit["previous_frame_projection"] != {"rank": PREVIOUS_FRAME_RANK, "seed": PROJECTION_SEED}):
        raise ValueError("Free-generation pause evidence differs from the frozen split, tokenizer or frame projection")
    sample_width = round(SECONDS_PER_CODE * RATE)
    directory = args.renders.parent / "stock"
    capture = read_pinned(directory / "summary.json", renders["capture_receipts"]["stock"]["summary_sha256"])
    records = {row["id"]: row for row in capture["rows"]}
    clocks = {row["parent"]: row for row in ctc["rows"]}
    coefficients = np.asarray(fit["coefficients"])
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    cache, scripts, rows, labels, probabilities = {}, set(), [], [], []
    projector = None
    for key, expected in renders["cases"].items():
        if expected["script"] in scripts:
            continue
        scripts.add(expected["script"])
        row = records[key]
        source = clocks[mapping[key]["stock"]]
        tensor = directory / f"{key}.safetensors"
        if (not row["native_replay_exact"] or source["hash"] != row["waveform_sha256"]
                or expected["arms"]["stock"]["sha256"] != row["waveform_sha256"]
                or digest(tensor) != row["latent_sha256"]):
            raise ValueError("Free-generation pause trace did not use its exact native audio and frames")
        frames = load_file(tensor)["frames"].astype(np.float32, copy=False)
        if projector is None:
            projector = previous_frame_projection(frames.shape[-1])
        previous = np.vstack((np.zeros(PREVIOUS_FRAME_RANK, dtype=np.float32), frames[:-1] @ projector))
        timing = row["text_alignment"]
        cursors = timing["pre_step_cursors"]
        codes, residual = divmod(row["replay_samples"], sample_width)
        if residual or len(cursors) != len(frames):
            raise ValueError("Free generation changed the registered native frame clock")
        spans = {index: span for index, span in anchors_on_reference(words(expected["text"]), source).items()
                 if span["posterior_mean"] >= MIN_POSTERIOR}
        contexts = list(labeled_contexts(cursors, timing["token_ids"], codes, spans, tokenizer, cache, previous))
        for features, label in contexts:
            if set(features) != set(fit["features"]):
                raise ValueError("Pause features differ from the frozen classifier")
            vector = np.asarray([features[name] for name in fit["features"]])
            probabilities.append(float(expit(vector @ coefficients + fit["intercept"])))
            labels.append(label)
        rows.append({"case": key, "frames": len(cursors), "scored": len(contexts)})
    summary = evaluate(np.asarray(labels), np.asarray(probabilities), fit["threshold"])
    write_json(args.out, {"scope": "Offline replay of actual native autoregressive pre-step states. Independent CTC labels.",
                          "fit_sha256": args.fit_sha256, "renders_sha256": args.renders_sha256, "ctc_sha256": args.ctc_sha256,
                          "mapping_sha256": digest(mapping_path), "scripts": len(scripts), "summary": summary, "rows": rows})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("fit", "renders", "ctc", "tokenizer", "registration", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("fit", "renders", "ctc"):
        cli.add_argument(f"--{name}-sha256", required=True)
    run(cli.parse_args())
