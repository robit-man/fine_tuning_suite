"""Score a frozen learned turn readout and its original teacher on held-out meetings."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file

from fit_duplex_turn_readout import Prefixes, metrics, predict
from training_suite.models.duplex_turn_readout import make_turn_readout


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--test", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    descriptor = json.loads((args.checkpoint / "readout.json").read_text())
    checkpoint = args.checkpoint / "readout.safetensors"
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != descriptor["readout_sha256"]:
        raise ValueError("frozen readout checksum mismatch")
    model = make_turn_readout(descriptor["architecture"], descriptor["input_size"], descriptor["hidden_size"])
    model.load_state_dict(load_file(checkpoint), strict=True)
    data = Prefixes(args.test, "test")
    if descriptor.get("feature_space") == "native_projector" and any(
            row.get("projector_sha256") != descriptor["projector_sha256"] for row, *_ in data.examples):
        raise ValueError("held-out feature provenance differs from the calibrated native projector")
    probabilities, teacher, labels = predict(model, data)
    schedule = descriptor.get("causal_schedule")
    if schedule:
        margins = probabilities.copy()
        for index, (row, *_) in enumerate(data.examples):
            delay = row.get("checkpoint_delay_ms", 200)
            threshold = next((entry["threshold"] for entry in reversed(schedule) if entry["silence_ms"] <= delay),
                             schedule[0]["threshold"])
            margins[index, 0] -= threshold
        selected = metrics(margins, labels, 0.)
    else:
        selected = metrics(probabilities, labels, descriptor["finished_threshold"])
    original = metrics(teacher, labels, descriptor["original_teacher_calibration"]["threshold"])
    kld = float(np.sum(teacher * (np.log(np.maximum(teacher, 1e-9)) - np.log(np.maximum(probabilities, 1e-9))), axis=1).mean())
    result = {"checkpoint_sha256": descriptor["readout_sha256"], "test_receipts": [hashlib.sha256(p.read_bytes()).hexdigest() for p in args.test],
              "test_count": len(data), "learned_readout": selected, "original_teacher": original, "teacher_kl": kld,
              "four_way_agreement": float((probabilities.argmax(1) == teacher.argmax(1)).mean())}
    # The existing false-fast-release requirement is applied separately to the
    # held-out pause and backchannel families. Preserve the matched teacher
    # comparison; a timing-only result does not establish device qualification.
    result["gates"] = {"within_pause_false_release": selected["within_pause"]["release_rate"] <= descriptor["false_release_limit"],
                       "backchannel_false_release": selected["backchannel"]["release_rate"] <= descriptor["false_release_limit"] if selected["backchannel"]["count"] else None,
                       "handoff_teacher_retention": selected["handoff"]["releases"] >= original["handoff"]["releases"]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
