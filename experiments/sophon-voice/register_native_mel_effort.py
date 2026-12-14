"""Register original fitting speech in the qualified native spectral coordinates."""

from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
import os
from pathlib import Path
from statistics import median

import torch

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_mel_effort import FEATURES, native_mel, spectral_profile
from fit_waveform_vocal_effort import decode


@torch.no_grad()
def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("Measure original source audio on CPU")
    torch.set_num_threads(1)
    from vllm_omni.model_executor.models.cosyvoice3 import utils as frontend
    import vllm_omni.utils.audio as audio_utils

    calibration = read_pinned(args.calibration, args.calibration_sha256)
    transfer = read_pinned(args.transfer, args.transfer_sha256)
    contract = read_pinned(args.transfer_contract, transfer["contract_sha256"])
    if (calibration["features"] != list(FEATURES)
            or not calibration["accepted_for_native_spectral_gradient_preflight"]
            or not transfer["accepted_for_native_condition_preflight"]
            or contract["readout_sha256"] != args.calibration_sha256
            or digest(Path(frontend.__file__)) != calibration["frontend_sha256"]
            or digest(Path(audio_utils.__file__)) != calibration["filter_sha256"]):
        raise ValueError("Require the same pinned source and original decoder mel calibration")
    targets = read_pinned(args.targets, args.targets_sha256)
    fitting = [row for row in targets["rows"] if row["split"] == "train"]
    if not fitting or len({row["case"] for row in fitting}) != len(fitting):
        raise ValueError("Use unique word-admitted pairs from the registered fitting split")
    files = {}
    for row in fitting:
        if set(row["source"]) != {"neutral", row["style"]}:
            raise ValueError("Each spectral target requires its original matched neutral and directed recordings")
        for take in row["source"].values():
            path = Path(take["file"])
            if files.setdefault(path, take["sha256"]) != take["sha256"]:
                raise ValueError(f"Conflicting source digests for {path}")
    profiles = {}
    for index, (path, expected) in enumerate(sorted(files.items()), 1):
        raw = path.read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError(f"Original matched waveform changed: {path}")
        value = spectral_profile(native_mel(decode(raw)).double())
        if not torch.isfinite(value).all():
            raise ValueError(f"Nonfinite native mel effort profile: {path}")
        profiles[str(path)] = value
        print(f"Measured native spectral targets {index}/{len(files)}", flush=True)
    coefficients = torch.tensor(calibration["coefficients"], dtype=torch.float64)
    rows, by_style = [], defaultdict(list)
    for row in fitting:
        neutral, directed = (profiles[row["source"][style]["file"]] for style in ("neutral", row["style"]))
        features = directed - neutral
        change = float(features @ coefficients)
        by_style[row["style"]].append(change)
        rows.append({key: row[key] for key in ("case", "split", "style", "actor", "script_sha256",
                                               "native_reference", "source")}
                    | {"native_spectral_feature_delta": features.tolist(), "native_mel_effort_delta_db": change})
    write_json(args.out, {
        "scope": "Fitting-only, word-admitted effort targets measured in the native Talker mel spectrum",
        "features": FEATURES, "source_targets_sha256": args.targets_sha256,
        "calibration_sha256": args.calibration_sha256, "transfer_sha256": args.transfer_sha256,
        "native_registration_sha256": targets["native_registration_sha256"],
        "frozen_hold_sha256": targets["frozen_hold_sha256"], "waveforms": len(profiles),
        "by_style": {style: {"pairs": len(values), "median_native_mel_effort_delta_db": median(values)}
                     for style, values in by_style.items()},
        "rows": rows,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("calibration", "transfer", "transfer-contract", "targets", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("calibration", "transfer", "targets"):
        parser.add_argument(f"--{name}-sha256", required=True)
    run(parser.parse_args())
