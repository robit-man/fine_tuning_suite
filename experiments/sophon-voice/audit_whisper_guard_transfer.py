"""Compare the frozen Whisper guard across matched native conditioning voices."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from audit_opening_breath import digest, read_pinned, write_json
from compare_expanded_whisper_spectrum import smooth_spectral_weights
from fit_native_whisper_spectrum import SpectralStreamState, WhisperVoicingGuard, apply_adapter, input_file


def open_bank(receipt, voice, run, capture_pin):
    capture_root = receipt / voice
    capture = read_pinned(capture_root / "summary.json", capture_pin)
    registration_path = receipt / f"{voice}-registration.json"
    registration = read_pinned(registration_path, capture["registration_sha256"])
    stock = read_pinned(run / "stock" / "summary.json", capture["stock_sha256"])
    decision_path = run / "pilot-decision.json"
    decision_pin = digest(decision_path)
    decision = read_pinned(decision_path, decision_pin)
    stocked = {take["id"]: take for take in stock["rows"]}
    measured = {(take["case"], take["level"]): take for take in decision["rows"]}
    if (registration["train_ids"] != [take["id"] for take in capture["rows"]]
            or len(stocked) != len(capture["rows"]) or len(stocked) != decision["cases"]):
        raise ValueError(f"Preserve the complete matched panel for {voice}")
    for take in capture["rows"]:
        stock_take = stocked[take["id"]]
        if (take["waveform_sha256"] != stock_take["waveform_sha256"]
                or take["latent_sha256"] != stock_take["latent_sha256"]
                or take["pcm_samples"] != stock_take["replay_samples"]
                or measured[take["id"], "stock"]["sha256"] != take["waveform_sha256"]):
            raise ValueError(f"Captured mel does not match the scored stock waveform for {take['id']}")
    return capture_root, capture, registration, measured, decision_pin


def measure_bank(root, capture, measured, guard, weights, plan, strength):
    result = {}
    for take in capture["rows"]:
        key = take["id"]
        path = (root / take["file"]).resolve(strict=True)
        if not path.is_relative_to(root.resolve()) or digest(path) != take["sha256"]:
            raise ValueError(f"Captured mel digest changed for {key}")
        matrix = np.load(path, allow_pickle=False)
        if matrix.shape != (80, take["mel_frames"]) or matrix.dtype != np.float32 or not np.isfinite(matrix).all():
            raise ValueError(f"Unexpected captured mel format for {key}")
        original = torch.from_numpy(matrix)
        changes = []
        for selected in (None, guard):
            output = apply_adapter(
                original, weights, plan["max_log_mel_delta"], plan["inactive_log_mel_margin"],
                strength=strength, causal_floor=plan["activity_floor_log_mel"],
                state=SpectralStreamState(), guard=selected,
            )
            changes.append(np.abs(output.numpy() - matrix))
        eligible, applied = (change.max(axis=0) > 0 for change in changes)
        if np.any(applied & ~eligible):
            raise ValueError(f"Voicing guard introduced new changes for {key}")
        stock = measured[key, "stock"]
        unit = measured[key, "expanded-unit"]
        result[key] = {
            "frames": take["mel_frames"], "eligible_frames": int(eligible.sum()), "changed_frames": int(applied.sum()),
            "unguarded_absolute_log_mel_change": float(changes[0].mean()),
            "guarded_absolute_log_mel_change": float(changes[1].mean()),
            "voiced_fraction_delta": unit["active_fraction_voiced"] - stock["active_fraction_voiced"],
            "rms_dbfs_delta": unit["rms_dbfs"] - stock["rms_dbfs"],
        }
    return result


def totals(rows):
    rows = list(rows.values())
    count, eligible, changed = (sum(row[key] for row in rows) for key in ("frames", "eligible_frames", "changed_frames"))
    return {
        "cases": len(rows), "frames": count, "eligible_frames": eligible, "changed_frames": changed,
        "guard_pass_rate_among_eligible": changed / eligible if eligible else None,
        **{f"median_{key}": float(np.median([row[key] for row in rows]))
           for key in ("guarded_absolute_log_mel_change", "unguarded_absolute_log_mel_change",
                       "voiced_fraction_delta", "rms_dbfs_delta")},
    }


def run(args):
    default = open_bank(args.receipt, "default", args.default_run, args.default_capture_sha256)
    enrolled = open_bank(args.receipt, "enrolled", args.enrolled_run, args.enrolled_capture_sha256)
    left, right = default[2], enrolled[2]
    for key in ("expanded_fit", "voicing_guard", "spectral_plan", "strengths", "panel_sha256", "train_ids"):
        if left[key] != right[key]:
            raise ValueError(f"Transfer comparison changed {key}")
    plan = input_file(left["spectral_plan"])
    guard = WhisperVoicingGuard(input_file(left["voicing_guard"]))
    fit = input_file(left["expanded_fit"])
    weights_path = Path(left["expanded_fit"]["path"]).with_name("spectral-residual.npz")
    if digest(weights_path) != fit["weights_sha256"] or fit["plan_sha256"] != left["spectral_plan"]["sha256"]:
        raise ValueError("The guard audit requires the original expanded spectral fit")
    with np.load(weights_path, allow_pickle=False) as source:
        weights = smooth_spectral_weights({key: source[key] for key in ("coef", "bias")}, plan["smoothing_mel_bins"])
    banks = {}
    for voice, (root, capture, _, measured, decision_pin), pin in (
        ("default", default, args.default_capture_sha256), ("enrolled", enrolled, args.enrolled_capture_sha256),
    ):
        rows = measure_bank(root, capture, measured, guard, weights, plan, left["strengths"]["unit"])
        banks[voice] = {"summary": totals(rows), "rows": rows, "capture_sha256": pin, "decision_sha256": decision_pin}
    write_json(args.out, {"panel_sha256": left["panel_sha256"], "guard_sha256": left["voicing_guard"]["sha256"],
                          "strength": left["strengths"]["unit"], "voices": banks})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("receipt", "default-run", "enrolled-run", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("default-capture-sha256", "enrolled-capture-sha256"):
        parser.add_argument(f"--{name}", required=True)
    run(parser.parse_args())
