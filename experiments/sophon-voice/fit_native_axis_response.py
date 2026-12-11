"""Fit a signed native control response from emitted speech on optimizer scripts."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
import os
from pathlib import Path

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from prepare_word_prominence import compare, measure_audio, summarize


AXES = ("relative_power_db", "relative_pitch_semitones")


def measurements(args, receipt, *, detailed=False, max_pitch_hz=475):
    tasks, cases = [], {}
    for case in receipt["rows"]:
        name = case["id"]
        if name in cases or set(case["arms"]) != set(receipt["probe_controls"]):
            raise ValueError(f"Duplicate or incomplete signed control registration for {name}")
        cases[name] = case
        spans = tuple(map(tuple, case["spans"]))
        for arm, wave in case["arms"].items():
            if Path(wave["file"]).name != wave["file"]:
                raise ValueError("Waveform path escapes the signed capture")
            tasks.append(((name, arm), args.capture / wave["file"], wave["sha256"], case["pcm_samples"], spans))
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        contrasts = {}
        process = partial(measure_audio, max_pitch_hz=max_pitch_hz)
        for index, ((name, arm), acoustics) in enumerate(pool.map(process, tasks), 1):
            case = cases[name]
            focus = set(case["focus"])
            words = [acoustics[tuple(span)] for span in case["spans"]]
            target = summarize([word for offset, word in enumerate(words) if offset in focus])
            neighbors = summarize([word for offset, word in enumerate(words) if offset not in focus])
            contrast = compare(target, neighbors)
            contrasts[name, arm] = {"target": target, "neighbors": neighbors, "contrast": contrast} if detailed else contrast
            print(f"progress {index}/{len(tasks)} {name}/{arm}", flush=True)
    return contrasts


def score(readings, coefficients):
    operations, measured = readings
    predicted = operations @ coefficients
    summary = {}
    for axis, name in enumerate(AXES):
        observed = np.isfinite(measured[:, axis])
        registered = (operations[:, axis] != 0) & (operations[:, 1 - axis] == 0)
        isolated = observed & registered
        unintended = observed & (operations[:, axis] == 0) & (operations[:, 1 - axis] != 0)
        delta = measured[observed, axis]
        residual = predicted[observed, axis] - delta
        summary[name] = {"comparable": int(observed.sum()), "registered_isolated": int(registered.sum()),
                         "isolated": int(isolated.sum()),
                         "same_sign": int((measured[isolated, axis] * operations[isolated, axis] > 0).sum()),
                         "requested_increases": int((isolated & (operations[:, axis] > 0)).sum()),
                         "requested_decreases": int((isolated & (operations[:, axis] < 0)).sum()),
                         "median_isolated_response_per_unit": float(np.median(measured[isolated, axis] / operations[isolated, axis])) if isolated.any() else None,
                         "median_off_axis_movement": float(np.median(np.abs(measured[unintended, axis]))) if unintended.any() else None,
                         "prediction_mae": float(np.mean(np.abs(residual))) if observed.any() else None,
                         "zero_control_mae": float(np.mean(np.abs(delta))) if observed.any() else None}
    return summary


def fit(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Emitted-waveform calibration measures audio in explicit CPU scope")
    receipt = read_pinned(args.capture / "summary.json", args.capture_sha256)
    probes = receipt["probe_controls"]
    if probes.get("stock") != [0., 0.] or len(receipt["rows"]) != receipt["archived_pairs"]:
        raise ValueError("Calibration requires all optimizer scripts and their unmodified stock anchors")
    contrasts = measurements(args, receipt)
    partitions = {"fit": ([], []), "optimizer_check": ([], [])}
    observations = []
    for case in receipt["rows"]:
        name = case["id"]
        stock = contrasts[name, "stock"]
        partition = "optimizer_check" if case["optimizer_check"] else "fit"
        operations, deltas = partitions[partition]
        for arm, control in probes.items():
            if arm == "stock":
                continue
            take = contrasts[name, arm]
            delta = [take[key] - stock[key] if take[key] is not None and stock[key] is not None else None for key in AXES]
            operations.append(control)
            deltas.append(delta)
            observations.append({"id": name, "partition": partition, "arm": arm, "actuators": control,
                                 "stock_contrast": stock, "candidate_contrast": take,
                                 "measured_delta": dict(zip(AXES, delta, strict=True))})
    arrays = {name: (np.asarray(control, dtype=float), np.asarray(delta, dtype=float))
              for name, (control, delta) in partitions.items()}
    controls, targets = arrays["fit"]
    columns = []
    for axis in range(len(AXES)):
        known = np.isfinite(targets[:, axis])
        weights, _, rank, _ = np.linalg.lstsq(controls[known], targets[known, axis], rcond=None)
        if rank != 2:
            raise RuntimeError(f"Emitted voice observations do not identify both controls for {AXES[axis]}")
        columns.append(weights)
    response = np.column_stack(columns)
    inverse = np.linalg.inv(response) if np.linalg.matrix_rank(response) == 2 else None
    args.out.mkdir(mode=0o700)
    write_json(args.out / "observations.json", observations)
    write_json(args.out / "summary.json", {"scope": "Fixed-frame original HiFT with oracle optimizer word clocks",
                                           "capture_sha256": args.capture_sha256,
                                           "fit_source_sha256": digest(Path(__file__)),
                                           "acoustic_scorer_sha256": digest(Path(__file__).with_name("prepare_word_prominence.py")),
                                           "observation_sha256": digest(args.out / "observations.json"),
                                           "actuator_order": ["log_mel_level_db", "voiced_f0_semitones"],
                                           "measured_order": list(AXES), "response_matrix": response.tolist(),
                                           "linear_inverse_diagnostic": inverse.tolist() if inverse is not None else None,
                                           "response_condition_number": float(np.linalg.cond(response)) if inverse is not None else None,
                                           "fit_cases": sum(not row["optimizer_check"] for row in receipt["rows"]),
                                           "check_cases": sum(row["optimizer_check"] for row in receipt["rows"]),
                                           "scores": {name: score(readings, response) for name, readings in arrays.items()}})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--capture", required=True, type=Path)
    parser.add_argument("--capture-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    fit(parser.parse_args())
