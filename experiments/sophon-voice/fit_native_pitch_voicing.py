"""Fit a native voicing floor from unchanged stock pitch windows."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json


RATE = 24_000
HOP = 480
FLOORS_HZ = (10., 20., 35., 50., 65., 80.)


def observe(task):
    import librosa
    import soundfile

    key, path, waveform_sha, samples, calls, focus = task
    if digest(path) != waveform_sha or samples % HOP:
        raise ValueError(f"archived stock word waveform changed: {key}")
    pcm, rate = soundfile.read(path, dtype="float32")
    if pcm.shape != (samples,) or rate != RATE:
        raise ValueError(f"archived stock word waveform geometry changed: {key}")
    f0, voiced, _ = librosa.pyin(pcm, sr=RATE, fmin=65, fmax=475, frame_length=1536, hop_length=HOP // 2)
    emitted_voicing = (voiced & np.isfinite(f0))[1::2]
    count = samples // HOP
    if len(emitted_voicing) != count:
        raise ValueError(f"pitch tracker clock differs from the native mel clock: {key}")
    original_f0 = np.full(count, np.nan)
    for item in calls:
        offset = item["offset_frame"]
        # Only use the first prediction a controller can see before committing the frame.
        pitch = np.asarray(item["pitch_hz"])
        positions = offset + np.arange(len(pitch))
        available = (positions < count) & (positions * HOP + HOP // 2 >= item["committed_samples"])
        indices = positions[available]
        unseen = ~np.isfinite(original_f0[indices])
        original_f0[indices[unseen]] = pitch[available][unseen]
    centers = (np.arange(count) + .5) * HOP / RATE
    windows = focus["windows_s"]
    in_context = np.logical_or.reduce([(centers >= start) & (centers < stop) for start, stop in windows])
    in_focus = (np.arange(count) >= focus["start_frame"]) & (np.arange(count) < focus["stop_frame"])
    return key, {"focus": (original_f0[in_focus], emitted_voicing[in_focus]),
                 "neighborhood": (original_f0[in_context & ~in_focus], emitted_voicing[in_context & ~in_focus])}


def metrics(predicted, truth, threshold):
    scored = np.isfinite(predicted)
    voiced = scored & (predicted > threshold)
    true_voiced = int(truth.sum())
    true_unvoiced = int((~truth).sum())
    voiced_retained = int((voiced & truth).sum())
    suppressed_unvoiced = int((~voiced & ~truth).sum())
    return {"frames": len(truth), "observed": int(scored.sum()), "reference_voiced": true_voiced,
            "reference_unvoiced": true_unvoiced, "voiced_retained": voiced_retained,
            "unvoiced_suppressed": suppressed_unvoiced, "voiced_recall": voiced_retained / true_voiced,
            "balanced_accuracy": (voiced_retained / true_voiced + suppressed_unvoiced / true_unvoiced) / 2}


def run(args):
    directives = read_pinned(args.directives, args.directives_sha256)
    plan = read_pinned(args.trajectories, directives["trajectories_sha256"])
    ready = read_pinned(args.ready, args.ready_sha256)
    if (ready["trajectories_sha256"] != directives["trajectories_sha256"] or ready["sample_rate_hz"] != RATE
            or ready["hop_samples"] != HOP or ready["native_pcm_exact"] != len(plan["trajectories"])):
        raise ValueError("voicing calibration requires the same exact original Talker replays")
    floor = float(ready["voiced_floor_hz"])
    choices = sorted({floor, *(value for value in FLOORS_HZ if value >= floor)})
    cases = {key: value for key, value in directives["cases"].items() if value["focus"]}
    tasks = []
    for key, row in cases.items():
        native, item = ready["trajectories"][key], plan["trajectories"][key]
        if native["waveform_sha256"] != item["waveform_sha256"] or item["waveform_sha256"] != row["stock_sha256"]:
            raise ValueError(f"stock voicing source mismatch on {key}")
        tasks.append((key, Path(item["path"]).with_suffix(".wav"), item["waveform_sha256"], item["samples"],
                      native["calls"], row["focus"]))
    readings = defaultdict(list)
    with ProcessPoolExecutor(max_workers=4, mp_context=get_context("spawn")) as pool:
        for i, (key, features) in enumerate(pool.map(observe, tasks, chunksize=2), 1):
            for region, values in features.items():
                readings[cases[key]["cohort"], region].append(values)
            print(f"progress {i}/{len(tasks)} observed stock {key}", flush=True)
    cohorts = {}
    for (cohort, region), blocks in readings.items():
        predicted = np.concatenate([item[0] for item in blocks])
        truth = np.concatenate([item[1] for item in blocks])
        cohorts.setdefault(cohort, {})[region] = {str(value): metrics(predicted, truth, value) for value in choices}
    training = cohorts["train"]["focus"]
    recall = min(.95, training[str(floor)]["voiced_recall"])
    eligible = [value for value in choices if training[str(value)]["voiced_recall"] >= recall]
    selected = max(eligible, key=lambda value: (training[str(value)]["balanced_accuracy"], -value))
    write_json(args.out, {"scope": "Original HiFT pre-commit pitch against pYIN voicing on unchanged stock waveforms.",
                          "source_sha256": digest(Path(__file__)), "directive_sha256": args.directives_sha256,
                          "ready_sha256": args.ready_sha256, "native_floor_hz": floor, "selected_floor_hz": selected,
                          "minimum_training_voiced_recall": recall, "cases": len(cases), "cohorts": cohorts})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("directives", "trajectories", "ready", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("directives", "ready"):
        cli.add_argument(f"--{name}-sha256", required=True)
    run(cli.parse_args())
