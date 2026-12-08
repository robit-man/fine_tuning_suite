"""Test aligned and delayed partner audio with the frozen causal floor classifier recipe."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from fit_icsi_dense_floor import TIMELY_MS, evaluate
from fit_icsi_floor_deadline import lead_without_other_indexed_acts, training_examples, trial_metrics
from fit_icsi_stream_floor import CAUSAL_FRAME_MS, FRAME, LEAD, annotated_clips, partitions, series, verified_assets
from tool_horizon_recording import file_sha, write_json


HISTORY = 8
DELAY_MS = 120
CALLER_ONLY = "deadline_and_pre_onset_supervision"
CONTEXTS = {"aligned_partner": 0, "delayed_partner": DELAY_MS}


def context_features(caller, partner, stops, delay_ms):
    """Use two completed 160 ms windows, with no future padding or wraparound."""
    if delay_ms < 0 or delay_ms % CAUSAL_FRAME_MS:
        raise ValueError("partner context must use a nonnegative frame-aligned delay")
    ends = stops - delay_ms // CAUSAL_FRAME_MS
    if np.any(ends < 2 * HISTORY) or np.any(stops > len(caller)) or np.any(ends > len(partner)):
        raise ValueError("context window falls outside the recorded prefix")
    offsets = np.arange(-HISTORY, 0)
    actor = caller[stops[:, None] + offsets, -1]
    actor_earlier = caller[stops[:, None] + offsets - HISTORY, -1]
    current = partner[ends[:, None] + offsets]
    earlier = partner[ends[:, None] + offsets - HISTORY]
    # Relative trajectories primarily describe turn timing, independently of absolute headset gain.
    own_trajectory = (actor - actor_earlier.mean(axis=1, keepdims=True)) / (
        actor_earlier.std(axis=1, keepdims=True) + 0.002
    )
    floor_trajectory = (current[:, :, -1] - earlier[:, :, -1].mean(axis=1, keepdims=True)) / (
        earlier[:, :, -1].std(axis=1, keepdims=True) + 0.002
    )
    own_trajectory = np.clip(own_trajectory, -8, 8)
    floor_trajectory = np.clip(floor_trajectory, -8, 8)
    return np.column_stack((
        current.mean(axis=1), current.std(axis=1), current.mean(axis=1) - earlier.mean(axis=1),
        floor_trajectory, own_trajectory - floor_trajectory, own_trajectory * floor_trajectory,
    ))


def collect_context(rows, owners, times, annotations, assignments, assets):
    indices = {row["id"]: index for index, row in enumerate(rows)}
    stops_samples = LEAD + times * FRAME / CAUSAL_FRAME_MS
    if np.any(stops_samples % FRAME):
        raise ValueError("the frozen decision clock falls between audio frames")
    stops = (stops_samples / FRAME).astype(int)
    windows = np.searchsorted(owners, np.arange(len(rows) + 1))
    contexts = {name: [] for name in CONTEXTS}
    excluded = Counter()
    matched_ids = []
    for event, caller_pcm, partner_pcm, _ in annotated_clips(annotations, assignments, assets, excluded):
        index = indices[event["act_id"]]
        row = rows[index]
        if (sha256(caller_pcm).hexdigest(), sha256(partner_pcm).hexdigest(), assignments[event["meeting"]],
                event["label"] == "floor_grab") != (
                row["caller_pcm_sha256"], row["floor_pcm_sha256"], row["split"], row["target"]):
            raise ValueError(f"the frozen context changed for {row['id']}")
        caller, partner = series(caller_pcm), series(partner_pcm)
        for name, delay in CONTEXTS.items():
            contexts[name].append(context_features(caller, partner, stops[windows[index]:windows[index + 1]], delay))
        matched_ids.append(row["id"])
    if matched_ids != [row["id"] for row in rows]:
        raise ValueError("context features must preserve the frozen event ordering")
    return {name: np.concatenate(parts) for name, parts in contexts.items()}, excluded


def decisions(rows, sample, checkpoint):
    cutoff, outcome, _ = evaluate(rows, sample, checkpoint["classifier"])
    if cutoff != checkpoint["cutoff"]:
        raise ValueError("the archived scalar cutoff did not reproduce")
    return outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "features", "split", "inventory", "annotations", "baseline-fit", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text())
    baseline = json.loads((args.baseline_fit / "result.json").read_text())
    for path, expected in (
        (args.reference, baseline["inputs"]["reference"]), (args.features, baseline["inputs"]["features"]),
        (args.split, reference["inputs"]["split"]), (args.inventory, reference["inputs"]["inventory"]),
        (args.annotations, reference["inputs"]["index"]),
    ):
        if file_sha(path) != expected:
            raise ValueError(f"the registered input changed: {path.name}")

    rows = reference["rows"]
    with np.load(args.features, allow_pickle=False) as archive:
        base = np.column_stack((archive["base"], archive["extra"]))
        owners, times = archive["owners"], archive["times"]
    if not (len(base) == len(owners) == len(times) and np.all(owners[1:] >= owners[:-1])):
        raise ValueError("the frozen frame features are inconsistent")
    checkpoint = args.baseline_fit / f"{CALLER_ONLY}.joblib"
    checkpoint_digest = file_sha(checkpoint)
    if checkpoint_digest != baseline["trials"][CALLER_ONLY]["checkpoint_sha256"]:
        raise ValueError("the frozen caller-only checkpoint changed")
    caller_only = joblib.load(checkpoint)
    ref = decisions(rows, (base, owners, times), caller_only)
    annotations, assignments = partitions(args.annotations, args.split)
    assets = verified_assets(args.annotations, args.inventory)
    extra, excluded = collect_context(rows, owners, times, annotations, assignments, assets)
    leads = lead_without_other_indexed_acts(rows, annotations)
    selected, targets, weights, exposure = training_examples(rows, owners, times, leads, train_lead=True)
    if exposure != baseline["trials"][CALLER_ONLY]["exposure"]:
        raise ValueError("partner views must use the frozen caller-only training windows and weights")

    splits = ("calibration", "test")
    control_metrics = {}
    for split in splits:
        control_metrics[split] = {
            name: {"candidate_count": values["candidate_count"], "denominator": values["denominator"]}
            for name, values in trial_metrics(rows, ref, ref, split).items()
        }
    trials = {"caller_only": {"cutoff": caller_only["cutoff"], "checkpoint_sha256": checkpoint_digest,
                             **control_metrics}}
    outputs = {"caller_only": ref}
    args.out.mkdir(mode=0o700)
    for name, values in extra.items():
        sample = np.column_stack((base, values))
        model = HistGradientBoostingClassifier(**caller_only["classifier"].get_params())
        model.fit(sample[selected], targets, sample_weight=weights)
        cutoff, outcome, _ = evaluate(rows, (sample, owners, times), model)
        destination = args.out / f"{name}.joblib"
        joblib.dump({**caller_only, "classifier": model, "cutoff": cutoff, "partner_delay_ms": CONTEXTS[name]}, destination)
        outputs[name] = outcome
        trials[name] = {"cutoff": cutoff, "checkpoint_sha256": file_sha(destination),
                        **{split: trial_metrics(rows, ref, outcome, split) for split in splits}}
    write_json(args.out / "result.json", {
        "scope": "Offline causal headset comparison on the reused speaker-disjoint ICSI development split",
        "events": len(rows), "windows": len(owners), "exposure": exposure, "excluded": excluded,
        "timely_after_onset_ms": TIMELY_MS, "partner_delay_ms": CONTEXTS, "trials": trials,
        "aligned_vs_delayed": {split: trial_metrics(rows, outputs["delayed_partner"], outputs["aligned_partner"], split)
                               for split in splits},
        "decisions": [{"id": row["id"], **{name: float(values[i]) if np.isfinite(values[i]) else None
                                          for name, values in outputs.items()}} for i, row in enumerate(rows)],
    })


if __name__ == "__main__":
    main()
