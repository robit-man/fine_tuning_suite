"""Compare per-frame and VAD-proposed floor decisions on the same causal windows."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from fit_icsi_floor_proposers import POLICIES, PREFIX_FRAMES, stream_proposals, temporal_prefix
from fit_icsi_stream_floor import (
    CAUSAL_FRAME_MS, FALSE_CUT_LIMIT, FRAME, LEAD, RATE, WAIT_MS,
    SileroSpeechProbability, annotated_clips, digest, partitions, series, threshold, verified_assets,
)
from score_capability_retention import interval
from score_tool_horizon import cluster_interval
from tool_horizon_recording import write_json


CONTROLS = ("control_64ms", "short_rearm_64ms")
CANDIDATE = "every_frame"
LOOKBACK_MS = 200
EVENT_WINDOW_MS = 320
TIMELY_MS = 150


def decision_windows(frames, proposals):
    """Use only PCM and state available by the end of each completed frame."""
    if proposals is None:
        yield from ((stop, stop - PREFIX_FRAMES) for stop in range(2 * PREFIX_FRAMES, len(frames) + 1))
        return
    yield from (
        (stop, onset) for onset in proposals for wait in WAIT_MS
        if PREFIX_FRAMES <= onset and (stop := onset + wait // CAUSAL_FRAME_MS) <= len(frames)
    )


def collect(args, reference):
    acts, assignments = partitions(args.index, args.split)
    assets = verified_assets(args.index, args.inventory)
    rows, excluded = [], Counter()
    samples = {name: ([], [], []) for name in (*CONTROLS, CANDIDATE)}
    for row, actor, floor, label_end in annotated_clips(acts, assignments, assets, excluded):
        key = row["act_id"]
        old = reference[key]
        caller_digest, floor_digest = sha256(actor).hexdigest(), sha256(floor).hexdigest()
        split, target = assignments[row["meeting"]], row["label"] == "floor_grab"
        if (caller_digest, floor_digest, split, target) != (
            old["caller_pcm_sha256"], old["floor_pcm_sha256"], old["split"], old["target"]
        ):
            raise ValueError(f"changed ICSI development event: {key}")
        proposals, activity = stream_proposals(actor, SileroSpeechProbability(args.vad))
        frames = np.column_stack((series(actor), activity))
        for name, (features, owners, times) in samples.items():
            for stop, onset in decision_windows(frames, proposals.get(name)):
                time_ms = (stop * FRAME - LEAD) * 1000 / RATE
                if -LOOKBACK_MS <= time_ms <= EVENT_WINDOW_MS:
                    features.append(temporal_prefix(frames, stop, onset))
                    owners.append(len(rows))
                    times.append(time_ms)
        rows.append({"id": key, "meeting": row["meeting"], "split": split, "target": target,
                     "caller_pcm_sha256": caller_digest, "floor_pcm_sha256": floor_digest,
                     "annotation_end_ms": (label_end - LEAD) * 1000 / RATE})
    if len(rows) != len(reference) or {row["id"] for row in rows} != set(reference):
        raise ValueError("dense evaluation omitted a pinned event")
    return rows, {name: tuple(map(np.asarray, sample)) for name, sample in samples.items()}, excluded


def train(rows, sample):
    frames, owners, times = sample
    splits = np.asarray([row["split"] for row in rows])
    ends = np.asarray([row["annotation_end_ms"] for row in rows])
    truth = np.asarray([row["target"] for row in rows])
    # Labels apply only while the human-annotated act is underway. Evaluation
    # includes pre-onset frames and uses a fixed window for both types of act.
    training = (splits[owners] == "train") & (times >= 0) & (times <= ends[owners])
    selected = owners[training]
    counts = np.bincount(selected, minlength=len(rows))
    class_counts = np.bincount(truth[counts > 0], minlength=2)
    if np.any(class_counts == 0):
        raise ValueError("training needs annotated windows from both floor classes")
    weights = 1 / (class_counts[truth[selected].astype(int)] * counts[selected])
    weights *= weights.size / weights.sum()
    model = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15, min_samples_leaf=20,
                                           l2_regularization=2, random_state=505)
    model.fit(frames[training], truth[selected], sample_weight=weights)
    return model, {"windows": int(training.sum()), "floor_grabs": int(class_counts[1]),
                   "backchannels": int(class_counts[0]), "events_without_train_window": int(
                       ((splits == "train") & (counts == 0)).sum())}


def evaluate(rows, sample, model):
    frames, owners, times = sample
    logits = model.decision_function(frames)
    calibration = np.asarray([row["split"] == "calibration" for row in rows])
    truth = np.asarray([row["target"] for row in rows])
    peaks = np.full(len(rows), -np.inf)
    np.maximum.at(peaks, owners, logits)
    cutoff = threshold(peaks[calibration], truth[calibration])
    starts = np.full(len(rows), np.inf)
    accepted = logits >= cutoff
    np.minimum.at(starts, owners[accepted], times[accepted])
    return cutoff, starts, list(zip(owners.tolist(), times.tolist(), logits.tolist(), strict=True))


def assess(rows):
    criteria = (
        ("timely_floor_grab", True, lambda ms: ms is not None and 0 <= ms <= TIMELY_MS),
        ("floor_grab_in_event_window", True, lambda ms: ms is not None and ms >= 0),
        ("pre_onset_crossing_on_floor_grab", True, lambda ms: ms is not None and ms < 0),
        ("backchannel_window_crossing", False, lambda ms: ms is not None),
    )
    output = {}
    for metric, label, check in criteria:
        cohort = [row for row in rows if row["target"] == label]
        results = {}
        for name in (*CONTROLS, CANDIDATE):
            observed = [{"template_cluster": row["meeting"], "passed": check(row["decision_ms"][name])}
                        for row in cohort]
            results[name] = {"count": sum(row["passed"] for row in observed), "denominator": len(observed),
                             "meeting_bootstrap_95": cluster_interval(observed)}
        paired = {}
        for reference in CONTROLS:
            groups = defaultdict(list)
            for row in cohort:
                decision = row["decision_ms"]
                groups[row["meeting"]].append(int(check(decision[CANDIDATE])) - int(check(decision[reference])))
            bounds, method = interval(groups, 0.95)
            paired[reference] = {"rate_delta": sum(map(sum, groups.values())) / len(cohort),
                                 "interval_95": bounds, "interval_method": method, "meetings": len(groups)}
        output[metric] = {**results, "candidate_paired_change": paired}
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "split", "inventory", "vad", "prior", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--control-sha256", action="append", required=True,
                        help="Pinned sha256 in control_64ms, short_rearm_64ms order")
    args = parser.parse_args()
    pins = {key: digest(getattr(args, key)) for key in ("index", "split", "inventory", "vad")}
    prior = json.loads(args.prior.read_text())
    if pins != prior["inputs"]:
        raise ValueError("development audio, speaker split or Silero baseline changed")
    models, control_digests = {}, {}
    for name, expected in zip(CONTROLS, args.control_sha256, strict=True):
        checkpoint = args.prior.with_name(f"{name}.joblib")
        if digest(checkpoint) != expected:
            raise ValueError(f"changed archived control: {name}")
        control_digests[name] = expected
        archived = joblib.load(checkpoint)
        if (archived["proposal"], archived["waits_ms"], archived["prefix_frames"]) != (
            POLICIES[name], WAIT_MS, PREFIX_FRAMES
        ):
            raise ValueError(f"archived control features differ: {name}")
        models[name] = archived["model"]
    rows, samples, excluded = collect(args, {row["id"]: row for row in prior["rows"]})
    models[CANDIDATE], training = train(rows, samples[CANDIDATE])
    args.out.mkdir(mode=0o700)
    cutoffs = {}
    for name, model in models.items():
        cutoff, decisions, windows = evaluate(rows, samples[name], model)
        cutoffs[name] = cutoff
        for row, decided in zip(rows, decisions, strict=True):
            row.setdefault("decision_ms", {})[name] = float(decided) if np.isfinite(decided) else None
        for owner, time_ms, logit in windows:
            rows[owner].setdefault("logits", {}).setdefault(name, []).append([time_ms, logit])
    joblib.dump({"model": models[CANDIDATE], "cutoff_logit": cutoffs[CANDIDATE],
                 "prefix_frames": PREFIX_FRAMES}, args.out / "every_frame.joblib")
    write_json(args.out / "result.json", {
        "scope": "Offline ICSI development. The previously evaluated speaker split is reused.",
        "inputs": pins, "prior_sha256": digest(args.prior), "archived_controls": control_digests,
        "frame_ms": CAUSAL_FRAME_MS, "fixed_observation_ms": [-LOOKBACK_MS, EVENT_WINDOW_MS],
        "timely_ms": TIMELY_MS, "calibration_backchannel_limit": FALSE_CUT_LIMIT, "cutoffs": cutoffs,
        "training": training, "excluded": excluded,
        "results": {phase: assess([row for row in rows if row["split"] == phase])
                    for phase in ("calibration", "test")},
        "rows": rows,
    })


if __name__ == "__main__":
    main()
