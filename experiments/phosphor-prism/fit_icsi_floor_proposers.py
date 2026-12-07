"""Compare causal onset proposals with an identical caller-only classifier recipe."""

import argparse
from collections import Counter
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from fit_icsi_stream_floor import (
    CAUSAL_FRAME_MS, FALSE_CUT_LIMIT, FRAME, LEAD, RATE, TOLERANCE, WAIT_MS,
    SileroSpeechProbability, SophonVoiceBoundaries, annotated_clips, digest, partitions, series,
    threshold, verified_assets,
)
from score_tool_horizon import cluster_interval
from tool_horizon_recording import write_json


POLICIES = {
    "stock_128ms": (128, 0.60, 512),
    "control_64ms": (64, 0.60, 512),
    "speech_32ms": (32, 0.60, 512),
    "relaxed_64ms": (64, 0.45, 512),
    "relaxed_32ms": (32, 0.45, 512),
    "short_rearm_64ms": (64, 0.45, 96),
    "short_rearm_32ms": (32, 0.45, 96),
    "weak_short_rearm_32ms": (32, 0.35, 96),
}
PREFIX_FRAMES = 10


def remap_probabilities(probabilities, onset_threshold):
    if onset_threshold == 0.60:
        return probabilities
    # Preserve the stock 0.35 end threshold. The mapping is for the
    # proposal gate only. The classifier receives the original scores.
    return [1.0 if score >= onset_threshold else 0.4 if score >= 0.35 else 0.0 for score in probabilities]


def stream_proposals(audio, vad):
    def mapped(_, onset_threshold):
        return remap_probabilities(latest, onset_threshold)

    gates = {name: SophonVoiceBoundaries(partial(mapped, onset_threshold=score), start_ms=start,
                                        draft_silence_ms=64 if rearm == 96 else 192, commit_silence_ms=rearm)
             for name, (start, score, rearm) in POLICIES.items()}
    proposals = {name: [] for name in gates}
    activity = []
    probability = 0.0
    for sequence, step in enumerate(range(0, len(audio), 2 * FRAME)):
        pcm = audio[step:step + 2 * FRAME]
        latest = vad(pcm)
        if latest:
            probability = latest[-1]
        activity.append(probability)
        for name, gate in gates.items():
            proposals[name].extend(event.detected_at_seq + 1 for event in gate.feed(sequence, pcm)
                                   if event.kind == "speech_started")
    return proposals, np.asarray(activity)


def temporal_prefix(frames, stop, onset):
    if not PREFIX_FRAMES <= onset <= stop <= len(frames):
        raise ValueError("a proposal requires a completed causal caller prefix")
    last = frames[stop - PREFIX_FRAMES:stop]
    before = frames[onset - PREFIX_FRAMES:onset]
    baseline = before.mean(axis=0)
    return np.concatenate((last.ravel(), (last - baseline).ravel(), baseline))


def collect(acts, assignments, assets, model, reference):
    rows, excluded = [], Counter()
    samples = {name: {"features": [], "owners": [], "times": []} for name in POLICIES if name != "stock_128ms"}
    for row, actor, floor, label_end in annotated_clips(acts, assignments, assets, excluded):
        original = reference.get(row["act_id"])
        identity = (sha256(actor).hexdigest(), sha256(floor).hexdigest(),
                    assignments[row["meeting"]], row["label"] == "floor_grab")
        if original is None or identity != (original["caller_pcm_sha256"], original["floor_pcm_sha256"],
                                            original["split"], original["target"]):
            raise ValueError("onset evaluation changed the pinned audio cohort")
        proposals, activity = stream_proposals(actor, SileroSpeechProbability(model))
        frames = np.column_stack((series(actor), activity))
        timings, out_of_window = {}, {}
        for name, steps in proposals.items():
            matched = [step for step in steps if LEAD - TOLERANCE <= step * FRAME <= label_end + TOLERANCE]
            timings[name] = [(step * FRAME - LEAD) * 1000 / RATE for step in matched]
            out_of_window[name] = len(steps) - len(matched)
            if not matched or name not in samples:
                continue
            onset = matched[0]
            for wait in WAIT_MS:
                stop = onset + wait // CAUSAL_FRAME_MS
                if stop <= len(frames):
                    samples[name]["features"].append(temporal_prefix(frames, stop, onset))
                    samples[name]["owners"].append(len(rows))
                    samples[name]["times"].append((stop * FRAME - LEAD) * 1000 / RATE)
        if timings["stock_128ms"][:1] != ([] if original["stock"] is None else [original["stock"]]):
            raise ValueError("the stock streaming onset control changed")
        rows.append({"id": row["act_id"], "meeting": row["meeting"], "split": identity[2], "target": identity[3],
                     "caller_pcm_sha256": identity[0], "floor_pcm_sha256": identity[1],
                     "associated_proposals_ms": timings, "out_of_window_proposals": out_of_window})
    if len(rows) != len(reference) or {row["id"] for row in rows} != set(reference):
        raise ValueError("onset evaluation omitted an event from its reference split")
    return rows, samples, excluded


def fit_policies(rows, samples, reference, output):
    truth = np.asarray([row["target"] for row in rows])
    groups = np.asarray([row["split"] for row in rows])
    fit, calibration = groups == "train", groups == "calibration"
    class_weights = len(rows) / (2 * np.bincount(truth[fit].astype(int)))
    decisions, checkpoints = {}, {}
    for name, batch in samples.items():
        features = np.asarray(batch["features"])
        owners = np.asarray(batch["owners"])
        times = np.asarray(batch["times"])
        fit_windows = fit[owners]
        fit_owners = owners[fit_windows]
        weights = class_weights[truth[fit_owners].astype(int)] / np.bincount(fit_owners, minlength=len(rows))[fit_owners]
        classifier = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=15, min_samples_leaf=20,
                                                     l2_regularization=2, random_state=505)
        classifier.fit(features[fit_windows], truth[fit_owners], sample_weight=weights)
        scores = classifier.decision_function(features)
        peak = np.full(len(rows), -np.inf)
        np.maximum.at(peak, owners, scores)
        cutoff = threshold(peak[calibration], truth[calibration])
        starts = np.full(len(rows), np.inf)
        keep = scores >= cutoff
        np.minimum.at(starts, owners[keep], times[keep])
        decisions[name] = starts
        for owner, time_ms, score in zip(owners, times, scores, strict=True):
            rows[owner].setdefault("classifier_windows", {}).setdefault(name, []).append(
                {"from_annotation_ms": float(time_ms), "logit": float(score)})
        joblib.dump({"model": classifier, "cutoff_logit": cutoff, "proposal": POLICIES[name],
                     "waits_ms": WAIT_MS, "prefix_frames": PREFIX_FRAMES}, output / f"{name}.joblib")
        checkpoints[name] = {"cutoff_logit": cutoff, "training_windows": int(fit_windows.sum())}
        if name == "control_64ms":
            expected = [reference[row["id"]]["decision_ms"]["temporal"] for row in rows]
            measured = [float(value) if np.isfinite(value) else None for value in starts]
            if measured != expected:
                raise ValueError("the caller-only control no longer reproduces the prior event decisions")
    return decisions, checkpoints


def summarize(rows, decision, name):
    positives = [row for row in rows if row["target"]]
    negatives = [row for row in rows if not row["target"]]
    report = {
        "labeled_floor_grabs": len(positives), "labeled_backchannels": len(negatives),
        "floor_grabs_with_proposal": sum(bool(row["associated_proposals_ms"][name]) for row in positives),
        "floor_grabs_with_proposal_from_onset_through_150ms": sum(any(0 <= ms <= 150
            for ms in row["associated_proposals_ms"][name]) for row in positives),
        "backchannels_with_proposal": sum(bool(row["associated_proposals_ms"][name]) for row in negatives),
        "outside_annotation_proposals": sum(row["out_of_window_proposals"][name] for row in rows),
    }
    for label, target, verdict in (
        ("retained", True, lambda ms: ms is not None),
        ("retained_from_onset_through_150ms", True, lambda ms: ms is not None and 0 <= ms <= 150),
        ("false_cuts", False, lambda ms: ms is not None),
    ):
        events = [{"template_cluster": row["meeting"], "passed": verdict(decision[row["id"]])}
                  for row in rows if row["target"] == target]
        report[label] = {"count": sum(event["passed"] for event in events), "denominator": len(events),
                         "meeting_bootstrap_95": cluster_interval(events)}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "split", "inventory", "vad", "prior", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    pins = {key: digest(getattr(args, key)) for key in ("index", "split", "inventory", "vad")}
    prior = json.loads(args.prior.read_text())
    if pins != prior["inputs"]:
        raise ValueError("use the same audio, annotations, speaker split and VAD as the prior comparison")
    reference = {row["id"]: row for row in prior["rows"]}
    acts, assignments = partitions(args.index, args.split)
    rows, samples, excluded = collect(acts, assignments, verified_assets(args.index, args.inventory), args.vad, reference)
    args.out.mkdir(mode=0o700)
    decisions, artifacts = fit_policies(rows, samples, reference, args.out)
    for index, row in enumerate(rows):
        row["decision_ms"] = {name: float(values[index]) if np.isfinite(values[index]) else None
                              for name, values in decisions.items()}
        row["decision_ms"]["stock_128ms"] = next(iter(row["associated_proposals_ms"]["stock_128ms"]), None)
    results = {phase: {name: summarize([row for row in rows if row["split"] == phase],
                                       {row["id"]: row["decision_ms"][name] for row in rows}, name)
                       for name in POLICIES}
               for phase in ("calibration", "test")}
    calibration = results["calibration"]
    eligible = [name for name in decisions
                if calibration[name]["false_cuts"]["count"] <= FALSE_CUT_LIMIT * calibration[name]["false_cuts"]["denominator"]]
    selected = (max(eligible, key=lambda name: (calibration[name]["retained_from_onset_through_150ms"]["count"],
                 calibration[name]["retained"]["count"], -calibration[name]["false_cuts"]["count"])) if eligible else None)
    write_json(args.out / "result.json", {
        "scope": "Offline ICSI speaker-disjoint development on annotation-local headset recordings",
        "annotation_use": "source clips and association of already emitted proposals with annotated acts",
        "inputs": pins, "prior_sha256": digest(args.prior), "proposal_settings": POLICIES,
        "wait_ms": WAIT_MS, "frame_ms": CAUSAL_FRAME_MS, "excluded": excluded,
        "calibration_false_cut_limit": FALSE_CUT_LIMIT, "selected_on_calibration": selected,
        "checkpoints": artifacts, "results": results, "rows": rows,
    })


if __name__ == "__main__":
    main()
