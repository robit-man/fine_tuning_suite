"""Compare caller-only features for deciding whether to yield during known overlapping onsets."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from audit_dualturn_floor_overlap import CONTEXT_FRAMES, SIGNALS, SOURCE, verify


DELAYS_MS = (160, 240, 320)
FRAME_MS = 80
BACKCHANNEL_CUT_LIMIT = 0.05


def snapshot(root, repo):
    manifest = json.loads((root / "SNAPSHOT.json").read_text())
    if manifest["repo"] != repo:
        raise ValueError(f"expected {repo}")
    pins = {item["path"]: item for item in manifest["files"]}
    verify(root / "splits.json", pins["splits.json"])
    assignments = json.loads((root / "splits.json").read_text())["splits"]
    return manifest["revision"], pins, assignments


def sample_onsets(bot, backchannel, caller, partner):
    onset = np.flatnonzero(bot ^ backchannel)
    # Retain only complete matched prefixes, an incoming speech start, and an active partner.
    onset = onset[(onset >= CONTEXT_FRAMES) & (onset + DELAYS_MS[-1] // FRAME_MS <= len(caller))]
    prior = partner[onset[:, None] - np.arange(1, CONTEXT_FRAMES + 1)]
    overlap = prior[:, 0] & (prior.sum(axis=1) >= 2) & ~caller[onset - 1] & caller[onset]
    return onset[overlap]


def collect(dual, mel, dual_pins, mel_pins, assignments, alignment):
    outputs = {}
    for split in ("train", "val", "test"):
        results = defaultdict(list)
        sessions = set()
        for name, pin in sorted(dual_pins.items()):
            if not name.startswith(f"data/{split}-") or not name.endswith(".parquet"):
                continue
            shard = dual / name
            verify(shard, pin)
            columns = ["session_id", "num_frames", *SIGNALS]
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=1, columns=columns):
                session = batch["session_id"][0].as_py()
                frames = batch["num_frames"][0].as_py()
                if session in sessions or assignments[session] != split:
                    raise ValueError("reused session or incorrect split")
                sessions.add(session)
                vad = [batch[f"vad_ch{ch}"][0].values.to_numpy().astype(bool) for ch in (0, 1)]
                for channel in (0, 1):
                    bot = batch[f"bot_ch{channel}"][0].values.to_numpy().astype(bool)
                    backchannel = batch[f"bc_ch{channel}"][0].values.to_numpy().astype(bool)
                    caller, partner = vad[channel], vad[1 - channel]
                    onsets = sample_onsets(bot, backchannel, caller, partner)
                    if not onsets.size:
                        continue
                    feature_name = f"sessions/{session}/mel_ch{channel}.npy"
                    verify(mel / feature_name, mel_pins[feature_name])
                    features = np.load(mel / feature_name, mmap_mode="r", allow_pickle=False)
                    if features.shape != (frames, 512) or features.dtype != np.float16:
                        raise ValueError("expected MelTurn frames aligned with DualTurn")
                    results["labels"].append(bot[onsets])
                    prior = caller[onsets[:, None] - np.arange(1, CONTEXT_FRAMES + 1)]
                    for delay in DELAYS_MS:
                        # Withhold the newest 80 ms frame. The publisher's exact spectral window
                        # support is unverified, so the result is a feature-clock diagnostic.
                        points = onsets[:, None] + np.arange(delay // FRAME_MS - 1)
                        activity = np.column_stack((prior, caller[points]))
                        acoustic = features[points].mean(axis=1, dtype=np.float32)
                        results[(delay, "vad")].append(activity)
                        results[(delay, "vad_mel")].append(np.column_stack((activity, acoustic)))
        if len(sessions) != alignment["sessions_by_split"][split]:
            raise ValueError(f"wrong materialized split size: {split}")
        outputs[split] = ({key: np.concatenate(rows) for key, rows in results.items()}, len(sessions))
    return outputs


def evaluate(scores, labels, cutoff):
    cut = scores >= cutoff
    return {
        "begin_turn_cuts": int(cut[labels].sum()),
        "begin_turn_count": int(labels.sum()),
        "backchannel_false_cuts": int(cut[~labels].sum()),
        "backchannel_count": int((~labels).sum()),
        "begin_turn_recall": float(cut[labels].mean()),
        "backchannel_false_cut_rate": float(cut[~labels].mean()),
        "auc": float(roc_auc_score(labels, scores)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dualturn", type=Path)
    parser.add_argument("melturn", type=Path)
    parser.add_argument("intake", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    dual_rev, dual_pins, assignments = snapshot(args.dualturn, SOURCE)
    mel_rev, mel_pins, mel_assignments = snapshot(args.melturn, "RootAccess4Life/melturn-otospeech")
    if assignments != mel_assignments:
        raise ValueError("MelTurn and DualTurn split registries differ")
    verify(args.melturn / "mel_stats_sources.json", mel_pins["mel_stats_sources.json"])
    normalization_sessions = json.loads((args.melturn / "mel_stats_sources.json").read_text())["sessions"]
    if not normalization_sessions or any(assignments[session] != "train" for session in normalization_sessions):
        raise ValueError("nontraining sessions in acoustic normalization")
    alignment = json.loads(args.intake.read_text())["oto_alignment"]
    if not alignment["matching_mel_and_mimi_frame_counts"] or not alignment["matching_dualturn_vad"]:
        raise ValueError("need verified channel and frame alignment")
    splits = collect(args.dualturn, args.melturn, dual_pins, mel_pins, assignments, alignment)
    train, validation, test = (splits[name][0] for name in ("train", "val", "test"))
    result = {
        "scope": "Offline known-onset comparison with corpus labels and published features. "
                 "No raw PCM feature-support verification, echo test, or deployment qualification.",
        "dualturn_revision": dual_rev, "melturn_revision": mel_rev,
        "validation_false_cut_limit": BACKCHANNEL_CUT_LIMIT, "feature_frame_guard_ms": FRAME_MS,
        "sessions": {name: data[1] for name, data in splits.items()}, "results": {},
    }
    for delay in DELAYS_MS:
        for view in ("vad", "vad_mel"):
            selector = (delay, view)
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, class_weight="balanced"))
            model.fit(train[selector], train["labels"])
            val_scores = model.decision_function(validation[selector])
            negatives = np.sort(val_scores[~validation["labels"]])
            allowed = int(len(negatives) * BACKCHANNEL_CUT_LIMIT)
            cutoff = float(np.nextafter(negatives[-allowed - 1], np.inf))
            result["results"][f"{delay}ms/{view}"] = {
                "cutoff": cutoff, "validation": evaluate(val_scores, validation["labels"], cutoff),
                "test": evaluate(model.decision_function(test[selector]), test["labels"], cutoff),
            }
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
