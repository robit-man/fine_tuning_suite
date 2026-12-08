"""Count pinned natural dialogue labels available for barge-in and backchannel research."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


SOURCE = "anyreach-ai/dualturn-otospeech-turn-taking"
SIGNALS = tuple(f"{label}_ch{channel}" for label in ("vad", "bot", "bc") for channel in (0, 1))
CONTEXT_FRAMES = 4


def verify(path: Path, pin: dict) -> None:
    if pin["algorithm"] == "git-blob-sha1":
        start = f"blob {pin['bytes']}\0".encode()
        digest = hashlib.sha1(start, usedforsecurity=False)
    elif pin["algorithm"] == "sha256":
        digest = hashlib.sha256()
    else:
        raise ValueError(f"unsupported artifact digest for {path}")
    with path.open("rb") as stream:
        if path.stat().st_size != pin["bytes"] or hashlib.file_digest(stream, lambda: digest).hexdigest() != pin["digest"]:
            raise ValueError(f"pinned artifact changed: {path}")


def label_inventory(bot, backchannel, own_vad, partner_vad) -> dict:
    offsets = np.arange(1, CONTEXT_FRAMES + 1)

    def count(mask):
        event = np.flatnonzero(mask)
        valid = event[event >= CONTEXT_FRAMES]
        prior = partner_vad[valid[:, None] - offsets]
        overlapping = prior[:, 0]
        established = overlapping & (prior.sum(axis=1) >= 2)
        return {
            "events": int(event.size),
            "events_without_full_prior": int(event.size - valid.size),
            "partner_active_previous_frame": int(overlapping.sum()),
            "partner_active_previous_frame_and_half_of_prior_window": int(established.sum()),
            "self_inactive_before_onset_with_established_partner": int((established & ~own_vad[valid - 1]).sum()),
            "self_vad_active_at_label": int(own_vad[event].sum()),
        }

    return {"begin_turn": count(bot & ~backchannel), "backchannel": count(backchannel & ~bot),
            "conflicting_same_frame": int((bot & backchannel).sum())}


def scan(root: Path, intake: Path) -> dict:
    with (root / "SNAPSHOT.json").open("rb") as stream:
        snapshot = json.load(stream)
    if snapshot["repo"] != SOURCE:
        raise ValueError(f"expected {SOURCE}")
    files = {entry["path"]: entry for entry in snapshot["files"]}
    verify(root / "splits.json", files["splits.json"])
    assignments = json.loads((root / "splits.json").read_text())["splits"]
    alignment = json.loads(intake.read_text())["oto_alignment"]
    report = {
        "scope": "Label inventory at known event boundaries. Counts do not measure detection, intent or barge-in.",
        "dataset": SOURCE, "revision": snapshot["revision"],
        "snapshot_sha256": hashlib.sha256((root / "SNAPSHOT.json").read_bytes()).hexdigest(),
        "intake_sha256": hashlib.sha256(intake.read_bytes()).hexdigest(),
        "event_frame_ms": 80, "prior_window_ms": 80 * CONTEXT_FRAMES, "splits": {},
    }
    columns = ["session_id", "num_frames", *SIGNALS]
    seen = set()
    for split in ("train", "val", "test"):
        counts = {label: Counter() for label in ("begin_turn", "backchannel")}
        sessions = set()
        conflicts = 0
        shards = sorted(name for name in files if name.startswith(f"data/{split}-") and name.endswith(".parquet"))
        for name in shards:
            shard = root / name
            verify(shard, files[name])
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=1, columns=columns):
                session = batch["session_id"][0].as_py()
                frames = batch["num_frames"][0].as_py()
                if session in seen or assignments[session] != split:
                    raise ValueError("reused session or unexpected split")
                seen.add(session)
                sessions.add(session)
                vectors = {}
                for signal in SIGNALS:
                    values = batch[signal][0].values.to_numpy()
                    if values.size != frames or not np.isin(values, (0, 1)).all():
                        raise ValueError(f"invalid binary frame labels: {signal}")
                    vectors[signal] = values.astype(bool)
                for channel in (0, 1):
                    result = label_inventory(vectors[f"bot_ch{channel}"], vectors[f"bc_ch{channel}"],
                                             vectors[f"vad_ch{channel}"], vectors[f"vad_ch{1 - channel}"])
                    conflicts += result["conflicting_same_frame"]
                    for label, values in counts.items():
                        values.update(result[label])
        expected = {session for session, assigned in assignments.items() if assigned == split}
        missing = len(expected - sessions)
        if (len(sessions) != alignment["sessions_by_split"][split] or
                missing != alignment["registry_entries_without_features"].get(split, 0)):
            raise ValueError(f"incomplete inventory for {split}")
        report["splits"][split] = {"sessions": len(sessions), "shards": len(shards),
                                   "registry_entries_without_features": missing,
                                   "conflicting_same_frame": conflicts, **counts}
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("intake", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = scan(args.snapshot, args.intake)
    with args.out.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
