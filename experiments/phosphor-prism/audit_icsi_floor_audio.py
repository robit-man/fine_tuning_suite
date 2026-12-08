"""Replay the frozen Egg onset gate on raw ICSI floor grabs and backchannels."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import wave

from audit_ami_backchannels import LEAD, RATE, TAIL, digest, score_window, summarize


def verified_assets(index, inventory_file):
    inventory = json.loads(inventory_file.read_text())
    if inventory["license"] != "CC-BY-4.0" or inventory["annotations_sha256"] != digest(index):
        raise ValueError("headset acquisition is not pinned to this MRDA annotation inventory")
    assets = {}
    for record in inventory["tracks"]:
        source = inventory_file.parent / record["sph"]
        path = inventory_file.parent / record["path"]
        key = record["meeting"], record["channel"]
        if (key in assets or not path.is_file() or digest(source) != record["sph_sha256"]
                or digest(path) != record["sha256"]):
            raise ValueError(f"duplicate or changed ICSI signal: {key}")
        assets[key] = (path, record["frames"])
    return assets


def prepare(index, assets, vad):
    inventory = json.loads(index.read_text())
    meetings = sorted({meeting for meeting, _ in assets})
    participants = set()
    for meeting in meetings:
        current = set(inventory["meetings"][meeting]["speaker_ids"])
        if participants & current:
            raise ValueError("the selected meetings have repeated speaker identities")
        participants.update(current)
    counts = Counter()
    results = []
    for row in inventory["rows"]:
        if row["meeting"] not in meetings:
            continue
        path, total = assets[row["meeting"], row["channel"]]
        start, end = round(row["start_s"] * RATE), round(row["end_s"] * RATE)
        origin = start - LEAD
        if origin < 0 or start + TAIL > total:
            counts["outside_complete_headset_window"] += 1
            continue
        with wave.open(str(path), "rb") as headset:
            if headset.getparams()[:3] != (1, 2, RATE) or headset.getnframes() != total:
                raise ValueError(f"ICSI headset dimensions differ from its receipt: {path.name}")
            headset.setpos(origin)
            audio = headset.readframes(LEAD + TAIL)
        if len(audio) != 2 * (LEAD + TAIL):
            raise ValueError(f"truncated headset audio: {path.name}")
        boundary = score_window(audio, vad, LEAD, min(end - origin, LEAD + TAIL))
        other_channels = row["other_channels"]
        results.append({**row, "window_start": origin, "window_sha256": sha256(audio).hexdigest(), "boundary": boundary,
                        "actor_channel": row["channel"],
                        "other_channel": other_channels[0] if len(other_channels) == 1 else None})
    return meetings, len(participants), results, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("index", "inventory", "vad", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    assets = verified_assets(args.index, args.inventory)
    meetings, speakers, rows, excluded = prepare(args.index, assets, args.vad)
    result = {
        "scope": "Offline source headsets and publisher-labeled MRDA acts with a recent partner act. "
                 "Counts measure onset decisions and do not measure echo cancellation, live audio interruption, or recovery.",
        "source_annotation_index_sha256": digest(args.index),
        "headset_inventory_sha256": digest(args.inventory),
        "silero_sha256": digest(args.vad),
        "meetings": meetings,
        "distinct_speakers": speakers,
        "excluded": excluded,
        "outcomes": summarize(rows),
        "rows": rows,
    }
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
