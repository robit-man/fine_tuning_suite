"""Verify staged Basis audio, timed annotations and same-line delivery groups."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from urllib.parse import urlsplit


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def load_preview(folder):
    inventory = folder / "PREVIEWS.json"
    metadata = folder / "PUBLISHER_METADATA.json"
    assets = {}
    for item in read(inventory)["assets"]:
        name, url = item["path"], item["url"]
        path = (folder / name).resolve(strict=True)
        if (Path(name).name != name or path.parent != folder or name != Path(urlsplit(url).path).name
                or url in assets or sha(path) != item["sha256"] or path.stat().st_size != item["bytes"]):
            raise ValueError(f"invalid or changed preview asset: {name}")
        assets[item["url"]] = item
    return read(metadata), assets, {"inventory_sha256": sha(inventory), "metadata_sha256": sha(metadata)}


def conversations(folder):
    metadata, assets, pins = load_preview(folder)
    clips = []
    for item in metadata["samples"]:
        audio = assets[item["audioUrl"]]
        segment = assets[item["segmentUrl"]]
        annotations = read(folder / segment["path"])
        start, end = item["moment"]["start"], item["moment"]["end"]
        if annotations["lang"] != item["lang"] or not 0 <= start < end <= audio["duration_s"]:
            raise ValueError(f"preview timing or locale disagrees with the media: {audio['path']}")
        origin, family, *_ = item["leaf"].split(":")
        # Count human-voted target moments separately from machine labels in the same clip.
        votes = item.get("votes") or {}
        with_human_votes = origin == "h" and bool(votes)
        if with_human_votes and not any(label["id"].startswith("h") and abs(label["s"] - start) <= 0.025
                                        and abs(label["e"] - end) <= 0.025 for label in annotations["labels"]):
            raise ValueError(f"human votes do not match the published clip timeline: {audio['path']}")
        clips.append({"language": item["lang"], "group": annotations["room_id"], "label": item["leaf"],
                      "family": family, "human_voted_target": with_human_votes, "votes": votes,
                      "start_s": start, "end_s": end, "duration_s": audio["duration_s"],
                      "audio": audio["path"], "audio_sha256": audio["sha256"],
                      "timeline_sha256": segment["sha256"]})
    english = [clip for clip in clips if clip["language"] == "en"]
    human = [clip for clip in english if clip["human_voted_target"]]
    return {**pins, "clip_count": len(clips), "english_count": len(english),
            "english_seconds_in_preview_clips": round(sum(clip["duration_s"] for clip in english), 3),
            "english_provider_groups": len({clip["group"] for clip in english}),
            "english_human_voted_targets": len(human),
            "english_human_voted_families": dict(Counter(clip["family"] for clip in human)),
            "english_target_vote_disagreements": sum(len(clip["votes"]) > 1 for clip in human),
            "english_clips": english}


def emotions(folder):
    metadata, assets, pins = load_preview(folder)
    by_path = {urlsplit(url).path: item for url, item in assets.items()}
    english = []
    for item in metadata["items"]:
        if item["language"] != "en":
            continue
        group = []
        for level in item["levels"]:
            asset = by_path[level["audio"]]
            group.append({"level": level["level"], "audio": asset["path"], "sha256": asset["sha256"],
                          "duration_s": asset["duration_s"]})
        if sorted(clip["level"] for clip in group) != list(range(1, item["level_count"] + 1)):
            raise ValueError(f"incomplete preview intensity series: {item['id']}")
        english.append({"series_id": item["id"], "target": item["target"], "levels": group})
    return {**pins, "clip_count": len(assets), "english_clip_count": sum(len(row["levels"]) for row in english),
            "complete_english_series_count": len(english), "english_series": english}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previews", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    previews = args.previews.resolve(strict=True)
    report = {"scope": "noncommercial preview coverage; no training or qualification",
              "conversations": conversations(previews / "basis-conversations-1500"),
              "emotions": emotions(previews / "basis-global-emotions")}
    descriptor = os.open(args.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
