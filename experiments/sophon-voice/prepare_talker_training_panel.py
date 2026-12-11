"""Freeze matched human text and independent enrollment for a Talker training pilot."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

from hift_reference_oracle import sha256, verify
from training_suite.sophon_speech import validate_speech_text


def prepare(args):
    cache = args.frontend
    admission = json.loads((cache / "contract.json").read_bytes())
    verify(args.corpus, admission["admission"]["manifest_sha256"])
    manifest = {row["id"]: row for row in json.loads(args.corpus.read_bytes())["samples"]}
    dev_speakers = {json.loads(line)["speaker_id"] for line in (cache / "dev.jsonl").read_text().splitlines()}
    groups = defaultdict(lambda: defaultdict(list))
    for line in (cache / "train.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["split"] != "train" or row["speaker_id"] in dev_speakers:
            raise ValueError("training and development speakers overlap")
        if "rejected" in row:
            continue
        original = manifest[row["id"]]
        identity = (row["speaker_id"], row["session_id"], row["wav_sha256"], row["split"])
        if identity != (original["speaker_id"], original["session_id"], original["audio"]["sha256"], original["split"]):
            raise ValueError("cached audio metadata changed")
        verify(cache / row["feature_file"], row["feature_sha256"])
        groups[row["speaker_id"]][row["session_id"]].append(row)

    panel, links, omitted, unsupported_text = [], [], [], []
    for speaker, chapters in sorted(groups.items()):
        if len(chapters) < 2:
            omitted.append(speaker)
            continue
        chapter, clips = min(chapters.items(), key=lambda item: (-len(item[1]), item[0]))
        refs = sorted(clips, key=lambda row: row["wav_sha256"])[:3]
        if len(refs) != 3:
            omitted.append(speaker)
            continue
        enrollment_text = {manifest[ref["id"]]["text_verbatim"].casefold() for ref in refs}
        targets = sorted((row for key, part in chapters.items() if key != chapter for row in part
                          if manifest[row["id"]]["text_verbatim"].casefold() not in enrollment_text),
                         key=lambda row: row["wav_sha256"])
        eligible = []
        for row in targets:
            try:
                validate_speech_text(manifest[row["id"]]["text_verbatim"])
            except ValueError:
                unsupported_text.append(row["id"])
                continue
            eligible.append(row)
        targets = eligible
        if not targets:
            omitted.append(speaker)
            continue
        selected = []
        for low, high in ((2, 3.5), (3.5, 5), (5, 8), (8, 12.01)):
            row = next((row for row in targets if low <= row["seconds"] < high), None)
            if row is not None:
                selected.append(row)
        selected.extend([row for row in targets if row not in selected][:args.per_speaker - len(selected)])
        for row in selected:
            identifier = f"train-human-{len(panel) + 1:03}"
            text = manifest[row["id"]]["text_verbatim"]
            panel.append([identifier, "en", text])
            links.append({"id": identifier, "source_id": row["id"], "speaker": speaker, "split": "train",
                          "words_sha256": hashlib.sha256(text.encode()).hexdigest(), "human_wav_sha256": row["wav_sha256"],
                          "seconds": row["seconds"], "target_chapter": row["session_id"],
                          "enrollment_chapter": chapter, "enrollment": [ref["id"] for ref in refs]})
    if not panel:
        raise ValueError("no same-speaker targets have a separate enrollment chapter")
    args.out.mkdir(mode=0o700)
    (args.out / "panel.json").write_text(json.dumps(panel, indent=2, ensure_ascii=False) + "\n")
    (args.out / "paired-sources.json").write_text(json.dumps(links, indent=2) + "\n")
    report = {"scope": "training-only matched Talker text and held-out-chapter enrollment",
              "training_cases": len(links), "training_speakers": len({row["speaker"] for row in links}),
              "development_speakers_excluded": len(dev_speakers), "omitted_speakers": omitted,
              "unsupported_text_sources": unsupported_text,
              "audio_seconds": sum(row["seconds"] for row in links), "corpus_sha256": sha256(args.corpus),
              "frontend_train_sha256": sha256(cache / "train.jsonl"), "frontend_dev_sha256": sha256(cache / "dev.jsonl"),
              "panel_sha256": sha256(args.out / "panel.json"), "links_sha256": sha256(args.out / "paired-sources.json")}
    (args.out / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("frontend", "corpus", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--per-speaker", type=int, default=4,
                        help="Maximum target utterances per speaker, after filling the four duration ranges")
    args = parser.parse_args()
    if args.per_speaker < 4:
        parser.error("at least four target utterances per speaker must be allowed for the duration ranges")
    prepare(args)


if __name__ == "__main__":
    main()
