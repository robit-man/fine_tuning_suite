"""Freeze an unseen waveform panel for the word-aligned Talker comparison."""

import argparse
from collections import defaultdict, deque
from hashlib import sha256
from pathlib import Path
from random import Random

from audit_opening_breath import digest, read_pinned, words, write_json
from training_suite.sophon_speech import MARKUP, validate_speech_text
from training_suite.training.sophon_voice.latent_targets import read_panel


LEVELS = ("plain", "marked", "more-marked")
ARMS = ("stock", "duration-anchored", "word-anchored")


def visible(text):
    return tuple(words(MARKUP.sub("", text)))


def excluded_texts(index):
    blocked = set()
    for source in index:
        raw = read_pinned(Path(source["path"]), source["sha256"])
        if source["kind"] == "capture":
            texts = (row["tagged_text"] for row in raw["rows"])
        elif source["kind"] == "native-panel":
            texts = (row[2] for row in raw)
        elif source["kind"] == "text-field-panel":
            texts = (row[source["text_field"]] for row in raw)
        else:
            raise ValueError(f"unsupported exclusion kind {source['kind']}")
        blocked.update(visible(text) for text in texts)
    return blocked


def development_rows(corpus, corpus_path, blocked, count, seed):
    train_speakers = {row["speaker_id"] for row in corpus["samples"] if row["split"] == "train"}
    queues = defaultdict(list)
    for row in corpus["samples"]:
        if row["split"] != "dev" or row["speaker_id"] in train_speakers or row["language"] != "en":
            continue
        text = row["text_verbatim"]
        duration = row["audio"]["frames"] / 24_000
        if not 2 <= duration <= 9 or not 5 <= len(visible(text)) <= 28 or visible(text) in blocked:
            continue
        try:
            validate_speech_text(text)
        except ValueError:
            continue
        queues[row["speaker_id"]].append(row)
    rng = Random(seed)
    order = deque(sorted(queues))
    for records in queues.values():
        rng.shuffle(records)
    selected = []
    while order and len(selected) < count:
        speaker = order.popleft()
        row = queues[speaker].pop()
        if queues[speaker]:
            order.append(speaker)
        key = visible(row["text_verbatim"])
        if key in blocked:
            continue
        path = (corpus_path.parent / row["audio"]["path"]).resolve(strict=True)
        if not path.is_relative_to(corpus_path.parent.resolve()) or digest(path) != row["audio"]["sha256"]:
            raise ValueError(f"changed held-out source audio for {row['id']}")
        blocked.add(key)
        selected.append(row)
    if len(selected) != count:
        raise ValueError(f"only {len(selected)} fresh development lines meet the registration rules")
    return selected


def prepare(args):
    corpus = read_pinned(args.corpus, args.corpus_sha256)
    controls = read_pinned(args.controls, args.controls_sha256)
    exclusions = read_pinned(args.exclusions, args.exclusions_sha256)
    if corpus["lane"] != "deployable" or not exclusions or not controls:
        raise ValueError("a panel requires admitted source audio, independent controls, and exclusion evidence")
    blocked = excluded_texts(exclusions)
    blocked.update(visible(row["text_verbatim"]) for row in corpus["samples"] if row["split"] == "train")
    dev = development_rows(corpus, args.corpus, blocked, args.count, args.seed)
    speaker_sources, development_ids, panel = {}, [], []
    for index, row in enumerate(dev, 1):
        identifier = f"clock-read-{index:03d}"
        panel.append([identifier, "en", row["text_verbatim"]])
        development_ids.append(identifier)
        speaker_sources[identifier] = {"recording_id": row["id"], "speaker": row["speaker_id"],
                                       "session": row["session_id"], "audio_sha256": row["audio"]["sha256"]}
    delivery_controls, fixed_ids, cues = {}, [], {}
    for item in controls:
        control = item["id"]
        plain_text = visible(item["plain"])
        if not plain_text or plain_text in blocked or any(visible(item[level]) != plain_text for level in LEVELS):
            raise ValueError(f"delivery control overlaps prior text or changes words: {control}")
        blocked.add(plain_text)
        delivery_controls[control] = []
        cues[control] = item["listener_cue"]
        for level in LEVELS:
            identifier = f"clock-{control}-{level}"
            panel.append([identifier, "en", item[level]])
            fixed_ids.append(identifier)
            delivery_controls[control].append({"id": identifier, "level": level})
    Random(args.seed + 1).shuffle(panel)
    args.out.mkdir(mode=0o700)
    raw = args.out / "panel.json"
    write_json(raw, panel)
    panel_sha = digest(raw)
    read_panel(raw, panel_sha)
    write_json(args.out / "cohorts.json", {
        "scope": "Unseen component-level free speech, stock and matched rehearsal-trained projections",
        "arms": ARMS, "seed": args.seed, "panel_sha256": panel_sha, "corpus_sha256": args.corpus_sha256,
        "controls_sha256": args.controls_sha256, "exclusions_sha256": args.exclusions_sha256,
        "development_lexical_ids": development_ids, "fixed_word_playback_ids": fixed_ids,
        "delivery_controls": delivery_controls, "listener_cues": cues, "speaker_sources": speaker_sources,
        "text_identity_sha256": {identifier: sha256(" ".join(visible(text)).encode()).hexdigest()
                                 for identifier, _, text in panel},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("corpus", "controls", "exclusions"):
        parser.add_argument(f"--{name}", required=True, type=Path)
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    if not 1 <= args.count <= 100:
        parser.error("expected between 1 and 100 unseen read-speech lines")
    prepare(args)
