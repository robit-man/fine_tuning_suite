"""Freeze a fresh weak-label stress corpus from the admitted original training shard."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory
import wave

import pyarrow.parquet as pq

from audit_opening_breath import digest, read_pinned, words, write_json
from training_suite.training.sophon_voice.data import transcript_digest


def order(key):
    return sha256(f"lexical-stress-expanded-v1/{key}".encode()).hexdigest()


def register(work, reference, fit_per_position, held_per_position):
    work = work.resolve()
    if work.exists():
        raise FileExistsError(work)
    previous = json.loads(reference.read_bytes())
    corpus = Path(previous["corpus"]["path"])
    manifest = read_pinned(corpus, previous["corpus"]["sha256"])
    readmission = read_pinned(Path(previous["readmission"]["path"]), previous["readmission"]["sha256"])
    if readmission["manifest_sha256"] != previous["corpus"]["sha256"]:
        raise ValueError("The source no longer matches the admitted corpus")
    source_metadata = manifest["sources"]["OpenSLR/SLR141-LibriTTS-R"]
    source_artifact = next(item for item in source_metadata["artifacts"] if item["path"] == "source/train.parquet")
    shard = corpus.parent / source_artifact["path"]
    if digest(shard) != source_artifact["sha256"]:
        raise ValueError("The original publisher training shard changed")
    dictionary = Path(previous["lexicon"]["path"])
    if digest(dictionary) != previous["lexicon"]["sha256"]:
        raise ValueError("The pronunciation dictionary changed")
    lexicon = defaultdict(set)
    for line in dictionary.read_text().splitlines():
        fields = line.split(" #", 1)[0].split()
        if len(fields) > 1 and not fields[0].startswith(("#", ";")):
            lexicon[re.sub(r"\(\d+\)$", "", fields[0])].add(tuple(fields[1:]))
    old_words = {row["focus"] for row in previous["cases"]}
    curated_ids = {row["id"] for row in manifest["samples"]}
    reader_splits = {row["speaker"]: row["split"] for row in previous["cases"]}
    prior_reads = [row for row in previous["cases"] if row["split"] in ("fit", "held")]
    for split in ("fit", "held"):
        if not any(row["split"] == split for row in prior_reads):
            raise ValueError("The source registration requires calibration and held readers")
    if any(reader_splits[row["speaker"]] != row["split"] for row in prior_reads):
        raise ValueError("A previously registered reader crosses stress splits")
    curated_scripts = {transcript_digest(row["text_verbatim"]) for row in manifest["samples"]}

    table = pq.ParquetFile(shard)
    candidates = defaultdict(list)
    for batch in table.iter_batches(batch_size=24, columns=["id", "speaker_id", "chapter_id", "text_normalized", "audio"]):
        for original in batch.to_pylist():
            key = str(original["id"])
            if key in curated_ids:
                continue
            reader = f"libritts-r:{original['speaker_id']}"
            split = reader_splits.get(reader)
            text = original["text_normalized"]
            if split not in ("fit", "held") or transcript_digest(text) in curated_scripts:
                continue
            terms = words(text)
            if len(terms) < 6:
                continue
            picks = []
            for index in range(2, len(terms) - 2):
                word = terms[index]
                variants = lexicon[word]
                if not word.isalpha() or word in old_words or terms.count(word) != 1 or len(variants) != 1:
                    continue
                phones = next(iter(variants))
                vowels = [(i, phone[-1]) for i, phone in enumerate(phones) if phone[-1:] in ("0", "1", "2")]
                if len(vowels) == 2 and {level for _, level in vowels} == {"0", "1"}:
                    picks.append((index, word, [phone.rstrip("012") for phone in phones],
                                  [i for i, _ in vowels], int(vowels[1][1] == "1")))
            if not picks:
                continue
            raw = original["audio"]["bytes"]
            with wave.open(BytesIO(raw), "rb") as stream:
                samples = stream.getnframes()
                if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (24000, 1, 2):
                    continue
                if not 48_000 < samples <= 192_000:
                    continue
            for index, word, phones, intervals, label in picks:
                candidates[split, label].append({
                    "case": key, "speaker": reader, "chapter": str(original["chapter_id"]), "text": text,
                    "offset": index, "focus": word, "phones": phones, "vowels": intervals,
                    "primary": label, "split": split, "samples": samples,
                })
    counts = {"fit": fit_per_position, "held": held_per_position}
    selected = []
    used_clips = set()
    used_words = set(old_words)
    used_scripts = set()
    readers = Counter()
    for split in ("held", "fit"):
        for label in (1, 0):
            remaining = candidates[split, label]
            count = counts[split]
            for _ in range(count):
                choices = [row for row in remaining if row["case"] not in used_clips and row["focus"] not in used_words
                           and transcript_digest(row["text"]) not in used_scripts]
                if not choices:
                    raise ValueError(f"The original shard cannot fill {split} stress position {label + 1}")
                row = min(choices, key=lambda item: (readers[split, label, item["speaker"]],
                                                     order(item["case"] + "/" + item["focus"])))
                readers[split, label, row["speaker"]] += 1
                used_clips.add(row["case"])
                used_words.add(row["focus"])
                used_scripts.add(transcript_digest(row["text"]))
                selected.append(row)
            print(f"{split} stress position {label + 1}: {count} fresh recordings", flush=True)

    if not len(selected) == len(used_clips) == len(used_words - old_words) == len(used_scripts):
        raise ValueError("Stress recordings, focus words and scripts must be distinct")
    fit_readers = {row["speaker"] for row in selected if row["split"] == "fit"}
    held_readers = {row["speaker"] for row in selected if row["split"] == "held"}
    if not fit_readers.isdisjoint(held_readers):
        raise ValueError("Calibration and held recordings must use distinct readers")
    by_id = {row["case"]: row for row in selected}
    with TemporaryDirectory(prefix=".lexical-stress-", dir=work.parent) as temp:
        staging = Path(temp) / "registration"
        staging.mkdir(mode=0o700)
        audio = staging / "audio"
        audio.mkdir(mode=0o700)
        for batch in table.iter_batches(batch_size=24, columns=["id", "audio"]):
            for original in batch.to_pylist():
                if str(original["id"]) in by_id:
                    row = by_id[str(original["id"])]
                    filename = f"{row['case']}.wav"
                    path = audio / filename
                    path.write_bytes(original["audio"]["bytes"])
                    row.update(file=str(work / "audio" / filename), sha256=digest(path))
        if any("sha256" not in row for row in selected):
            raise ValueError("The source audio is incomplete")
        write_json(staging / "registration.json", {
            "scope": "Fresh original publisher-train speech with dictionary-expected lexical stress",
            "corpus": previous["corpus"], "lexicon": previous["lexicon"], "teacher": previous["teacher"],
            "readmission": previous["readmission"], "publisher_train": {**source_artifact, "revision": source_metadata["revision"]},
            "previous_registration_sha256": digest(reference),
            "excluded_curated_recordings": len(curated_ids), "excluded_previous_focus_words": len(old_words),
            "method": "Keep the prior reader partitions, hold out new words and recordings, and compare level with level plus vowel posterior support.",
            "cases": selected,
        })
        write_json(staging / "ctc-input.json", {"review": [
            {"parent": row["case"], "annotation": row["text"], "review_stratum": row["split"],
             "speaker": row["speaker"], "playback": {"file": row["file"], "sha256": row["sha256"]}}
            for row in selected]})
        staging.rename(work)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--previous-registration", type=Path, required=True)
    cli.add_argument("--fit-per-position", type=int, default=24)
    cli.add_argument("--held-per-position", type=int, default=20)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.fit_per_position < 1 or args.held_per_position < 1:
        cli.error("each split needs a positive number of recordings per stress position")
    register(args.out, args.previous_registration, args.fit_per_position, args.held_per_position)
