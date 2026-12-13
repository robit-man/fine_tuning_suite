"""Find naturally occurring same-reader pronunciation contrasts for waveform review."""

from argparse import ArgumentParser
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import re

from huggingface_hub import HfApi, HfFileSystem
from huggingface_hub.hf_api import RepoFile
import pyarrow.parquet as pq

from audit_opening_breath import digest, read_pinned, words, write_json
from training_suite.training.sophon_voice.data import transcript_digest


TRAINING_SPLITS = {"train.clean.100": 18, "train.clean.360": 62, "train.other.500": 103}
FAMILIES = """abstract attribute conduct conflict console content contest contract contrast convert
              decrease desert digest extract import increase insult object permit present produce
              progress project protest rebel record refuse reject subject suspect""".split()
DETERMINERS = frozenset("a an the this that each every his her their my our no your its any some such".split())
OBJECTS = DETERMINERS | frozenset("it them him me us herself himself themselves yourself".split())
SUBJECTS = frozenset("i you we they should could would must can may might will shall".split())
NOUN_FOLLOWERS = frozenset("of for to with from in on as at and was is has had that which nor by after before or but".split())


def pronunciations(path):
    output = defaultdict(lambda: defaultdict(set))
    for line in path.read_text().splitlines():
        fields = line.split(" #", 1)[0].split()
        if len(fields) < 2:
            continue
        word = re.sub(r"\(\d+\)$", "", fields[0])
        if word not in FAMILIES:
            continue
        phones = fields[1:]
        stresses = [phone[-1] for phone in phones if phone[-1:] in ("0", "1", "2")]
        if len(stresses) == 2 and stresses.count("1") == 1:
            output[word][stresses.index("1")].add(tuple(phones))
    contrasted = {}
    for word, roles in output.items():
        if len(roles) != 2:
            continue
        segments = {tuple(p.rstrip("012") for p in variant) for variant in roles[0] | roles[1]}
        if len(segments) > 1:
            contrasted[word] = [sorted(roles[0]), sorted(roles[1])]
    return contrasted


def suggestions(text, lexicon):
    terms = words(text)
    for offset in range(2, len(terms) - 2):
        word = terms[offset]
        if word not in lexicon or terms.count(word) != 1:
            continue
        before, after = terms[offset - 1], terms[offset + 1]
        if before in DETERMINERS and after in NOUN_FOLLOWERS:
            yield offset, word, "noun"
        elif (before == "to" or before in SUBJECTS) and after in OBJECTS:
            yield offset, word, "verb"
        else:
            yield offset, word, "unclassified"


def scan_shard(fs, repository, revision, artifact, local, lexicon, excluded):
    path = artifact["path"]
    remote = f"datasets/{repository}@{revision}/{path}"
    if artifact["sha256"] == local["sha256"]:
        stream = local["path"].open("rb")
    else:
        stream = fs.open(remote, "rb", cache_type="none", size=artifact["size"])
    observations = []
    with stream:
        table = pq.ParquetFile(stream, pre_buffer=True)
        for group in range(table.num_row_groups):
            data = table.read_row_group(group, columns=["id", "speaker_id", "chapter_id", "text_normalized"],
                                        use_threads=False)
            for index, row in enumerate(data.to_pylist()):
                text = row["text_normalized"]
                if str(row["speaker_id"]) in excluded["readers"] or str(row["id"]) in excluded["ids"]:
                    continue
                matches = list(suggestions(text, lexicon))
                if not matches or transcript_digest(text) in excluded["texts"]:
                    continue
                observations.extend({**row, "source": path, "row_group": group, "row_index": index,
                                     "word_offset": offset, "focus": word, "context_role": role}
                                    for offset, word, role in matches)
        return table.metadata.num_rows, observations


def run(reference, reference_sha256, out, *, split="train.clean.100", prior_contexts=None, excluded_families=(),
        all_occurrences=False):
    ref = read_pinned(reference, reference_sha256)
    corpus = Path(ref["corpus"]["path"])
    manifest = read_pinned(corpus, ref["corpus"]["sha256"])
    readmission = read_pinned(Path(ref["readmission"]["path"]), ref["readmission"]["sha256"])
    if readmission["manifest_sha256"] != ref["corpus"]["sha256"]:
        raise ValueError("The source must match the admitted corpus")
    local = dict(ref["publisher_train"], path=corpus.parent / ref["publisher_train"]["path"])
    dictionary = Path(ref["lexicon"]["path"])
    if digest(local["path"]) != local["sha256"] or digest(dictionary) != ref["lexicon"]["sha256"]:
        raise ValueError("The admitted local source or dictionary changed")
    repository, revision = local["revision"].split("@")
    source_dir = f"data/{split}"
    inventory = sorted(({"path": entry.path, "size": entry.size, "sha256": entry.lfs.sha256}
                        for entry in HfApi(token=False).list_repo_tree(repository, path_in_repo=source_dir,
                                                                     revision=revision, repo_type="dataset")
                        if isinstance(entry, RepoFile)), key=lambda row: row["path"])
    known_shard = sum(row["sha256"] == local["sha256"] for row in inventory)
    if len(inventory) != TRAINING_SPLITS[split] or known_shard != int(split == "train.clean.100"):
        raise ValueError("Unexpected pinned training split inventory")
    excluded_families = set(excluded_families)
    lexicon = {word: entries for word, entries in pronunciations(dictionary).items() if word not in excluded_families}
    if not lexicon:
        raise ValueError("The excluded word families leave no dictionary contrasts to scan")
    excluded = {
        "ids": {str(row["id"]) for row in manifest["samples"]} | {str(row["case"]) for row in ref["cases"]},
        "texts": ({transcript_digest(row["text_verbatim"]) for row in manifest["samples"]} |
                  {transcript_digest(row["text"]) for row in ref["cases"]}),
        "readers": {row["speaker"].split(":")[1] for row in ref["cases"] if row["split"] == "held"},
    }
    if prior_contexts is not None:
        path, checksum = prior_contexts
        prior = read_pinned(path, checksum)
        excluded["ids"].update(str(row["id"]) for row in prior["cases"])
        excluded["readers"].update(str(row["speaker_id"]) for row in prior["cases"])
        excluded["texts"].update(transcript_digest(row["text_normalized"]) for row in prior["cases"])
    source = {"revision": local["revision"], "split": source_dir, "files": inventory,
              "prior_registration_sha256": reference_sha256,
              "excluded": {key: len(value) for key, value in excluded.items()},
              "protected_reader_ids": sorted(excluded["readers"]), "dictionary": ref["lexicon"]}
    if prior_contexts is not None:
        source["prior_contextual_registration_sha256"] = prior_contexts[1]
    if excluded_families:
        source["excluded_word_families"] = sorted(excluded_families)
    write_json(out / "source.json", source)
    fs = HfFileSystem(token=False)
    groups = defaultdict(lambda: defaultdict(list))
    sources = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        tasks = {pool.submit(scan_shard, fs, repository, revision, artifact, local, lexicon, excluded): artifact
                 for artifact in inventory}
        for count, future in enumerate(as_completed(tasks), 1):
            artifact = tasks[future]
            examined, observations = future.result()
            shard = artifact["path"]
            proposed = sum(row["context_role"] != "unclassified" for row in observations)
            sources[shard] = {"metadata_rows": examined, "context_candidates": proposed, "occurrences": len(observations)}
            for row in observations:
                groups[row["speaker_id"], row["focus"]][row["context_role"]].append(row)
            print(f"{count}/{len(tasks)} {shard} ({examined} transcripts, {proposed} suggested roles)", flush=True)
    cells = [{"reader": reader, "focus": word, "dictionary_candidates_by_primary_position": lexicon[word],
              **{role: sorted(rows, key=lambda row: row["id"]) for role, rows in sorted(roles.items())}}
             for (reader, word), roles in sorted(groups.items())]
    review = [cell for cell in cells if len({transcript_digest(row["text_normalized"])
                                           for role in ("noun", "verb", "unclassified") for row in cell.get(role, ())}) > 1]
    pairs = [group for group in review if "noun" in group and "verb" in group]
    write_json(out / "review.json", {
        "scope": "All repeated same-reader word cells for transcript review and subsequent acoustic checks",
        "source_sha256": digest(out / "source.json"),
        "occurrences": sum(row["occurrences"] for row in sources.values()),
        "review_cells": len(review), "cells": review,
    })
    write_json(out / "candidates.json", {
        "scope": "Training-only transcript suggestions pending context review and independent acoustic measurement",
        "source_sha256": digest(out / "source.json"), "sources": dict(sorted(sources.items())),
        "metadata_rows": sum(row["metadata_rows"] for row in sources.values()),
        "context_candidates": sum(row["context_candidates"] for row in sources.values()),
        "same_reader_word_cells": len(pairs), "readers": len({pair["reader"] for pair in pairs}),
        "words": len({pair["focus"] for pair in pairs}), "pairs": pairs,
    })
    if all_occurrences:
        write_json(out / "all-occurrences.json", {
            "scope": "Training-only transcript occurrences for independent-reader pronunciation coverage",
            "source_sha256": digest(out / "source.json"), "occurrences": sum(row["occurrences"] for row in sources.values()),
            "review_cells": len(cells), "cells": cells,
        })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--reference-sha256", required=True)
    parser.add_argument("--split", choices=TRAINING_SPLITS, default="train.clean.100")
    parser.add_argument("--exclude-contexts", type=Path)
    parser.add_argument("--exclude-contexts-sha256")
    parser.add_argument("--exclude-family", action="append", default=[], choices=FAMILIES)
    parser.add_argument("--all-occurrences", action="store_true", help="also retain cells with a single reader occurrence")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.exclude_contexts) != bool(args.exclude_contexts_sha256):
        parser.error("--exclude-contexts and --exclude-contexts-sha256 must be supplied together")
    exclusions = (args.exclude_contexts, args.exclude_contexts_sha256) if args.exclude_contexts else None
    run(args.reference, args.reference_sha256, args.out, split=args.split, prior_contexts=exclusions,
        excluded_families=args.exclude_family, all_occurrences=args.all_occurrences)
