"""Package the pinned training corpus with every reference word and its timing support."""

import json
import tarfile
from argparse import ArgumentParser
from gzip import GzipFile
from hashlib import sha256
from io import BytesIO
from pathlib import Path

from admit_whisper_word_pairs import supported_words
from audit_chunk_seams import pcm16
from audit_opening_breath import read_pinned, words


def word_labels(row, ctc, whisper):
    if ctc["hash"] != row["sha256"] or whisper["input_sha256"] != row["sha256"]:
        raise ValueError("Word clocks disagree on the source audio")
    spans = supported_words(row["text"], ctc, whisper)
    targets = {item["word_index"]: item for item in row["onset_labels"]}
    result = []
    for index, token in enumerate(words(row["text"])):
        evidence = spans.get(index)
        target = targets.get(index)
        if target and (
            target["aligned_by_both"] != (evidence is not None)
            or target["word"].casefold() != token
            or (
                evidence
                and (
                    target["ctc_start_s"] != evidence["ctc"]["start_s"]
                    or target["whisper_span_s"] != evidence["whisper"]
                )
            )
        ):
            raise ValueError("Registered and expanded onset evidence differ")
        result.append({"index": index, "word": token, "target": target is not None, "alignment": evidence})
    if sum(x["target"] for x in result) != len(row["onset_labels"]):
        raise ValueError("Duplicate or missing target anchors")
    return result


def data(root, pin):
    acoustic = read_pinned(root / "acoustic-labels.json", pin)
    labels = read_pinned(root / "labeled-corpus.json", acoustic["labels_sha256"])
    manifest = read_pinned(root / "corpus.json", labels["corpus_sha256"])
    plan = read_pinned(root / "request-plan.json", manifest["request_plan_sha256"])
    ctc = read_pinned(root / "ctc/summary.json", labels["ctc_sha256"])
    whisper = read_pinned(root / "whisper.json", labels["whisper_sha256"])
    a = {x["parent"]: x for x in ctc["rows"]}
    b = {x["id"]: x for x in whisper["rows"]}
    takes = acoustic["rows"]
    ids = {x["id"] for x in takes}
    registered = {x["id"] for x in plan["rows"]}
    if (
        not ids
        or len(ids) != len(takes)
        or ids != a.keys()
        or ids != b.keys()
        or len(ids) != len(ctc["rows"])
        or len(ids) != len(whisper["rows"])
        or not ids <= registered
        or len(registered) != len(plan["rows"])
        or len(registered) != manifest["registered_takes"]
    ):
        raise ValueError("Incomplete word clocks or invalid registration")
    for record, base, take in zip(takes, labels["rows"], manifest["captures"], strict=True):
        original = {k: v for k, v in record.items() if k != "acoustics"}
        original["onset_labels"] = [
            {k: v for k, v in item.items() if k != "acoustic"} for item in record["onset_labels"]
        ]
        if (
            original != base
            or any(record[k] != v for k, v in take.items())
            or record["synthetic"] is not True
            or record["split"] != "train"
        ):
            raise ValueError("Use only original synthetic training recordings")
        file = record["file"]
        if Path(file).parent != Path("audio") or not (root / file).resolve().is_relative_to(root.resolve()):
            raise ValueError("Invalid audio path")
        if len(pcm16(root / file, record["sha256"])) != record["samples"]:
            raise ValueError("Wrong sample count")
        record["words"] = word_labels(record, a[record["id"]], b[record["id"]])
    all_words = [word for take in takes for word in take["words"]]
    summary = dict(
        acoustic["summary"],
        reference_words=len(all_words),
        supported_words=sum(w["alignment"] is not None for w in all_words),
        registered=len(registered),
        pending_ids=sorted(registered - ids),
        source_sha256=pin,
        model=manifest["model_id"],
        aligner_sha256=ctc["aligner_sha256"],
        asr_sha256=whisper["asr_model_sha256"],
    )
    return takes, summary


def package(root, pin, out):
    rows, summary = data(root, pin)
    audio = {row["file"]: row["sha256"] for row in rows}
    if len(audio) != len(rows) or len(set(audio.values())) != len(rows):
        raise ValueError("Repeated recording")

    def serialize(value):
        return (json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n").encode()

    metadata = {
        "training.jsonl": b"".join(map(serialize, rows)),
        "summary.json": serialize(summary),
        "request-plan.json": (root / "request-plan.json").read_bytes(),
        "README.md": f"""# ElevenLabs synthetic speech for training

The package contains {len(rows)} of {summary["registered"]} planned recordings. Each row of training.jsonl links to original mono 24 kHz PCM16 audio. Use script_family to group related texts in a single split. Keep this entire corpus separate from provider qualification.

Both automatic transcripts matched {summary["lexical_exact_both"]} complete prompts. Filter on lexical_exact_both for pronunciation training. The words array retains all {summary["reference_words"]} prompt words. For the {summary["supported_words"]} supported intervals it includes CTC confidence, both spans in seconds, and their intersection. Null alignment indicates insufficient agreement. Selected word attacks have additional onset_labels. High-band peaks can include consonant releases.

Requested style and strength describe synthesis intent. Perceived affect awaits listening review. Null pitch indicates unvoiced estimates. The energy track starts at sample zero and uses complete 10 ms frames. Summary metadata contains provider model, frozen recognizer digests, coverage and outstanding request IDs.
""".encode(),
    }
    verified_archive(root, out, audio, metadata)
    return summary


def verified_archive(root, out, audio, metadata):
    """Write a reproducible tarball and re-read every original audio byte before returning."""
    if set(audio) & set(metadata) or "CONTENTS.sha256" in {*audio, *metadata}:
        raise ValueError("Repeated archive names")
    for name in [*audio, *metadata]:
        if Path(name).is_absolute() or ".." in Path(name).parts or Path(name).as_posix() != name or "\n" in name:
            raise ValueError("Expected portable archive paths")
        if name in audio and not (root / name).resolve(strict=True).is_relative_to(root.resolve()):
            raise ValueError("Archive source escaped the corpus")
    metadata = dict(metadata)
    hashes = {**audio, **{name: sha256(payload).hexdigest() for name, payload in metadata.items()}}
    metadata["CONTENTS.sha256"] = "".join(f"{val}  {name}\n" for name, val in sorted(hashes.items())).encode()
    with (
        out.open("xb") as file,
        GzipFile(fileobj=file, filename="", mode="wb", mtime=0) as compressed,
        tarfile.open(mode="w|", fileobj=compressed) as archive,
    ):
        for name in sorted([*audio, *metadata]):
            payload = metadata[name] if name in metadata else (root / name).read_bytes()
            entry = tarfile.TarInfo(name)
            entry.size = len(payload)
            archive.addfile(entry, BytesIO(payload))
    with tarfile.open(out) as archive:
        if set(archive.getnames()) != {*hashes, "CONTENTS.sha256"} or any(
            sha256(archive.extractfile(name).read()).hexdigest() != val for name, val in hashes.items()
        ):
            raise ValueError("Packed file changed")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--acoustic-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    print(json.dumps(package(args.root, args.acoustic_sha256, args.out), indent=2))
