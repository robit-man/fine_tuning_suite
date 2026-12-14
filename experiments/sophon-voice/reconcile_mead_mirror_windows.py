"""Recover complete acted grade groups across two independently scored MEAD windows."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copyfile

from audit_opening_breath import digest, read_pinned, words, write_json
from training_suite.training.sophon_voice.data import transcript_digest


SLOTS = {"neutral": 1, "grade_1": 1, "grade_2": 2, "grade_3": 3}


def source_receipts(root, evidence_sha256):
    evidence = root / "word-evidence.sha256"
    if digest(evidence) != evidence_sha256:
        raise ValueError(f"Changed source word receipt in {root}")
    pins = {}
    for line in evidence.read_text(encoding="utf-8").splitlines():
        checksum, filename = line.split(maxsplit=1)
        path = Path(filename).resolve()
        if path in pins:
            raise ValueError(f"Repeated path in the sealed source receipt: {path}")
        pins[path] = checksum
    recordings = root / "recordings"
    paths = recordings / "takes.json", root / "ctc/summary.json", root / "whisper.json"
    takes, ctc, whisper = (read_pinned(path, pins[path.resolve()]) for path in paths)
    for filename, receipt, field in (("ctc-input.json", ctc, "input_sha256"), ("whisper-input.json", whisper, "catalog_sha256")):
        path = recordings / filename
        if digest(path) != pins[path.resolve()] or receipt[field] != pins[path.resolve()]:
            raise ValueError("Preserve the same waveform catalog that each word clock received")
    return recordings, takes, ctc, whisper


def recognized(source, references):
    root, takes, ctc, whisper = source
    left = {row["parent"]: row for row in ctc["rows"]}
    right = {row["id"]: row for row in whisper["rows"]}
    identities = {row["id"] for row in takes["rows"]}
    if (left.keys() != identities or right.keys() != identities
            or len(identities) != len(takes["rows"]) or len(identities) != len(ctc["rows"]) or len(identities) != len(whisper["rows"])):
        raise ValueError("Both original recognizers must cover every staged identity once")
    for take in takes["rows"]:
        key = take["id"]
        path = (root / take["file"]).resolve(strict=True)
        if (not path.is_relative_to(root) or
                not take["sha256"] == left[key]["hash"] == right[key]["input_sha256"] == digest(path)):
            raise ValueError(f"Both word clocks must agree on the original WAV identity: {key}")
        first, second = tuple(words(left[key]["decoded"])), tuple(words(right[key]["transcript"]))
        yield take, path, references.get(first) if first == second else None


def reconcile(args):
    references = {tuple(words(text)): text for text in read_pinned(args.scripts, args.scripts_sha256)["sentences"]}
    if len(references) != 13 or not all(references):
        raise ValueError("Use the original common and generic publisher scripts")
    roots = [args.earlier.resolve(strict=True), args.additional.resolve(strict=True)]
    source_pins = [args.earlier_sha256, args.additional_sha256]
    original, extra = [source_receipts(root, pin) for root, pin in zip(roots, source_pins, strict=True)]
    for index, fields in ((1, ("archive_sha256", "label_index_sha256", "excluded_previous_actors")),
                          (2, ("aligner_sha256", "compute_dtype", "device", "frame_s", "guard_s")),
                          (3, ("asr_model_sha256", "compute_type", "device", "gpu", "temperature_fallback"))):
        if any(original[index][field] != extra[index][field] for field in fields):
            raise ValueError("Windows must use the same source and frozen recognizers")
    if extra[1]["source_window"] != "remaining_generic" or original[1].get("source_window") == "remaining_generic":
        raise ValueError("Use the distinct earlier and remaining generic recording windows")

    available = defaultdict(list)
    seen, count, matched = set(), Counter(), Counter()
    for source_index, source in enumerate((original, extra)):
        for take, path, reference in recognized(source, references):
            identity = take["id"]
            if identity in seen:
                raise ValueError(f"One recording may appear in only one source window: {identity}")
            seen.add(identity)
            count[source_index] += 1
            if reference is not None:
                matched[source_index] += 1
                key = take["actor"], reference, take["style"], take["publisher_grade"]
                available[key].append((take, path, source_index))
    args.out.mkdir(mode=0o700)
    (args.out / "audio").mkdir(mode=0o700)
    complete_groups, incomplete = [], []
    for actor, text, style in sorted({slot[:3] for slot in available if slot[2] != "neutral"}):
        group = {"actor": actor, "text": text, "text_sha256": transcript_digest(text), "affect": style}
        slots = {name: available.get((actor, text, "neutral" if name == "neutral" else style, level), [])
                 for name, level in SLOTS.items()}
        if any(len(takes) != 1 for takes in slots.values()):
            incomplete.append({**group, "takes_per_slot": {name: len(takes) for name, takes in slots.items()}})
            continue
        if len({takes[0][0]["sha256"] for takes in slots.values()}) != len(slots):
            raise ValueError(f"Duplicated original waveform in the grades for {actor}/{style}")
        recordings = {}
        for name, ((take, path, source_index),) in slots.items():
            relative = f"audio/{path.name}"
            output = args.out / relative
            if not output.exists():
                copyfile(path, output)
            if digest(output) != take["sha256"]:
                raise ValueError(f"Combined recording changed for {take['id']}")
            recordings[name] = {**take, "file": relative, "source_window": source_index}
        complete_groups.append({**group, "recordings": recordings,
                                "uses_additional_audio": any(row["source_window"] == 1 for row in recordings.values())})

    receipt = {
        "scope": "Same-actor, exact independently recognized words across previously screened and additional MEAD takes",
        "scripts_sha256": args.scripts_sha256, "ctc_sha256": digest(roots[1] / "ctc/summary.json"),
        "whisper_sha256": digest(roots[1] / "whisper.json"),
        "sources": [{"path": str(root), "word_evidence_sha256": pin, "recordings": count[index], "matched_text": matched[index]}
                    for index, (root, pin) in enumerate(zip(roots, source_pins, strict=True))],
        "recordings": sum(count.values()), "matched_text": sum(matched.values()), "groups": complete_groups,
        "complete_groups": len(complete_groups),
        "complete_groups_using_additional_audio": sum(row["uses_additional_audio"] for row in complete_groups),
        "by_affect": Counter(row["affect"] for row in complete_groups), "incomplete_groups": incomplete,
    }
    write_json(args.out / "graded-admission.json", receipt)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("earlier", "additional", "scripts", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("earlier", "additional", "scripts"):
        parser.add_argument(f"--{name}-sha256", required=True)
    reconcile(parser.parse_args())
