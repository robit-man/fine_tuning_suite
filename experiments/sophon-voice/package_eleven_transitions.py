"""Append verified word-context labels without redistributing paired human or native training inputs."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, words
from compare_eleven_word_boundaries import read_rows
from label_transition_context import context, dictionary, index_by
from package_eleven_word_boundaries import encode
from package_synthetic_speech import verified_archive

NOTES = """# Word transitions

Join transitions.jsonl to words.jsonl by id and zero-based index and to takes.jsonl by id and
sha256. This file adds one record per positive-weight word. Keep excluded words in words.jsonl.
Use the existing training weights. All recordings remain training only.

The previous and initial fields are the previous word's final sound class and the current
word's initial sound class from the pronunciation dictionary. Start indicates the beginning
of a recording. A missing or conflicting pronunciation gives unknown. These categories
describe dictionary pronunciations. They are not phonetic alignments or ratings.

Before and after refer to separate 40 ms windows around the CTC word start. Periodicity is
the peak normalized autocorrelation over 60 to 300 sample lags after removing the mean.
Vowel share is the fraction of power between 250 and 1200 Hz relative to 80 through 10000 Hz.
Tilt is 10 log10 of 4000 through 10000 Hz power divided by 250 through 4000 Hz power.
Both use a Hann window with exclusive upper band edges. These acoustic proxies do not
establish the presence of a vowel or a glitch. Preserve natural breaths and consonants.

The original member checksums are in transitions-input.sha256. Transition metadata includes
the source manifest digest and the exact lexicon and label pins.
"""


def package(args):
    root = args.corpus
    manifest = root / "CONTENTS.sha256"
    plan = read_pinned(args.plan, args.plan_sha256)
    inputs = read_pinned(args.inputs, plan["inputs_sha256"])
    data = read_pinned(args.labels, args.labels_sha256)
    source = inputs["corpus"]["sha256"]
    if (
        data["plan_sha256"] != args.plan_sha256
        or digest(manifest) != source
        or digest(args.lexicon) != inputs["lexicon"]["sha256"]
    ):
        raise ValueError("Changed training corpus, plan or dictionary")
    takes = index_by(read_rows(root, "takes.jsonl", source), "id")
    lexicon = dictionary(args.lexicon)
    selection = {(r["id"], r["index"]): r for r in data["provider"]}
    if len(selection) != len(data["provider"]):
        raise ValueError("Duplicate training label")
    pins = {k: v for v, k in (line.split("  ", 1) for line in manifest.read_text().splitlines())}
    audio = {r["file"]: r["sha256"] for r in takes.values()}
    if any(pins[name] != sha for name, sha in audio.items()):
        raise ValueError("Audio and original labels disagree")
    clips = {k: pcm16(root / r["file"], r["sha256"]) for k, r in takes.items()}
    rows = []
    for word in read_rows(root, "words.jsonl", source):
        if not word["training_weight"]:
            continue
        key, i = word["id"], word["index"]
        r = selection.pop((key, i))
        take = takes[key]
        if (
            take["split"] != "train"
            or not take["synthetic"]
            or r["sha256"] != take["sha256"]
            or r["word"] != word["word"]
            or word["excluded"]
        ):
            raise ValueError("Unverified transition label")
        expected = context(clips[key], word["alignment"]["ctc"]["start_s"], words(take["text"]), i, lexicon)
        if r["context"] != expected:
            raise ValueError("Context no longer matches waveform")
        rows.append(r)
    if selection or len(rows) != plan["reference"]["supervised"]:
        raise ValueError("Missing or extra transitions")
    metadata = {name: (root / name).read_bytes() for name in pins if name not in audio}
    if any(digest(root / name) != pins[name] for name in metadata):
        raise ValueError("Changed input metadata")
    stats = {
        "word_records": len(rows),
        "counts": dict(Counter(r["context"]["initial"] for r in rows)),
        "lexicon_sha256": inputs["lexicon"]["sha256"],
        "labels_sha256": args.labels_sha256,
        "input_manifest_sha256": source,
        "plan_sha256": args.plan_sha256,
    }
    metadata.update(
        {
            "transitions.jsonl": b"".join(map(encode, rows)),
            "TRANSITIONS.md": NOTES.encode(),
            "transitions-input.sha256": manifest.read_bytes(),
            "transitions.json": encode(stats),
        }
    )
    verified_archive(root, args.out, audio, metadata)
    print(encode(stats).decode(), flush=True)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("corpus", "labels", "inputs", "lexicon", "plan", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    for key in ("labels-sha256", "plan-sha256"):
        cli.add_argument("--" + key, required=True)
    package(cli.parse_args())
