"""Add independent phone peak annotations to an unchanged ElevenLabs training archive."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

from audit_attack_phones import inventory
from audit_opening_breath import digest, read_pinned, words
from capture_attack_phones import sources
from compare_eleven_word_boundaries import read_rows
from package_eleven_word_boundaries import encode
from package_synthetic_speech import verified_archive

NOTES = """# Transcript-aligned phone emissions

Join phones.jsonl to words.jsonl on id and index. All 24 kHz mono PCM16 recordings and
earlier annotations are unchanged. Use the original train split and keep the same script
families together. No new synthesis or listening ratings are included.

The acoustic encoder received only the original audio, resampled to 16 kHz. A CTC search
constrained the sequence to the first dictionary pronunciation of the whole transcript.
No word timestamps were used in that search. The ARPAbet symbols omit stress. Each
sample_24k is the receptive-field center of the frame with highest aligned probability.
The encoder stride is 20 ms. The posterior sums the probabilities of compatible IPA
symbols. The frames field counts CTC emissions along this path. These measurements
cannot establish precise phone duration, physical onset, pronunciation quality or a defect.

The first phone of each word supplies the additional timing evidence. Use onset_weight
only for that task. Zero indicates an earlier exclusion, a missing full-script alignment
or first-phone posterior below 0.5. Exclusion reasons may overlap. An unsupported word
is never promoted by this annotation. Positive values preserve earlier relative weights.
Renormalize within the eligible subset if using them for sampling. The remaining phones
are observations with individual probabilities. Preserve intended frication and breath.

Verify CONTENTS.sha256 and then phone-input.sha256 with sha256sum -c.
"""


def annotate(row, alignment, pin, minimum):
    reasons = list(row["excluded"])
    phones = []
    if alignment["status"] == "aligned":
        part = alignment["words"][row["index"]]
        if (part["index"], part["word"]) != (row["index"], row["word"]) or not part["phones"]:
            raise ValueError("Mismatched phone labels")
        phones = part["phones"]
        if phones[0]["posterior"] < minimum:
            reasons.append("low_first_phone")
    else:
        reasons.append(alignment["status"])
    return {
        **{name: row[name] for name in ("id", "family", "index", "word", "training_weight")},
        "sha256": pin,
        "phones": phones,
        "excluded": reasons,
        "status": alignment["status"],
        "onset_weight": row["training_weight"] if not reasons else 0.0,
    }


def package(args):
    plan, lookup = inventory(args.root, args.aligned_sha256)
    levels, root, _, takes, _, _ = sources(plan)
    base = Path(plan["burst"])
    previous = read_pinned(base / "pairs.json", levels["provider"]["measurements_sha256"])["manifest_sha256"]
    labels = read_rows(root, "words.jsonl", previous)
    index = {(row["id"], row["index"]): row for row in labels}
    manifest = root / "CONTENTS.sha256"
    entries = {name: pin for pin, name in (line.split("  ", 1) for line in manifest.read_text().splitlines())}
    if len(index) != len(labels) or len(entries) != len(manifest.read_text().splitlines()):
        raise ValueError("Duplicate input")
    metadata, audio, rows = {}, {}, []
    for key, take in takes.items():
        alignment, source = lookup["provider", key]
        name = take["file"]
        if (
            name != f"provider/{key}.wav"
            or source["sha256"] != take["sha256"]
            or entries[name] != take["sha256"]
            or name != source["file"]
            or alignment["tokens"] != len(words(take["text"]))
        ):
            raise ValueError("Changed source")
        audio[name] = entries[name]
        for i, token in enumerate(words(take["text"])):
            row = index.pop((key, i))
            if row["word"] != token or row["family"] != take["family"]:
                raise ValueError("Changed word")
            rows.append(annotate(row, alignment, audio[name], plan["minimum_posterior"]))
        print(f"{len(audio)}/{len(takes)} {key}", flush=True)
    if index:
        raise ValueError("Orphaned labels")
    for name, pin in entries.items():
        if name in audio:
            continue
        path = root / name
        if (
            not path.resolve(strict=True).is_relative_to(root.resolve())
            or name.endswith(".wav")
            or digest(path) != pin
        ):
            raise ValueError("Unexpected member or changed annotation")
        metadata[name] = path.read_bytes()
    model = read_pinned(Path(plan["model_manifest"]), plan["model_sha256"])
    summary = {
        "prior_manifest_sha256": previous,
        "aligned_sha256": args.aligned_sha256,
        "builder_sha256": digest(Path(__file__)),
        "model": model["repository"],
        "revision": model["revision"],
        "dictionary_sha256": plan["dictionary_sha256"],
        "minimum_posterior": plan["minimum_posterior"],
        "recordings": len(audio),
        "words": len(rows),
        "phones": sum(len(r["phones"]) for r in rows),
        "measured": sum(bool(r["phones"]) for r in rows),
        "eligible": sum(r["onset_weight"] > 0 for r in rows),
        "eligible_families": len({r["family"] for r in rows if r["onset_weight"] > 0}),
        "exclusions": dict(Counter(k for r in rows for k in r["excluded"])),
    }
    extra = {
        "PHONES.md": NOTES.encode(),
        "phones.json": encode(summary),
        "phones.jsonl": b"".join(map(encode, rows)),
        "phone-input.sha256": manifest.read_bytes(),
    }
    if metadata.keys() & extra.keys():
        raise ValueError("Already annotated")
    verified_archive(root, args.out, audio, {**metadata, **extra})
    print(encode(summary).decode(), end="")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--aligned-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    package(cli.parse_args())
