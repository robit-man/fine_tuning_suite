"""Label the path from an initial consonant to the first vowel in the same word."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from audit_opening_breath import digest, words
from compare_eleven_word_boundaries import read_rows
from label_transition_context import checked_audio, index_by
from package_eleven_word_boundaries import encode
from package_synthetic_speech import verified_archive

NOTES = """# Consonant and vowel levels

Join consonants.jsonl to phones.jsonl by id and zero-based word index. Use
takes.jsonl for the speaker, requested delivery, listening notes and original
train split. Keep every reading of a script family together. Only positive
transition_weight rows are eligible for this measurement. Renormalize within
the eligible subset. Prior exclusions remain in force. We also exclude words
beginning with a vowel, incomplete windows and paths with any posterior below
0.5 through the first vowel. Counts of exclusion reasons can overlap.

The path contains all consonants before the first vowel and that vowel. The
anchors are approximate transcript-constrained emissions at 20 ms resolution,
as described in PHONES.md. They do not locate a physical release or voicing
onset. Read the original PCM at start_sample_24k, ten milliseconds before the
first anchor. Each consecutive rms_dbfs entry covers 120 samples (5 ms) up to
ten milliseconds after the vowel anchor. The power floor is 1e-12. The first
and last four intervals determine the 20 ms levels centered on the two
anchors. vowel_minus_start_db is positive for a softer first consonant.
Use the curve to study weak speech and rapid changes. A large level change
alone is insufficient to label an artifact. Verify every *.sha256 file.
"""


def transition(audio, phones, onset):
    path = []
    for phone in phones:
        path.append(phone)
        if phone["category"] == "vowel":
            break
    excluded = list(onset["excluded"])
    weight = onset["speech_weight"]
    if (phones[0] if phones else None) != onset["first_phone"] or not (
        np.isfinite(weight) and weight >= 0 and bool(weight) == (not excluded)
    ):
        raise ValueError("Changed speech eligibility or first phone")
    if not path or path[-1]["category"] != "vowel":
        excluded.append("missing_vowel")
    elif len(path) == 1:
        excluded.append("vowel_initial")
    else:
        if any(not 0 <= p["posterior"] <= 1 for p in path):
            raise ValueError("Invalid phone probability")
        if any(p["posterior"] < 0.5 for p in path):
            excluded.append("weak_path")
    curve = None
    if len(path) > 1 and path[-1]["category"] == "vowel":
        samples = [p["sample_24k"] for p in path]
        if any(i < 0 or i >= len(audio) for i in samples) or any(
            b <= a or (b - a) % 480 for a, b in zip(samples, samples[1:])
        ):
            raise ValueError("Invalid phone clock")
        start, end = samples[0] - 240, samples[-1] + 240
        if start < 0 or end > len(audio):
            excluded.append("clipped_window")
        else:
            sound = np.asarray(audio[start:end], dtype=np.float64)
            if not np.isfinite(sound).all():
                raise ValueError("Nonfinite audio")
            power = (sound.reshape(-1, 120) ** 2).mean(axis=1)

            def db(x):
                return 10 * np.log10(np.maximum(x, 1e-12))

            a, b = db(power[:4].mean()), db(power[-4:].mean())
            curve = dict(
                start_sample_24k=start,
                rms_dbfs=db(power).tolist(),
                first_dbfs=float(a),
                vowel_dbfs=float(b),
                vowel_minus_start_db=float(b - a),
            )
    return {
        **{k: onset[k] for k in ("id", "index", "family", "word", "sha256")},
        "path": path,
        "curve": curve,
        "excluded": excluded,
        "transition_weight": 0.0 if excluded else weight,
    }


def package(root, pin, out):
    takes = index_by(read_rows(root, "takes.jsonl", pin), "id")
    manifest = root / "CONTENTS.sha256"
    entries = manifest.read_text().splitlines()
    pins = {name: sha for sha, name in (line.split("  ", 1) for line in entries)}
    if len(pins) != len(entries) or not takes:
        raise ValueError("Invalid source inventory")

    def lookup(name):
        rows = read_rows(root, name, pin)
        items = {(r["id"], r["index"]): r for r in rows}
        if len(rows) != len(items):
            raise ValueError("Duplicate word")
        return items

    phones, starts = lookup("phones.jsonl"), lookup("onsets.jsonl")
    audio, metadata, labels = {}, {}, []
    for key, take in takes.items():
        name = take["file"]
        if (
            name != f"provider/{key}.wav"
            or pins[name] != take["sha256"]
            or not take["synthetic"]
            or take["provider"] != "ElevenLabs"
            or take["model_id"] != "eleven_v4"
            or take["split"] != "train"
        ):
            raise ValueError("Changed training source")
        audio[name] = pins[name]
        x = checked_audio(root, name, pins[name])
        if len(x) != take["samples"]:
            raise ValueError("Changed duration")
        for i, word in enumerate(words(take["text"])):
            row, onset = phones.pop((key, i)), starts.pop((key, i))
            if any(
                (r["word"], r["family"], r["sha256"])
                != (word, take["family"], pins[name])
                for r in (row, onset)
            ):
                raise ValueError("Changed word identity")
            labels.append(transition(x, row["phones"], onset))
    if phones or starts:
        raise ValueError("Unmatched words")
    for name, sha in pins.items():
        if name in audio:
            continue
        path = root / name
        if (
            name.endswith(".wav")
            or not path.resolve(strict=True).is_relative_to(root.resolve())
            or digest(path) != sha
        ):
            raise ValueError("Unexpected source member")
        metadata[name] = path.read_bytes()
    supported = [r for r in labels if r["transition_weight"] > 0]
    summary = {
        "code_sha256": digest(Path(__file__)),
        "input_sha256": pin,
        "recordings": len(takes),
        "words": len(labels),
        "eligible": len(supported),
        "initial": sum(r["index"] == 0 for r in supported),
        "families": len({r["family"] for r in supported}),
        "by_speaker": dict(Counter(takes[r["id"]]["speaker"] for r in supported)),
        "by_requested_style": dict(
            Counter(takes[r["id"]]["requested_style"] for r in supported)
        ),
        "by_first_phone": dict(Counter(r["path"][0]["symbol"] for r in supported)),
        "excluded": dict(Counter(k for r in labels for k in r["excluded"])),
    }
    extra = {
        "CONSONANTS.md": NOTES.encode(),
        "consonants-input.sha256": manifest.read_bytes(),
        "consonants.json": encode(summary),
        "consonants.jsonl": b"".join(map(encode, labels)),
    }
    if extra.keys() & metadata.keys():
        raise ValueError("Already annotated")
    verified_archive(root, out, audio, {**metadata, **extra})
    return summary


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--corpus", type=Path, required=True)
    cli.add_argument("--manifest-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    print(encode(package(args.corpus, args.manifest_sha256, args.out)).decode(), end="")
