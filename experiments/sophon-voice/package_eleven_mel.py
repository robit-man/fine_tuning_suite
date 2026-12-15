"""Add two spectral views to the original ElevenLabs recordings and verify paired labels."""

from argparse import ArgumentParser
from collections import Counter
from io import BytesIO
from pathlib import Path

import audit_paired_mel as audit
import numpy as np
from audit_opening_breath import digest, read_pinned, words
from compare_eleven_word_boundaries import read_rows
from label_transition_context import checked_audio, index_by
from package_eleven_word_boundaries import encode
from package_synthetic_speech import verified_archive

NOTES = """# Spectral labels for synthetic training speech

Join mel.jsonl, phones.jsonl and words.jsonl on id and zero-based index. Join
takes.jsonl on id for speaker, text, intended delivery and model listening
observations. The files contain training data only. Keep all variants of each
script family together. Preserve the transcript disagreements and null labels.

Load mel/ID.npy with numpy.load(..., allow_pickle=False). Each float32 array has
shape (2, frames, 80). Axis zero selects original 24 kHz audio or the same audio
resampled to 16 kHz and back to 24 kHz. Both use the pinned CosyVoice3 log mel
frontend with a 1,920-sample window and 480-sample hop. The second view is a
bandwidth check on the same recording. Never count it as another example.

For each phone, frame is sample_24k divided by 480 and rounded down. Use the
corresponding phone index in phones.jsonl for alignment details. The two values
of contrast_db use the same order as the arrays. They measure local 4–4.5 kHz
prominence against the three adjacent filters on either side. A local peak may be
part of ordinary articulation. This measurement alone cannot label a defect.

mel_weight divides the eligible word's onset_weight equally between its supported
phones. Missing alignments, inherited exclusions and phone posteriors below 0.5
carry no weight. Keep the archived original speech level. Verify each *.sha256
file with sha256sum -c from the extraction directory before use.
"""


def label(word, contrast):
    phones = []
    for phone in word["phones"]:
        frame = phone["sample_24k"] // 480
        if not 0 <= frame < contrast.shape[1]:
            raise ValueError("Missing emission frame")
        excluded = list(word["excluded"])
        if not 0 <= phone["posterior"] <= 1:
            raise ValueError("Invalid phone confidence")
        if phone["posterior"] < 0.5:
            excluded.append("low_phone")
        phones.append(
            {
                "symbol": phone["symbol"],
                "category": phone["category"],
                "frame": frame,
                "contrast_db": contrast[:, frame].tolist(),
                "excluded": excluded,
            }
        )
    count = sum(not p["excluded"] for p in phones)
    for phone in phones:
        phone["mel_weight"] = 0.0 if phone["excluded"] else word["onset_weight"] / count
    return {**word, "phones": phones}


def check_pairs(folder, plan, arrays, rows, centers):
    profile = read_pinned(folder / "summary.json", plan["profile"])
    path = folder / "profiles.npz"
    if (
        profile["code_sha256"] != digest(Path(audit.__file__))
        or digest(path) != profile["profiles_sha256"]
        or profile["channels"] != list(audit.CHANNELS)
    ):
        raise ValueError("Different profile source")
    by_pin = {(r["sha256"], r["index"]): r for r in rows}
    matches = []
    with np.load(path, allow_pickle=False) as data:
        levels = data["levels"]
        if not np.array_equal(centers, data["centers"]) or len(by_pin) != len(rows):
            raise ValueError("Different filters or repeated word")
        for row, level in zip(profile["rows"], levels, strict=True):
            if row["source"] != "provider":
                continue
            word = by_pin[row["reference_sha256"], row["index"]]
            phone = word["phones"][row["phone"]]
            frame = phone["frame"]
            if (row["symbol"], row["reference_frame"], row["family"]) != (
                phone["symbol"],
                frame,
                word["family"],
            ) or not np.array_equal(level[2:], arrays[word["id"]][:, frame]):
                raise ValueError("Paired training spectrum changed")
            matches.append(word["id"])
    if not matches:
        raise ValueError("No reference matches")
    return {"positions": len(matches), "recordings": len(set(matches))}


def package(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    root = args.corpus
    if plan["kind"] != "eleven_mel_v1":
        raise ValueError("Invalid plan")
    takes = index_by(read_rows(root, "takes.jsonl", plan["manifest"]), "id")
    labels = read_rows(root, "phones.jsonl", plan["manifest"])
    table = {(r["id"], r["index"]): r for r in labels}
    manifest = root / "CONTENTS.sha256"
    contents = manifest.read_text().splitlines()
    entries = {name: pin for pin, name in (line.split("  ", 1) for line in contents)}
    if not takes or len(labels) != len(table) or len(entries) != len(contents):
        raise ValueError("Empty corpus or repeated key")
    centers, extract = audit.frontend(plan["features"])
    audio, metadata, rows, arrays = {}, {}, [], {}
    for key, take in takes.items():
        name = take["file"]
        if (
            take["split"] != "train"
            or take["provider"] != "ElevenLabs"
            or not take["synthetic"]
            or take["model_id"] != "eleven_v4"
            or name != f"provider/{key}.wav"
            or entries[name] != take["sha256"]
        ):
            raise ValueError("Expected original training audio")
        audio[name] = entries[name]
        x = checked_audio(root, name, audio[name])
        array = np.stack((extract(x), extract(x, True)))
        if array.shape != (2, take["samples"] // 480, 80) or array.dtype != np.float32:
            raise ValueError("Changed feature grid")
        arrays[key] = array
        contrast = audit.contrast(array, centers)
        for i, token in enumerate(words(take["text"])):
            word = table.pop((key, i))
            if (word["word"], word["family"], word["sha256"]) != (
                token,
                take["family"],
                audio[name],
            ):
                raise ValueError("Different phone annotation")
            rows.append(label(word, contrast))
        print(f"{len(audio)}/{len(takes)} {key}", flush=True)
    if table:
        raise ValueError("Unexpected word")
    for name, pin in entries.items():
        if name in audio:
            continue
        path = root / name
        if (
            not path.resolve(strict=True).is_relative_to(root.resolve())
            or name.endswith(".wav")
            or digest(path) != pin
        ):
            raise ValueError("Unexpected audio or annotation")
        metadata[name] = path.read_bytes()
    pairs = check_pairs(args.profile, plan, arrays, rows, centers)
    phones = [p for r in rows for p in r["phones"]]
    supported = [r for r in rows if any(p["mel_weight"] for p in r["phones"])]
    summary = {
        "plan_sha256": args.plan_sha256,
        "code_sha256": digest(Path(__file__)),
        "inputs": plan,
        "centers_hz": centers.tolist(),
        "pairs_checked": pairs,
        "recordings": len(audio),
        "frames_per_view": sum(a.shape[1] for a in arrays.values()),
        "words": len(rows),
        "phones": len(phones),
        "eligible": sum(p["mel_weight"] > 0 for p in phones),
        "supported_words": len(supported),
        "supported_families": len({w["family"] for w in supported}),
        "eligible_phones_by_class": dict(
            Counter(p["category"] for p in phones if p["mel_weight"])
        ),
        "eligible_words_by_speaker": dict(
            Counter(takes[w["id"]]["speaker"] for w in supported)
        ),
        "eligible_words_by_requested_style": dict(
            Counter(takes[w["id"]]["requested_style"] for w in supported)
        ),
        "phone_exclusions": dict(Counter(k for p in phones for k in p["excluded"])),
    }
    extra = {
        "MEL.md": NOTES.encode(),
        "mel-input.sha256": manifest.read_bytes(),
        "mel.json": encode(summary),
        "mel.jsonl": b"".join(map(encode, rows)),
    }
    for key, array in arrays.items():
        stream = BytesIO()
        np.save(stream, array, allow_pickle=False)
        extra[f"mel/{key}.npy"] = stream.getvalue()
    if metadata.keys() & extra.keys():
        raise ValueError("Already annotated")
    verified_archive(root, args.out, audio, {**metadata, **extra})
    print(encode(summary).decode(), end="")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("plan", "corpus", "profile", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    package(cli.parse_args())
