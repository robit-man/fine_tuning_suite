"""Preserve the paired-mel archive and export quiet-opening weights and phone-level speech windows."""

from argparse import ArgumentParser
from collections import Counter
from itertools import combinations
from pathlib import Path

import fit_opening_distribution as training
import numpy as np
from audit_opening_breath import digest, read_pinned, words
from compare_eleven_word_boundaries import read_rows
from label_transition_context import checked_audio, index_by
from package_eleven_word_boundaries import encode
from package_synthetic_speech import verified_archive

NOTES = """# Energy around speech sounds and variation before speech

All audio is original ElevenLabs training material. Keep families together when
splitting scripts. Review requested and observed styles separately in takes.jsonl.
The quiet and speech measurements have independent eligibility rules.

Join onsets.jsonl to phones.jsonl by id and zero-based word index. The anchor is
the first phone emission, in original 24 kHz samples. See PHONES.md for alignment
limits. The six 20 ms windows begin at offsets of -60, -40, -20, 0, 20 and 40 ms.
An incomplete window is null. Energy is unweighted mean square in dBFS. Each
band uses a symmetric Hann window with power normalization, retaining DC and
Nyquist once. The five bands have edges at 0, 250, 1500, 4000, 10000 and 12000 Hz.
Only the last includes its upper edge. All powers have a floor of 1e-12. Use
speech_weight for the two central windows and require a present window for
any additional feature. Excluded word starts carry zero weight. These are local
observations. A quiet stop or a strong sibilant can be intentional.

Join quiet.jsonl to takes.jsonl by id. Positive weights give each speaker equal
mass, then each family within speaker equal mass, then each take within family
equal mass. In quiet-pairs.jsonl each distinct unordered pair has the product
of these weights renormalized over pairs. Similarity is the cosine between the
first 960 PCM samples after subtracting each segment's mean. The training target
is the weighted mean of similarity and its square. Repeated utterances are
dependent. Pairs are never extra recordings or independent listening samples.
Verify all *.sha256 manifests with sha256sum -c in this directory.
"""


def energy(x):
    if x.shape != (480,) or not np.isfinite(x).all():
        raise ValueError("Expected 20 ms of finite mono PCM")
    window = np.hanning(480)
    power = np.abs(np.fft.rfft(x * window)) ** 2 / (480 * (window @ window))
    power[1:-1] *= 2
    bands = np.add.reduceat(power, [0, 5, 30, 80, 200])
    db = 10 * np.log10(np.maximum(1e-12, np.r_[np.mean(x**2), bands]))
    return {"rms_dbfs": float(db[0]), "bands_dbfs": db[1:].tolist()}


def onset(x, row):
    first = row["phones"][0] if row["phones"] else None
    missing = list(row["excluded"])
    windows = [None] * 6
    if first is None:
        if row["onset_weight"]:
            raise ValueError("Unmapped onset cannot be eligible")
    else:
        anchor = first["sample_24k"]
        if not 0 <= anchor < len(x):
            raise ValueError("Phone outside source audio")
        for i in range(6):
            start = anchor + (i - 3) * 480
            if 0 <= start <= len(x) - 480:
                windows[i] = energy(x[start : start + 480])
        if None in windows[2:4]:
            missing.append("central_window")
    return {
        **{k: row[k] for k in ("id", "index", "word", "family", "sha256")},
        "first_phone": first,
        "windows": windows,
        "excluded": missing,
        "speech_weight": 0.0 if missing else row["onset_weight"],
    }


def distribution(waves, rows):
    eligible = [r for r in rows if r["take_eligible"]]
    weights = training.family_weights(eligible).numpy()
    keys = [r["id"] for r in eligible]
    if len(keys) != len(set(keys)) or set(keys) != set(waves):
        raise ValueError("Mismatched quiet inventory")
    x = np.stack([waves[k][:960] for k in keys])
    if x.shape[1] != 960 or not np.isfinite(x).all() or (x.std(1) < 1e-5).any():
        raise ValueError("Unmeasurable quiet examples")
    x = x - x.mean(1, keepdims=True)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    pairs = []
    for i, j in combinations(range(len(x)), 2):
        pairs.append(
            {
                "left": keys[i],
                "right": keys[j],
                "weight": float(weights[i] * weights[j]),
                "similarity": float(x[i] @ x[j]),
            }
        )
    total = sum(p["weight"] for p in pairs)
    for pair in pairs:
        pair["weight"] /= total
    target = [sum(p["weight"] * p["similarity"] ** n for p in pairs) for n in (1, 2)]
    return dict(zip(keys, weights.tolist(), strict=True)), pairs, target


def package(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    fit = read_pinned(args.fit, plan["fit"])
    root = args.corpus
    if plan["kind"] != "eleven_onset_windows_v1" or fit[
        "training_code_sha256"
    ] != digest(Path(training.__file__)):
        raise ValueError("Different training registration")
    takes = index_by(read_rows(root, "takes.jsonl", plan["manifest"]), "id")
    rises = index_by(read_rows(root, "rise.jsonl", plan["manifest"]), "id")
    phones = read_rows(root, "phones.jsonl", plan["manifest"])
    lookup = {(r["id"], r["index"]): r for r in phones}
    manifest = root / "CONTENTS.sha256"
    entries = manifest.read_text().splitlines()
    pins = {name: pin for pin, name in (line.split("  ", 1) for line in entries)}
    if (
        len(lookup) != len(phones)
        or len(entries) != len(pins)
        or takes.keys() != rises.keys()
        or len(takes) != fit["provider_rows"]
    ):
        raise ValueError("Missing or duplicate labels")
    waves, audio, metadata, onsets, quiet = {}, {}, {}, [], []
    for key, take in takes.items():
        name = take["file"]
        rise = rises[key]
        if (
            name != f"provider/{key}.wav"
            or pins[name] != take["sha256"]
            or not take["synthetic"]
            or take["provider"] != "ElevenLabs"
            or take["model_id"] != "eleven_v4"
            or take["split"] != "train"
            or any(take[k] != rise[k] for k in ("family", "sha256", "speaker"))
            or rise["take_eligible"] != take["quiet_opening_eligible"]
            or rise["take_eligible"] == bool(rise["take_excluded"])
        ):
            raise ValueError("Changed source identity or quiet eligibility")
        audio[name] = pins[name]
        x = checked_audio(root, name, pins[name])
        if len(x) != take["samples"]:
            raise ValueError("Unexpected duration")
        if rise["take_eligible"]:
            waves[key] = x
        quiet.append(
            {
                k: rise[k]
                for k in (
                    "id",
                    "sha256",
                    "speaker",
                    "family",
                    "take_eligible",
                    "take_excluded",
                )
            }
        )
        for i, token in enumerate(words(take["text"])):
            row = lookup.pop((key, i))
            if (row["sha256"], row["family"], row["word"]) != (
                pins[name],
                take["family"],
                token,
            ):
                raise ValueError("Changed word annotation")
            onsets.append(onset(x, row))
    weights, pairs, target = distribution(waves, quiet)
    if (
        lookup
        or len(weights) != fit["quiet_rows"]
        or not np.allclose(target, fit["reference_moments"], rtol=0, atol=1e-12)
    ):
        raise ValueError("Unmatched words or reference statistics")
    for row in quiet:
        row["quiet_weight"] = weights.get(row["id"], 0.0)
    for name, pin in pins.items():
        if name in audio:
            continue
        path = root / name
        if (
            not path.resolve(strict=True).is_relative_to(root.resolve())
            or name.endswith(".wav")
            or digest(path) != pin
        ):
            raise ValueError("Unexpected source member")
        metadata[name] = path.read_bytes()
    supported = [r for r in onsets if r["speech_weight"] > 0]
    summary = {
        "plan_sha256": args.plan_sha256,
        "inputs": plan,
        "code_sha256": digest(Path(__file__)),
        "recordings": len(takes),
        "words": len(onsets),
        "speech_eligible": len(supported),
        "initial_words": sum(r["index"] == 0 for r in supported),
        "by_phone_type": dict(Counter(r["first_phone"]["category"] for r in supported)),
        "by_speaker": dict(Counter(takes[r["id"]]["speaker"] for r in supported)),
        "by_requested_style": dict(
            Counter(takes[r["id"]]["requested_style"] for r in supported)
        ),
        "quiet_eligible": len(weights),
        "pairs": len(pairs),
        "reference_moments": target,
    }
    extra = {
        "ONSETS.md": NOTES.encode(),
        "onsets-input.sha256": manifest.read_bytes(),
        "onsets.json": encode(summary),
        "onsets.jsonl": b"".join(map(encode, onsets)),
        "quiet.jsonl": b"".join(map(encode, quiet)),
        "quiet-pairs.jsonl": b"".join(map(encode, pairs)),
    }
    if extra.keys() & metadata.keys():
        raise ValueError("Already annotated")
    verified_archive(root, args.out, audio, {**metadata, **extra})
    print(encode(summary).decode(), end="")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("plan", "corpus", "fit", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    package(cli.parse_args())
