"""Preserve the provider corpus and add millisecond peak shape measurements to each phone."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
import package_eleven_bursts as bursts
from audit_opening_breath import digest, read_pinned, words
from compare_eleven_word_boundaries import read_rows
from label_transition_context import checked_audio, index_by
from package_eleven_word_boundaries import encode
from package_synthetic_speech import verified_archive

NOTES = """# High-band peaks by speech sound

Use shape.jsonl with phones.jsonl by id and zero-based word index, then by zero-based
phone index in each word. Keep all words and the original training split. Unmapped
words retain an empty list. Speech sound probabilities and approximate timing come
from PHONES.md. Each measurement describes the waveform near one emission. A single
peak may support multiple observations. These measurements do not identify defects.

Use 4 ms Hann frames at 1 ms steps and 4–10 kHz power as in BURSTS.md. Choose the
highest power with center at most 10 ms from the emission, breaking ties earlier.
Samples are on the original 24 kHz clock. The central five frames supply fraction_5ms
of the power in the 31 frames centered on that peak. Isolation is peak level minus
the higher maximum from 5 to 15 ms on either side. A negative value is possible.

Width in ms counts contiguous frame centers within 6 dB of the peak. If either side
reaches the edge of the 31-frame profile, width is a lower bound and censored is true.
Zero weight applies to inherited exclusions, posterior below 0.5, censored widths,
incomplete windows and unmeasurable peaks. Eligible phones divide the inherited
onset_weight equally within each word. Use shape_weight only for this measurement.
Verify CONTENTS.sha256 and shape-input.sha256 with sha256sum -c.
"""


def peak(features, sample):
    clock, power = features
    a, b = np.searchsorted(clock, [sample - 240, sample + 241])
    if a >= b or sample - 240 < clock[0] or sample + 240 > clock[-1]:
        return None, "edge"
    index = a + int(np.argmax(power[a:b]))
    if index < 15 or index + 15 >= len(power):
        return None, "edge"
    window = power[index - 15 : index + 16]
    if window[15] <= 1e-15:
        return None, "quiet"
    limit = window[15] * 10 ** (-0.6)
    left = right = 15
    while left and window[left - 1] >= limit:
        left -= 1
    while right < 30 and window[right + 1] >= limit:
        right += 1
    maximum = 10 * np.log10(window[15])
    flank = max(window[:11].max(), window[20:].max(), 1e-15)
    return {
        "peak_sample": int(clock[index]),
        "offset_ms": float((clock[index] - sample) / 24),
        "peak_dbfs": float(maximum),
        "isolation_db": float(maximum - 10 * np.log10(flank)),
        "fraction_5ms": float(window[13:18].sum() / window.sum()),
        "width_ms": right - left + 1,
        "censored": left == 0 or right == 30,
    }, "censored" if left == 0 or right == 30 else None


def label(word, features):
    items = []
    if word["onset_weight"] > 0 and (word["excluded"] or not word["phones"]):
        raise ValueError("Previously excluded word was assigned weight")
    for j, phone in enumerate(word["phones"]):
        result, issue = peak(features, phone["sample_24k"])
        reasons = list(word["excluded"])
        if phone["posterior"] < 0.5:
            reasons.append("low_probability")
        if issue:
            reasons.append(issue)
        items.append(
            {
                "phone": j,
                "symbol": phone["symbol"],
                "category": phone["category"],
                "shape": result,
                "excluded": reasons,
                "shape_weight": 0.0,
            }
        )
    eligible = [item for item in items if not item["excluded"]]
    for item in eligible:
        item["shape_weight"] = word["onset_weight"] / len(eligible)
    return {
        **{
            k: word[k]
            for k in (
                "id",
                "sha256",
                "family",
                "word",
                "index",
                "onset_weight",
                "excluded",
            )
        },
        "phones": items,
    }


def registration(path, pin):
    plan = read_pinned(path, pin)
    if (
        plan["kind"] != "phone_shape_v1"
        or digest(Path(bursts.__file__)) != plan["bursts"]
    ):
        raise ValueError("Invalid high-band plan")
    return plan


def package(args):
    plan = registration(args.plan, args.plan_sha256)
    root = args.corpus
    takes = index_by(read_rows(root, "takes.jsonl", plan["manifest"]), "id")
    labels = read_rows(root, "phones.jsonl", plan["manifest"])
    table = {(r["id"], r["index"]): r for r in labels}
    manifest = root / "CONTENTS.sha256"
    entries = {
        name: pin
        for pin, name in (
            line.split("  ", 1) for line in manifest.read_text().splitlines()
        )
    }
    if (
        not takes
        or len(labels) != len(table)
        or len(entries) != len(manifest.read_text().splitlines())
    ):
        raise ValueError("Empty corpus or repeated key")
    audio, metadata, rows = {}, {}, []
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
        features = bursts.high_power(checked_audio(root, name, audio[name]))
        for i, token in enumerate(words(take["text"])):
            word = table.pop((key, i))
            if (word["word"], word["family"], word["sha256"]) != (
                token,
                take["family"],
                audio[name],
            ):
                raise ValueError("Different phone annotation")
            rows.append(label(word, features))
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
            raise ValueError("Changed annotation or unexpected audio")
        metadata[name] = path.read_bytes()
    phones = [p for r in rows for p in r["phones"]]
    supported = [r for r in rows if any(p["shape_weight"] for p in r["phones"])]
    summary = {
        "plan_sha256": args.plan_sha256,
        "code_sha256": digest(Path(__file__)),
        "manifest": plan["manifest"],
        "recordings": len(audio),
        "words": len(rows),
        "phones": len(phones),
        "measured": sum(bool(p["shape"]) for p in phones),
        "eligible": sum(p["shape_weight"] > 0 for p in phones),
        "supported_words": len(supported),
        "supported_families": len({w["family"] for w in supported}),
        "eligible_classes": dict(
            Counter(p["category"] for p in phones if p["shape_weight"])
        ),
        "exclusions": dict(Counter(k for p in phones for k in p["excluded"])),
    }
    extra = {
        "SHAPE.md": NOTES.encode(),
        "shape-input.sha256": manifest.read_bytes(),
        "shape.json": encode(summary),
        "shape.jsonl": b"".join(map(encode, rows)),
    }
    if metadata.keys() & extra.keys():
        raise ValueError("Already annotated")
    verified_archive(root, args.out, audio, {**metadata, **extra})
    print(encode(summary).decode(), end="")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("plan", "corpus", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    package(cli.parse_args())
