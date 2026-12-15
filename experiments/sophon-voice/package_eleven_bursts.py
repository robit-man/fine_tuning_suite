"""Label the time course of high-frequency energy at independently supported word starts."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from audit_opening_breath import digest, words
from compare_eleven_word_boundaries import read_rows
from label_transition_context import checked_audio, index_by
from package_eleven_word_boundaries import encode
from package_synthetic_speech import verified_archive

NOTES = """# Short attacks

Join bursts.jsonl with words.jsonl on id and index. All audio is original ElevenLabs
training PCM. Preserve training_weight, excluded, and the script family split. Human
review is open. A high measurement can represent an intentional consonant or breath.

The search window starts 30 ms before each supported CTC word start and ends 75 ms
after it or at the CTC end, whichever comes first. Each point is a full 4 ms symmetric
Hann window on a 1 ms grid, with no padding. The spectrum uses one-sided power at
4–10 kHz inclusive with 250 Hz bin spacing. Its level is dBFS with a -150 dB floor.
Times are sample indices at 24 kHz. Select the strongest high-band frame in that window.

profile_dbfs gives 31 measurements, from 15 ms before the peak through 15 ms after it.
The five central measurements contribute fraction_5ms of the total profile power.
isolation_db is the peak minus the louder of the two flank maxima. Each flank spans
5 to 15 ms from the peak inclusive. Negative values are possible near the search edge.
A missing clock, an incomplete profile or no measurable high band yields null metrics
and zero burst_weight. Excluded words retain their observations for audit only.
Higher isolation and fraction together indicate a shorter local event. Neither labels
a defect. The observations overlap in time. Count positions and families separately.

Check CONTENTS.sha256 and then burst-input.sha256 with sha256sum -c.
"""


def high_power(audio):
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim != 1 or x.size < 96 or not np.isfinite(x).all():
        raise ValueError("Expected finite 24 kHz mono audio")
    frames = np.lib.stride_tricks.sliding_window_view(x, 96)[::24]
    window = np.hanning(96)
    spec = np.fft.rfft(frames * window)
    power = 2 * np.square(abs(spec[:, 16:41])).sum(axis=1) / (96 * np.dot(window, window))
    return np.arange(len(power)) * 24 + 48, power


def locate(features, alignment):
    if alignment is None:
        return None, "timing"
    clock, power = features
    start = round(alignment["ctc"]["start_s"] * 24000)
    end = round(alignment["ctc"]["end_s"] * 24000)
    if not 0 <= start < end:
        raise ValueError("Invalid word interval")
    candidates = np.flatnonzero((clock >= start - 720) & (clock < min(start + 1800, end)))
    if not len(candidates):
        return None, "outside"
    peak = candidates[power[candidates].argmax()]
    if peak < 15 or peak + 15 >= len(power):
        return None, "edge"
    local = power[peak - 15 : peak + 16]
    if local[15] <= 1e-15:
        return None, "quiet"
    levels = 10 * np.log10(np.maximum(local, 1e-15))
    return {
        "peak_sample": int(clock[peak]),
        "offset_ms": float((clock[peak] - start) / 24),
        "profile_dbfs": levels.round(5).tolist(),
        "peak_dbfs": float(levels[15]),
        "isolation_db": float(levels[15] - max(levels[:11].max(), levels[20:].max())),
        "fraction_5ms": float(local[13:18].sum() / local.sum()),
    }, None


def package(args):
    root = args.corpus
    takes = index_by(read_rows(root, "takes.jsonl", args.manifest_sha256), "id")
    labels = read_rows(root, "words.jsonl", args.manifest_sha256)
    table = {(r["id"], r["index"]): r for r in labels}
    manifest = root / "CONTENTS.sha256"
    files = {name: pin for pin, name in (line.split("  ", 1) for line in manifest.read_text().splitlines())}
    if not takes or len(table) != len(labels) or len(files) != len(manifest.read_text().splitlines()):
        raise ValueError("Empty corpus or repeated key")
    audio, meta, rows = {}, {}, []
    for key, take in takes.items():
        name = take["file"]
        if (
            take["split"] != "train"
            or not take["synthetic"]
            or take["provider"] != "ElevenLabs"
            or take["language"] != "en"
            or take["model_id"] != "eleven_v4"
            or Path(key).name != key
            or name != f"provider/{key}.wav"
            or files[name] != take["sha256"]
        ):
            raise ValueError("Expected original synthetic training audio")
        audio[name] = files[name]
        features = high_power(checked_audio(root, name, audio[name]))
        for i, token in enumerate(words(take["text"])):
            word = table.pop((key, i))
            if (
                word["word"] != token
                or word["family"] != take["family"]
                or (
                    word["training_weight"] > 0
                    and (word["excluded"] or not take["lexical_exact_both"] or not word["alignment"])
                )
            ):
                raise ValueError("Inconsistent word evidence")
            event, issue = locate(features, word["alignment"])
            rows.append(
                {
                    **{k: word[k] for k in ("id", "family", "index", "word", "excluded", "training_weight")},
                    "sha256": audio[name],
                    "event": event,
                    "missing": issue,
                    "burst_weight": word["training_weight"] if event else 0.0,
                }
            )
        print(f"{len(audio)}/{len(takes)} {key}", flush=True)
    if table:
        raise ValueError("Unreferenced words")
    for name, pin in files.items():
        if name in audio:
            continue
        path = root / name
        if (
            not path.resolve(strict=True).is_relative_to(root.resolve())
            or name.endswith(".wav")
            or digest(path) != pin
        ):
            raise ValueError("Changed metadata or unregistered recording")
        meta[name] = path.read_bytes()
    summary = {
        "manifest_sha256": args.manifest_sha256,
        "code_sha256": digest(Path(__file__)),
        "recordings": len(audio),
        "words": len(rows),
        "measured": sum(r["event"] is not None for r in rows),
        "missing": dict(Counter(r["missing"] for r in rows if r["missing"])),
        "supervised": sum(r["burst_weight"] > 0 for r in rows),
        "families": len({r["family"] for r in rows if r["burst_weight"] > 0}),
    }
    extra = {
        "BURSTS.md": NOTES.encode(),
        "bursts.jsonl": b"".join(map(encode, rows)),
        "bursts.json": encode(summary),
        "burst-input.sha256": manifest.read_bytes(),
    }
    if meta.keys() & extra.keys():
        raise ValueError("Cannot overwrite annotations")
    verified_archive(root, args.out, audio, {**meta, **extra})
    print(encode(summary).decode(), end="")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--corpus", type=Path, required=True)
    cli.add_argument("--manifest-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    package(cli.parse_args())
