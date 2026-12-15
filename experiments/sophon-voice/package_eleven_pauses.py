"""Preserve ElevenLabs originals and label timing and spectrum on the native 20 ms clock."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from audit_opening_breath import digest, read_pinned, words
from audit_pause_context import FRAME, energy, regions
from compare_eleven_word_boundaries import read_rows
from fit_emitted_pause_boundary import HOP, clock_labels
from label_transition_context import checked_audio, index_by
from package_eleven_word_boundaries import encode
from package_synthetic_speech import verified_archive

NOTES = """# Pauses and protected speech

Join pauses.jsonl to takes.jsonl by id and sha256. Keep each script family together across
speakers and delivery variants. Use the original 24 kHz mono PCM16 files for training only.
All existing annotations and exclusions remain available. Requested delivery controls,
model listening observations and recognizer evidence are distinct. Human review is open.

Each labels_10ms entry covers 240 samples, starting at sample zero. Speech from either
recognizer takes priority, including unmatched words. Both must anchor the words on either
side of a gap. Leave 10 ms clear of both words. Uncertain and edge regions are ungraded.
The ctc and whisper fields preserve recognized spans in seconds.

Each frame covers two of these entries. A gap needs two gap labels at the same boundary.
An interior frame also needs the preceding and following frames in that gap. Any speech
label marks the full frame as protected. A site is the zero-based next word index in
words.jsonl, or -1 outside a supported gap. Boundaries with no frames stay in the list.
Any partial final frame remains in the WAV and is counted in trailing_samples.

Spectrum arrays use dBFS power and a 40 ms symmetric Hann window centered at 10 + 20*i ms
with reflection at the complete-frame edges. Low spans 25 to 125 Hz, speech_band 150 to
4000 Hz and high above 4000 Hz. RMS covers the full spectrum. Peak frequency excludes DC.
eligible_interiors requires transcript agreement and consensus interiors. These are weak
timing labels only. Do not train every gap toward silence. Breaths, laughter and other
intentional sounds can occur inside a gap. No frame is marked as an audible defect.
Verify CONTENTS.sha256 and then pause-input.sha256 with sha256sum -c.
"""


def annotate(take, wave, ctc, whisper):
    key = take["id"]
    ref = words(take["text"])
    if (
        ctc["parent"] != key
        or whisper["id"] != key
        or whisper["reference"] != take["text"]
        or ctc["hash"] != take["sha256"]
        or whisper["input_sha256"] != take["sha256"]
        or take["samples"] != len(wave)
        or not ref
        or len(wave) < FRAME
        or take["word_clock_transcripts"] != {"ctc": ctc["decoded"], "whisper": whisper["transcript"]}
        or take["lexical_exact_both"] != (take["word_edits"] == {"ctc": 0, "whisper": 0})
    ):
        raise ValueError("Changed provider take or word clocks")
    for span in (*ctc["word_spans"], *whisper["words"]):
        if not 0 <= span["start_s"] <= span["end_s"] or not np.isfinite(span["end_s"]):
            raise ValueError("Invalid word span")
    ends = np.arange(1, len(wave) // FRAME * 2 + 1) * HOP
    labels, sites, _ = clock_labels(ends, ref, ctc, whisper)
    gap, core, speech = regions(labels, sites)
    site = np.where(gap, sites[::2], -1)
    states = np.select([speech, core, gap], ["speech", "interior", "margin"], default="ungraded")
    eligible = core & take["lexical_exact_both"]
    boundaries = []
    for i in range(1, len(ref)):
        boundaries.append(
            {
                "index": i,
                "left": ref[i - 1],
                "right": ref[i],
                "gap_frames": int((site == i).sum()),
                "interior_frames": int(((site == i) & core).sum()),
            }
        )
    return {
        "id": key,
        "sha256": take["sha256"],
        "labels_10ms": labels.tolist(),
        "ctc": ctc["word_spans"],
        "whisper": whisper["words"],
        "trailing_samples": len(wave) % FRAME,
        "frames": states.tolist(),
        "sites": site.tolist(),
        "boundaries": boundaries,
        "eligible_interiors": np.flatnonzero(eligible).tolist(),
        "spectrum": {k: v.round(5).tolist() for k, v in energy(wave).items()},
    }


def package(args):
    root = args.corpus
    takes = index_by(read_rows(root, "takes.jsonl", args.manifest_sha256), "id")
    ctc = index_by(read_pinned(args.ctc, args.ctc_sha256)["rows"], "parent")
    whisper = index_by(read_pinned(args.whisper, args.whisper_sha256)["rows"], "id")
    if not takes or takes.keys() != ctc.keys() or takes.keys() != whisper.keys():
        raise ValueError("Incomplete original provider captures")
    manifest = root / "CONTENTS.sha256"
    files = {k: v for v, k in (line.split("  ", 1) for line in manifest.read_text().splitlines())}
    rows, audio, meta = [], {}, {}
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
            raise ValueError("Expected original synthetic training data")
        audio[name] = files[name]
        wave = checked_audio(root, name, audio[name])
        rows.append(annotate(take, wave, ctc[key], whisper[key]))
        print(f"{len(rows)}/{len(takes)} {key}", flush=True)
    for name, pin in files.items():
        if name in audio:
            continue
        file = root / name
        if (
            not file.resolve(strict=True).is_relative_to(root.resolve())
            or name.endswith(".wav")
            or digest(file) != pin
        ):
            raise ValueError("Unexpected file or changed label")
        meta[name] = file.read_bytes()
    boundaries = [b for r in rows for b in r["boundaries"]]
    summary = {
        "manifest_sha256": args.manifest_sha256,
        "ctc_sha256": args.ctc_sha256,
        "whisper_sha256": args.whisper_sha256,
        "code_sha256": {
            name: digest(Path(__file__).with_name(name + ".py"))
            for name in (
                "package_eleven_pauses",
                "audit_pause_context",
                "fit_emitted_pause_boundary",
                "prepare_talker_word_alignment",
            )
        },
        "recordings": len(rows),
        "boundaries": len(boundaries),
        "frames": dict(Counter(f for row in rows for f in row["frames"])),
        "interior_sites": sum(b["interior_frames"] > 0 for b in boundaries),
        "eligible_interiors": sum(len(row["eligible_interiors"]) for row in rows),
        "eligible_recordings": sum(bool(row["eligible_interiors"]) for row in rows),
        "eligible_sites": sum(
            b["interior_frames"] > 0 for row in rows if row["eligible_interiors"] for b in row["boundaries"]
        ),
        "trailing_samples": sum(row["trailing_samples"] for row in rows),
    }
    extra = {
        "PAUSES.md": NOTES.encode(),
        "pauses.jsonl": b"".join(map(encode, rows)),
        "pause-input.sha256": manifest.read_bytes(),
        "pauses.json": encode(summary),
    }
    if extra.keys() & meta.keys():
        raise ValueError("Cannot overwrite existing annotations")
    verified_archive(root, args.out, audio, {**meta, **extra})
    print(encode(summary).decode(), end="")


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("corpus", "ctc", "whisper", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    for key in ("manifest", "ctc", "whisper"):
        cli.add_argument("--" + key + "-sha256", required=True)
    package(cli.parse_args())
