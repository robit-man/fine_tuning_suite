"""Export the original training recordings with the exact opening supervision used by HiFT."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned
from compare_eleven_word_boundaries import read_rows
from fit_opening_rise import BIN, BINS, measure, quiet_waveforms, speech_guard, targets
from label_transition_context import index_by
from package_eleven_word_boundaries import encode
from package_synthetic_speech import verified_archive

NOTES = """# Opening supervision

Keep the original audio and annotations together. Read README.md and TRANSITIONS.md for the
word-level and delivery labels. Join rise.jsonl to takes.jsonl by id and sha256. All recordings
are synthetic training data. Keep repeated scripts together, including across speakers.
Do not use these scripts for independent evaluation.

Each row spans the first 80 ms in sixteen 5 ms bins of 120 original samples. Column 0 is
mean squared amplitude in full-scale units. Columns 1 to 6 are mean squared magnitudes from
a 120-point, unnormalized DFT using a symmetric Hann window. They group positive frequency
bins 1 through 60 in order, ten per group, with 200 Hz spacing. DC is excluded. These
spectral powers have a different scale from the waveform energy. The power array stays
linear. Use 10 log10 with a 1e-12 power floor for the dB values.

Each bin has one exclusion list. Empty means accepted for the quiet opening target.
The whole-take checks cover transcript agreement, first-word timing and activity in the
first 40 ms. Retain only bins ending at least 20 ms before the supported first word and
at or below -50 dBFS. An exclusion applies only to this target. An early sound could be
an intended breath, consonant or vocal event. No bin is labeled as a confirmed defect.

To reproduce rise-target.json, average accepted linear powers in each bin across variants
within a speaker and family, then families within each speaker, then speakers. Convert
to dB after averaging. Counts vary by bin. All rows are preserved, including exclusions.
The target file carries the training plan and fit digests. Verify the full contents with
sha256sum -c CONTENTS.sha256 and the original annotations with sha256sum -c rise-input.sha256.
"""


def annotate(row, wave):
    power = measure(wave)
    if not np.isfinite(power).all() or bool(row["excluded"]) == row["eligible"]:
        raise ValueError("Unverified power or eligibility")
    guard = speech_guard(row["first_word"]["start_s"]) if row["eligible"] else None
    reasons = []
    for i, level in enumerate(power[:, 0]):
        excluded = list(row["excluded"])
        if guard is not None and i >= guard:
            excluded.append("speech_guard")
        if level > 1e-5:
            excluded.append("active_bin")
        reasons.append(excluded)
    return {
        "id": row["id"],
        "sha256": row["sha256"],
        "speaker": row["speaker"],
        "family": row["family"],
        "first_word": row["first_word"],
        "take_eligible": row["eligible"],
        "take_excluded": row["excluded"],
        "power": power.tolist(),
        "excluded": reasons,
    }


def package(args):
    root = args.corpus
    plan = read_pinned(args.plan, args.plan_sha256)
    fit = read_pinned(args.fit, args.fit_sha256)
    codes = read_pinned(args.codes, plan["targets"])
    if (
        plan["kind"] != "opening_rise_v1"
        or fit["plan_sha256"] != args.plan_sha256
        or fit["training_code_sha256"] != digest(Path(__file__).with_name("fit_opening_rise.py"))
    ):
        raise ValueError("Changed opening supervision")
    manifest = root / "CONTENTS.sha256"
    takes = index_by(read_rows(root, "takes.jsonl", args.manifest_sha256), "id")
    labels = index_by(codes["rows"], "id")
    if takes.keys() != labels.keys() or len(takes) != fit["provider_rows"]:
        raise ValueError("Incomplete training recordings")
    waves = quiet_waveforms(root, plan["takes"], codes)
    ref, counts = targets(waves, codes)
    if (
        len(waves) != fit["quiet_rows"]
        or counts != fit["target_counts"]
        or not np.array_equal(ref, fit["target_db"])
    ):
        raise ValueError("Original training values changed")
    members = {k: v for v, k in (line.split("  ", 1) for line in manifest.read_text().splitlines())}
    audio, rows = {}, []
    for key, take in takes.items():
        row = labels[key]
        name = take["file"]
        if (
            name != f"provider/{key}.wav"
            or Path(key).name != key
            or take["split"] != "train"
            or not take["synthetic"]
            or members[name] != take["sha256"]
            or take["quiet_opening_eligible"] != row["eligible"]
            or any(take[k] != row[k] for k in ("sha256", "speaker", "family", "split"))
        ):
            raise ValueError("Invalid take or provenance")
        audio[name] = take["sha256"]
        rows.append(annotate(row, pcm16(root / name, take["sha256"])))
        print(f"{len(rows)}/{len(takes)} {key}", flush=True)
    if counts != [sum(not r["excluded"][i] for r in rows) for i in range(BINS)]:
        raise ValueError("Bin mask and training differ")
    meta = {}
    for name, pin in members.items():
        if name in audio:
            continue
        path = root / name
        if (
            not path.resolve(strict=True).is_relative_to(root.resolve())
            or digest(path) != pin
            or name.endswith(".wav")
        ):
            raise ValueError("Unexpected file or changed metadata")
        meta[name] = path.read_bytes()
    stats = {
        "target_db": ref.tolist(),
        "counts": counts,
        "sample_rate": 24000,
        "samples_per_bin": BIN,
        "fit_sha256": args.fit_sha256,
        "plan_sha256": args.plan_sha256,
        "input_manifest_sha256": args.manifest_sha256,
        "builder_sha256": digest(Path(__file__)),
        "recordings": len(rows),
        "eligible_recordings": len(waves),
    }
    extra = {
        "rise.jsonl": b"".join(map(encode, rows)),
        "RISE.md": NOTES.encode(),
        "rise-input.sha256": manifest.read_bytes(),
        "rise-target.json": encode(stats),
    }
    if meta.keys() & extra.keys():
        raise ValueError("Cannot overwrite existing labels")
    verified_archive(root, args.out, audio, {**meta, **extra})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for key in ("corpus", "codes", "plan", "fit", "out"):
        cli.add_argument("--" + key, type=Path, required=True)
    for key in ("manifest-sha256", "plan-sha256", "fit-sha256"):
        cli.add_argument("--" + key, required=True)
    package(cli.parse_args())
