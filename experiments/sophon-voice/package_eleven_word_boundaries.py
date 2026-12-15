"""Build a standalone training set with word clocks, acoustic measurements and delivery labels."""

import json
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, words
from audit_word_onset_texture import local_band_power, measure
from package_synthetic_speech import verified_archive

README = """# ElevenLabs word boundaries

These original 24 kHz mono PCM16 WAVs are synthetic training data. Exclude all families and
variants from independent evaluation. Verify the archive with sha256sum -c CONTENTS.sha256.
Join takes.jsonl and words.jsonl by id. Each take includes its original file, SHA-256,
source text, requested delivery controls, two recognizers, acoustic contours and speech codes
at 25 Hz. Keep each take on its own clock. The voice name is the registered speaker label.
See coverage.json for available and missing combinations. Pending requests carry no labels.

Requested style and strength are synthesis instructions. Observed features and listening notes
are model impressions, with definitions and review limitations in delivery-review.json.
Human ratings are absent. Neither an unmarked feature nor a missing alignment means silence.

Each words.jsonl row uses a zero-based index and preserves both timings and their overlap.
Unresolved words have null measurements. For supported words, measure around the CTC start
from 30 ms before to 75 ms after, capped at the earlier of the Whisper end and the recording end.
The timing grid has 2 ms hops and 8 ms Hann windows. The high band covers 4 through 10 kHz.
The low band covers 250 Hz up to 4 kHz. Burst width follows the peak to the 6 dB drop on each side.
The largest sample step is measured on the original PCM. These peaks can be consonants.
Use the relative 5 ms RMS bins from 40 ms before through 80 ms after the CTC start to compare
attack envelopes. Null bins cross the edge of the recording. Bins may include adjacent speech.

For supervised boundary training, sample by training_weight. Each eligible script family has
equal mass, divided among eligible takes, then measured words. Transcript disagreement on
either recognizer or missing timing or acoustic evidence gives zero weight. Retain these cases
for inspection. The target field records membership in the initial onset list only.
"""


def envelope(pcm, onset):
    origin = round(onset * 24000)
    values = []
    for i in range(-8, 16):
        start = origin + 120 * i
        if start < 0 or start + 120 > len(pcm):
            values.append(None)
        else:
            power = np.mean(pcm[start : start + 120] ** 2)
            values.append(round(float(10 * np.log10(max(1e-12, power))), 3))
    return values


def annotate(row, pcm):
    tokens = words(row["text"])
    if len(pcm) != row["samples"] or not tokens or len(row["words"]) != len(tokens):
        raise ValueError("Invalid word or sample count")
    if row["lexical_exact_both"] != (row["word_edits"] == {"ctc": 0, "whisper": 0}):
        raise ValueError("Conflicting transcript labels")
    bands = local_band_power(pcm)
    labels = []
    for index, item in enumerate(row["words"]):
        if item["index"] != index or tokens[index] != item["word"]:
            raise ValueError("Changed word order")
        span = item["alignment"]
        attack = bins = None
        excluded = [] if row["lexical_exact_both"] else ["transcript"]
        if span is None:
            excluded.append("timing")
        else:
            onset = span["ctc"]["start_s"]
            end = min(span["whisper"][1], len(pcm) / 24000)
            if not 0 <= onset <= span["start_s"] < span["end_s"] <= end + 1e-6:
                raise ValueError("Invalid aligned word window")
            attack = measure(pcm, onset, end, *bands)
            bins = envelope(pcm, onset)
            if attack is None:
                excluded.append("attack")
        labels.append(
            {
                "id": row["id"],
                "family": row["script_family"],
                **item,
                "attack": attack,
                "rms_5ms_dbfs": bins,
                "excluded": excluded,
            }
        )
    return labels


def balance(rows):
    counts = Counter((row["family"], row["id"]) for row in rows if not row["excluded"])
    families = Counter(family for family, _ in counts)
    if not families:
        raise ValueError("No supported training words")
    for row in rows:
        family = row["family"]
        row["training_weight"] = (
            0.0 if row["excluded"] else 1.0 / (len(families) * families[family] * counts[family, row["id"]])
        )


def encode(data):
    return (json.dumps(data, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n").encode()


def package(root, manifest_sha256, plan_path, plan_sha256, out):
    manifest = root / "CONTENTS.sha256"
    if digest(manifest) != manifest_sha256:
        raise ValueError("Unexpected corpus")
    pins = {name: pin for pin, name in (line.split("  ", 1) for line in manifest.read_text().splitlines())}
    plan = read_pinned(plan_path, plan_sha256)
    if plan["provider"] != "ElevenLabs" or plan["sample_rate_hz"] != 24000:
        raise ValueError("Wrong provider or sample rate")
    requests = {r["id"]: r for r in plan["rows"]}
    if len(requests) != len(plan["rows"]) or any(
        r["split"] != "train" or not r["synthetic"] for r in requests.values()
    ):
        raise ValueError("Need distinct synthetic training requests")

    def records(name):
        if digest(root / name) != pins[name]:
            raise ValueError("Changed labels")
        for line in (root / name).read_text().splitlines():
            yield json.loads(line)

    sources = {}
    for pair in records("paired.jsonl"):
        take = pair["provider"]
        if pair["split"] != "train" or sources.setdefault(take["sha256"], take) != take:
            raise ValueError("Conflicting provider records")
    codes = read_pinned(root / "codec/codes.json", pins["codec/codes.json"])
    code_index = {r["sha256"]: r for r in codes["rows"]}
    if len(code_index) != len(codes["rows"]):
        raise ValueError("Duplicate speech codes")
    review = read_pinned(root / "delivery-review.json", pins["delivery-review.json"])
    takes, labels, files = [], [], {}
    for note in records("delivery.jsonl"):
        sha = note["sha256"]
        raw = sources.pop(sha)
        coded = code_index.pop(sha)
        key = note["id"]
        request = requests.pop(key)
        name = raw["file"]
        if (
            any(raw[k] != v for k, v in request.items())
            or any(
                note[k] != raw[k]
                for k in (
                    "id",
                    "file",
                    "speaker",
                    "split",
                    "text",
                    "lexical_exact_both",
                    "requested_style",
                    "requested_strength",
                )
            )
            or not note["family"] == raw["script_family"] == coded["family"]
            or coded["split"] != "train"
            or coded["id"] != key
            or coded["text"] != words(raw["text"])
            or name in files
            or pins[name] != sha
            or not (root / name).resolve(strict=True).is_relative_to(root.resolve())
        ):
            raise ValueError("Provider recording, controls or labels changed")
        pcm = pcm16(root / name, sha)
        files[name] = sha
        labels.extend(annotate(raw, pcm))
        takes.append(
            {
                **note,
                "synthetic": True,
                "provider": plan["provider"],
                "model_id": plan["model_id"],
                "codes": coded["codes"],
                "quiet_opening_eligible": coded["eligible"],
                **{
                    k: raw[k]
                    for k in (
                        "samples",
                        "language",
                        "requested_cue",
                        "cue_character_index",
                        "target_onsets",
                        "word_clock_transcripts",
                        "word_edits",
                        "acoustics",
                    )
                },
            }
        )
        print(f"{len(takes)}/{review['recordings']} {key}", flush=True)
    if sources or code_index or len(takes) != review["recordings"]:
        raise ValueError("Missing annotations")
    balance(labels)
    coverage = {
        "manifest_sha256": manifest_sha256,
        "plan_sha256": plan_sha256,
        "tokenizer_sha256": codes["tokenizer_sha256"],
        "builder_sha256": digest(Path(__file__)),
        "registered": len(plan["rows"]),
        "originals": len(takes),
        "duration_s": sum(r["samples"] for r in takes) / 24000,
        "exact": sum(r["lexical_exact_both"] for r in takes),
        "words": len(labels),
        "measured": sum(r["attack"] is not None for r in labels),
        "eligible": sum(r["training_weight"] > 0 for r in labels),
        "additional_measured": sum(r["attack"] is not None and not r["target"] for r in labels),
        "counts": {k: dict(Counter(r[k] for r in takes)) for k in ("speaker", "family", "requested_style")},
        "pending": [
            {k: r[k] for k in ("id", "speaker", "script_family", "requested_style", "estimated_characters")}
            for r in requests.values()
        ],
    }
    verified_archive(
        root,
        out,
        files,
        {
            "README.md": README.encode(),
            "coverage.json": encode(coverage),
            "delivery-review.json": encode(review),
            "takes.jsonl": b"".join(map(encode, takes)),
            "words.jsonl": b"".join(map(encode, labels)),
        },
    )
    return coverage


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("corpus", "plan", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    for key in ("manifest-sha256", "plan-sha256"):
        parser.add_argument("--" + key, required=True)
    args = parser.parse_args()
    result = package(args.corpus, args.manifest_sha256, args.plan, args.plan_sha256, args.out)
    print(json.dumps({k: v for k, v in result.items() if k not in ("counts", "pending")}))
