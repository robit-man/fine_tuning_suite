"""Add final vowel and consonant trajectories to the verified synthetic training set."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from audit_final_activity import activity
from audit_opening_breath import digest, words
from compare_eleven_word_boundaries import read_rows
from label_transition_context import checked_audio, index_by
from package_eleven_word_boundaries import encode
from package_synthetic_speech import verified_archive

NOTES = """# Word endings

Join releases.jsonl to words.jsonl and phones.jsonl by id and zero-based index.
Each row retains the original training family and WAV hash. Keep all voices,
strengths and readings of one family in the same split. See takes.jsonl for
requested styles and separate model impressions. There are no human votes.

The path runs from the last vowel to the last phone in the word, including
vowel-only endings. Anchors are transcript-constrained emissions on a 20 ms
grid. These are approximate correspondences, not exact speech boundaries.
Each rms_dbfs entry covers 120 original PCM samples (5 ms) from start_sample_24k.
The curve covers 10 ms on either side of the outer anchors, with a power floor
of 1e-12. final_minus_vowel_db compares the last and first 20 ms. A vowel-only
path has one frame. Keep those separate from consonant release contrasts.

Use positive release_weight for training and normalize over eligible examples.
The weight inherits the word and phone exclusions. Missing vowels, incomplete
windows or any posterior below 0.5 along this path also exclude the word.
Excluded rows retain their evidence. Alignments and weights are task-specific.

Only the final word carries post_speech measurements, when both recognizers
provide word timing. Count complete 20 ms frames above -50 dBFS starting 250 ms
after the later word end. A null measurement is unknown. Zero complete frames
means insufficient recording time and provides no silence evidence. Treat the
window as descriptive even when the word is excluded from training. Hardware
noise, breath, articulation and deliberate events need separate assessment.
Verify every *.sha256 manifest from the archive root before use.
"""


def label(samples, phone, word, final):
    if (
        any(
            phone[k] != word[k]
            for k in ("id", "index", "family", "word", "training_weight")
        )
        or not set(word["excluded"]) <= set(phone["excluded"])
        or not np.isfinite(phone["onset_weight"])
        or phone["onset_weight"] < 0
        or bool(phone["onset_weight"]) == bool(phone["excluded"])
    ):
        raise ValueError("Different source words or eligibility")
    excluded = list(phone["excluded"])
    path = []
    for p in reversed(phone["phones"]):
        path.append(p)
        if p["category"] == "vowel":
            break
    path.reverse()
    curve = None
    if not path or path[0]["category"] != "vowel":
        excluded.append("missing_vowel")
    else:
        anchors = [p["sample_24k"] for p in path]
        if (
            any(not 0 <= p["posterior"] <= 1 for p in path)
            or any(not 0 <= t < len(samples) for t in anchors)
            or any(a >= b or (b - a) % 480 for a, b in zip(anchors, anchors[1:]))
        ):
            raise ValueError("Invalid final phone clock or probability")
        if any(p["posterior"] < 0.5 for p in path):
            excluded.append("weak_release")
        start, end = anchors[0] - 240, anchors[-1] + 240
        if start < 0 or end > len(samples):
            excluded.append("clipped_window")
        else:
            audio = np.asarray(samples[start:end], dtype=np.float64)
            power = (audio.reshape(-1, 120) ** 2).mean(1)

            def db(x):
                return 10 * np.log10(np.maximum(x, 1e-12))

            curve = {
                "start_sample_24k": start,
                "rms_dbfs": db(power).tolist(),
                "final_minus_vowel_db": float(
                    db(power[-4:].mean()) - db(power[:4].mean())
                ),
            }
    tail = None
    if final and word["alignment"] is not None:
        tail = activity(samples, word["word"], {0: word["alignment"]})
        # In this one-word call, "first" describes the final word alone.
        del tail["first_supported"]
    return {
        **{k: phone[k] for k in ("id", "index", "word", "family", "sha256")},
        "final_word": final,
        "path": path,
        "curve": curve,
        "post_speech": tail,
        "excluded": excluded,
        "release_weight": 0.0 if excluded else phone["onset_weight"],
    }


def package(root, pin, out):
    takes = index_by(read_rows(root, "takes.jsonl", pin), "id")
    manifest = root / "CONTENTS.sha256"
    lines = manifest.read_text().splitlines()
    pins = {name: sha for sha, name in (line.split("  ", 1) for line in lines)}
    if not takes or len(pins) != len(lines) or "consonants.jsonl" not in pins:
        raise ValueError("Expected a consonant archive")
    phones = iter(read_rows(root, "phones.jsonl", pin))
    labels = iter(read_rows(root, "words.jsonl", pin))
    audio, metadata, rows = {}, {}, []
    for key, take in takes.items():
        name = take["file"]
        if (
            name != f"provider/{key}.wav"
            or pins[name] != take["sha256"]
            or take["provider"] != "ElevenLabs"
            or not take["synthetic"]
            or take["model_id"] != "eleven_v4"
            or take["split"] != "train"
        ):
            raise ValueError("Changed provider recording")
        x = checked_audio(root, name, pins[name])
        text = words(take["text"])
        if not text or len(x) != take["samples"]:
            raise ValueError("Changed text or duration")
        audio[name] = pins[name]
        for i, token in enumerate(text):
            p, w = next(phones, None), next(labels, None)
            if (
                not p
                or not w
                or (p["id"], p["index"], p["word"], p["family"], p["sha256"])
                != (key, i, token, take["family"], pins[name])
            ):
                raise ValueError("Unexpected word sequence")
            rows.append(label(x, p, w, i == len(text) - 1))
    if next(phones, None) is not None or next(labels, None) is not None:
        raise ValueError("Unexpected extra word")
    for name, checksum in pins.items():
        if name in audio:
            continue
        path = root / name
        if (
            name.endswith(".wav")
            or not path.resolve(strict=True).is_relative_to(root.resolve())
            or digest(path) != checksum
        ):
            raise ValueError("Changed archive inventory")
        metadata[name] = path.read_bytes()
    good = [r for r in rows if r["release_weight"]]
    timed = [r["post_speech"] for r in rows if r["post_speech"] is not None]
    summary = {
        "code_sha256": digest(Path(__file__)),
        "activity_code_sha256": digest(
            Path(__file__).with_name("audit_final_activity.py")
        ),
        "input_sha256": pin,
        "recordings": len(takes),
        "words": len(rows),
        "eligible": len(good),
        "consonant_endings": sum(len(r["path"]) > 1 for r in good),
        "final_words": sum(r["final_word"] for r in good),
        "families": len({r["family"] for r in good}),
        "by_speaker": dict(Counter(takes[r["id"]]["speaker"] for r in good)),
        "by_requested_style": dict(
            Counter(takes[r["id"]]["requested_style"] for r in good)
        ),
        "by_final_phone": dict(Counter(r["path"][-1]["symbol"] for r in good)),
        "excluded": dict(Counter(k for r in rows for k in r["excluded"])),
        "timed_final_words": len(timed),
        "observable_tails": sum(t["complete_frames"] > 0 for t in timed),
        "observed_frames": sum(t["complete_frames"] for t in timed),
        "active_frames": sum(len(t["active_frames"]) for t in timed),
    }
    extra = {
        "RELEASES.md": NOTES.encode(),
        "releases-input.sha256": manifest.read_bytes(),
        "releases.json": encode(summary),
        "releases.jsonl": b"".join(map(encode, rows)),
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
