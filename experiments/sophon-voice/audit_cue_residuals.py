"""Localize audible defects relative to edits in two independent native voice trials."""

from argparse import ArgumentParser
from pathlib import Path
import re

import numpy as np
from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, words, write_json
from audit_terminal_lead import prefix
from audit_training_phones import band_levels
from label_transition_context import checked_audio, index_by


def activity_parts(change, activity):
    """Count whole frames on each side, keeping a straddling frame separate."""
    if change is None or activity is None:
        return None
    first = change["identical_samples"]
    frames = activity["active_frames"]
    if (
        first < 0
        or frames != sorted(set(frames))
        or any(not 0 <= i < activity["complete_frames"] for i in frames)
    ):
        raise ValueError("Invalid activity clock")
    starts = [activity["start_sample"] + i * 480 for i in frames]
    before = sum(i + 480 <= first for i in starts)
    after = sum(i >= first for i in starts)
    return dict(before=before, across=len(frames) - before - after, after=after)


def measure_gap(wave, pos, ctc, whisper):
    """Describe the conservative region between raw clock estimates, including weak anchors."""
    reference = whisper["reference"]
    clocks = ctc["word_spans"], whisper["words"]
    if not 0 < pos < len(words(reference)):
        raise ValueError("Expected an internal word boundary")
    for clock in clocks:
        if [words(m["word"]) for m in clock] != [[w] for w in words(reference)]:
            return dict(status="disputed_transcript")
    supported = supported_words(reference, ctc, whisper)
    start = max(c[pos - 1]["end_s"] for c in clocks)
    end = min(c[pos]["start_s"] for c in clocks)
    left, right = round(start * 24000), round(end * 24000)
    if not (0 <= left <= len(wave) and 0 <= right <= len(wave)):
        raise ValueError("Word clock outside recording")
    n = (right - left) // 480
    if n <= 0:
        return dict(status="no_complete_frame")
    level = band_levels(wave[left : left + 480 * n].reshape(n, 480))
    active = level["total"] > -50
    return dict(
        status="supported" if {pos - 1, pos} <= supported.keys() else "weak_anchor",
        start=start,
        end=end,
        frames=n,
        active=int(active.sum()),
        bass_dominant=int((active & (level["bass"] > level["speech"])).sum()),
        high=int((active & (level["high"] > -50)).sum()),
    )


def comparison(x, opening, ending):
    if len(x) != len(opening) or not np.array_equal(x[12000:], opening[12000:]):
        raise ValueError("Opening model changed later samples")
    diff = np.flatnonzero(x != opening)
    return dict(
        last_opening_change=int(diff[-1]) if len(diff) else None,
        first_timing_change=prefix(x, ending)
        if not np.array_equal(x, ending)
        else None,
    )


def audit(plan):
    start, end = Path(plan["opening"]), Path(plan["timing"])
    report = read_pinned(start / "report/results.json", plan["report"])
    tails = read_pinned(end / "tails.json", plan["tails"])
    early, late = index_by(report["examples"], "id"), index_by(tails["rows"], "id")
    ctc = read_pinned(start / "native-stock/ctc/summary.json", plan["ctc"])
    whisper = read_pinned(start / "native-stock/whisper.json", plan["whisper"])
    a, b = index_by(ctc["rows"], "parent"), index_by(whisper["rows"], "id")

    def inspect(key, pos):
        example = early[key]
        row = late[key]
        original, learned = example["tracks"][:2]
        if (
            original["sha256"] != row["stock"]["sha256"]
            or a[key]["hash"] != original["sha256"]
            or b[key]["input_sha256"] != original["sha256"]
            or words(b[key]["reference"]) != words(row["text"])
            or Path(key).name != key
        ):
            raise ValueError("Cue references do not match")
        x, y = [
            checked_audio(start / "report", r["file"], r["sha256"])
            for r in (original, learned)
        ]
        z = checked_audio(end / "candidate", key + ".wav", row["candidate"]["sha256"])
        edits = comparison(x, y, z)
        change = row["first_change"]
        if edits["first_timing_change"] != (
            change["identical_samples"] if change else None
        ):
            raise ValueError("Timing intervention changed")
        return dict(
            id=key,
            seconds=len(x) / 24000,
            **edits,
            gap=measure_gap(x, pos, a[key], b[key]) if pos else None,
        )

    pairs = []
    for key, example in early.items():
        t = example["reference"]
        if "[laughter]" not in t and "<laughter>" not in t:
            continue
        other = (
            key.removesuffix("--tagged") + "--plain"
            if key.endswith("--tagged")
            else key.removesuffix("-terminal-laugh") + "-plain"
        )
        if words(re.sub(r"\[laughter\]|</?laughter>", "", t)) != words(
            early[other]["reference"]
        ):
            raise ValueError("Plain and requested texts differ")
        pre, _, post = t.partition("[laughter]")
        pos = len(words(pre)) if words(pre) and words(post) else None
        pairs.append(dict(cue=inspect(key, pos), plain=inspect(other, pos)))
    if not pairs or len(pairs) != plan["pairs"]:
        raise ValueError("Unexpected laughter coverage")
    return dict(
        pairs=pairs,
        activity={
            k: activity_parts(row["first_change"], row["candidate"]["activity"])
            for k, row in late.items()
            if row["first_change"]
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    write_json(
        args.out,
        dict(
            plan_sha256=args.plan_sha256,
            code_sha256=digest(Path(__file__)),
            **audit(read_pinned(args.plan, args.plan_sha256)),
        ),
    )
