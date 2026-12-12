"""Propose listening windows for text-aligned human cues without using protected word audio."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile

from audit_opening_breath import digest, read_pinned, words, write_json
from prepare_talker_word_alignment import anchors_on_reference


GUARD_SECONDS = .04
FRAME_SECONDS = .02


def protected_gap(reference, clocks, index, seconds):
    """Intersect the gaps from both word clocks after protecting adjacent words."""
    if index < 0 or index > len(reference):
        raise ValueError("Cue insertion index is outside the reference")
    neighbors = range(max(0, index - 2), min(len(reference), index + 2))
    left = reference[max(0, index - 2):index]
    right = reference[index:index + 2]
    for context in (left, right):
        if context and sum(reference[i:i + len(context)] == context for i in range(len(reference))) != 1:
            return None, "repeated_neighbor_words"
    if any(word not in clock for clock in clocks for word in neighbors):
        return None, "neighbor_words_unavailable"
    before = [clock[index - 1]["end_s"] for clock in clocks] if left else []
    after = [clock[index]["start_s"] for clock in clocks] if right else []
    start = max(before) + GUARD_SECONDS if before else 0.
    end = min(after) - GUARD_SECONDS if after else seconds
    if not 0 <= start < end <= seconds or end - start < 2 * FRAME_SECONDS:
        return None, "no_protected_window"
    return (start, end), None


def acoustic_window(signal, rate, gap):
    """Find energy support inside the protected gap for later listening."""
    start, end = round(gap[0] * rate), round(gap[1] * rate)
    frame = max(1, round(FRAME_SECONDS * rate))
    count = (end - start) // frame
    samples = signal[start:start + count * frame].reshape(count, frame, -1)
    level = np.sqrt(np.mean(np.square(samples), axis=(1, 2)))
    active = np.flatnonzero(level > max(10 ** (-55 / 20), level.max() * 10 ** (-28 / 20)))
    if len(active) < 2:
        return None
    return {
        "start_s": (start + int(active[0]) * frame) / rate,
        "end_s": (start + (int(active[-1]) + 1) * frame) / rate,
        "active_frames": len(active),
        "reaches_window_edge": bool(active[0] == 0 or active[-1] == count - 1),
    }


def run(args):
    panel = read_pinned(args.registration, args.registration_sha256)["review"]
    observations = []
    for path, pin in ((args.ctc, args.ctc_sha256), (args.whisper, args.whisper_sha256)):
        receipt = read_pinned(path, pin)
        rows = {row["parent"]: row for row in receipt["rows"]}
        if (receipt["input_sha256"] != args.registration_sha256 or
                len(rows) != len(receipt["rows"]) or rows.keys() != {row["parent"] for row in panel}):
            raise ValueError("Word clock does not match the registered cue recordings")
        observations.append(rows)

    results = []
    for row in panel:
        name = row["parent"]
        reference = words(row["annotation"])
        source = args.registration.parent / row["playback"]["file"]
        expected = row["playback"]["sha256"]
        if digest(source) != expected or any(clock[name]["hash"] != expected for clock in observations):
            raise ValueError(f"Point cue timing source changed: {name}")
        clocks = [anchors_on_reference(reference, clock[name]) for clock in observations]
        signal, rate = soundfile.read(source, dtype="float32", always_2d=True)
        seconds = len(signal) / rate
        locations = Counter(cue["word_index"] for cue in row["cue_anchors"])
        for cue in row["cue_anchors"]:
            if locations[cue["word_index"]] != 1:
                gap, status = None, "multiple_cues_at_word_boundary"
            else:
                gap, status = protected_gap(reference, clocks, cue["word_index"], seconds)
            proposal = acoustic_window(signal, rate, gap) if gap is not None else None
            results.append({
                "recording": name, "fold": row["fold"], "audio_sha256": expected, **cue,
                "word_protected_gap_s": gap, "energy_support": proposal,
                "status": status or ("listening_candidate" if proposal else "insufficient_energy"),
            })

    counts = Counter((row["fold"], row["cue"], row["status"]) for row in results)
    write_json(args.out, {
        "scope": "Acoustic proposals with two ASR word clocks. Human verification is required for cue identity and acoustic endpoints.",
        "registration_sha256": args.registration_sha256, "ctc_sha256": args.ctc_sha256,
        "whisper_sha256": args.whisper_sha256, "guard_seconds": GUARD_SECONDS,
        "total_recordings": len(panel), "total_cues": len(results),
        "counts": [{"fold": fold, "cue": cue, "status": status, "count": count}
                   for (fold, cue, status), count in sorted(counts.items())],
        "rows": results,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for arg in ("registration", "ctc", "whisper", "out"):
        cli.add_argument(f"--{arg}", required=True, type=Path)
    for arg in ("registration", "ctc", "whisper"):
        cli.add_argument(f"--{arg}-sha256", required=True)
    run(cli.parse_args())
