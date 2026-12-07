"""Find shared speech in the pinned v1 corpus and propagate existing positive source matches."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.io import wavfile
from scipy.signal import find_peaks

from tool_horizon_recording import file_sha, write_json


RATE = 16_000
ANCHOR_HALF_WIDTH = 64
ANCHOR_MIN_SPACING = 120
MIN_SHARED_SAMPLES = RATE
MIN_CORRELATION = 0.995
SUBSETS = {"candor_pause_handling": "pause.json", "candor_turn_taking": "turn_taking.json"}


def anchors(waveform):
    """A signed local pattern around a peak survives offsets and positive gain changes."""
    points, _ = find_peaks(np.abs(waveform), distance=ANCHOR_MIN_SPACING, height=0.007)
    points = points[(points >= ANCHOR_HALF_WIDTH) & (points + ANCHOR_HALF_WIDTH <= len(waveform))]
    neighborhoods = waveform[points[:, None] + np.arange(-ANCHOR_HALF_WIDTH, ANCHOR_HALF_WIDTH)] > 0
    rich = np.count_nonzero(neighborhoods[:, 1:] != neighborhoods[:, :-1], axis=1) >= 8
    for point, pattern in zip(points[rich], np.packbits(neighborhoods[rich], axis=1), strict=True):
        yield int(point), pattern.tobytes()


def verify_overlap(left, right, left_anchor, right_anchor):
    relative = right_anchor - left_anchor
    start = max(0, -relative)
    stop = min(len(left), len(right) - relative)
    if stop - start < MIN_SHARED_SAMPLES:
        return None
    segment = min(max(start, left_anchor - MIN_SHARED_SAMPLES // 2), stop - MIN_SHARED_SAMPLES)
    a = left[segment:segment + MIN_SHARED_SAMPLES].astype(np.float64)
    b = right[segment + relative:segment + relative + MIN_SHARED_SAMPLES].astype(np.float64)
    a, b = a - a.mean(), b - b.mean()
    if min(np.std(a), np.std(b)) < 0.003 or min(np.count_nonzero(abs(a) > 0.004),
                                               np.count_nonzero(abs(b) > 0.004)) < RATE // 5:
        return None
    correlation = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))
    if correlation < MIN_CORRELATION:
        return None
    return {"left_sample": segment, "right_sample": segment + relative,
            "verified_samples": MIN_SHARED_SAMPLES, "normalized_waveform_correlation": min(1.0, correlation)}


def shared_audio(clips):
    known = defaultdict(list)
    edges = []
    for right_id, right in clips.items():
        verified = set()
        for point, key in anchors(right):
            for left_id, earlier in known[key]:
                if left_id == right_id or left_id in verified:
                    continue
                match = verify_overlap(clips[left_id], right, earlier, point)
                if match is not None:
                    edges.append({"left": left_id, "right": right_id, **match})
                    verified.add(left_id)
            known[key].append((right_id, point))
    return edges


def components(clips, edges, source_hits):
    adjacent = defaultdict(set)
    for edge in edges:
        left, right = edge["left"], edge["right"]
        adjacent[left].add(right)
        adjacent[right].add(left)
    unseen = set(clips)
    groups = []
    for clip in sorted(clips):
        if clip not in unseen:
            continue
        pending, members = [clip], set()
        while pending:
            member = pending.pop()
            if member not in unseen:
                continue
            unseen.remove(member)
            members.add(member)
            pending.extend(adjacent[member] & unseen)
        witnessed = {member: sorted(source_hits[member]) for member in sorted(members & source_hits.keys())}
        ids = sorted({source_id for items in witnessed.values() for source_id in items})
        if len(members) > 1 or witnessed:
            groups.append({"clips": sorted(members), "existing_source_matches": witnessed, "source_ids": ids,
                           "new_audio_linked_clips": sorted(members - witnessed.keys()) if len(ids) == 1 else []})
    return groups


def load_clips(dataset, cohort):
    clips = {}
    for row in cohort["cases"]:
        subset = row["subset"]
        if subset not in SUBSETS:
            raise ValueError(f"unexpected benchmark subset: {subset}")
        number = int(row["case"])
        folder = dataset / subset / str(number)
        audio_path, annotation = folder / "input.wav", folder / SUBSETS[subset]
        if file_sha(audio_path) != row["input_sha256"] or file_sha(annotation) != row["annotation_sha256"]:
            raise ValueError(f"the pinned benchmark bytes changed: {subset}/{number}")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Chunk .* not understood, skipping it.", wavfile.WavFileWarning)
            rate, pcm = wavfile.read(audio_path)
        if rate != RATE or pcm.ndim != 1 or pcm.dtype not in (np.dtype("int16"), np.dtype("float32")):
            raise ValueError(f"unexpected audio format: {subset}/{number}")
        normalized = pcm.astype(np.float32) / 32768.0 if pcm.dtype == np.int16 else pcm
        if not np.isfinite(normalized).all():
            raise ValueError(f"nonfinite samples: {subset}/{number}")
        clips[f"{subset}/{number}"] = normalized
    if Counter(clip.split("/", 1)[0] for clip in clips) != {"candor_pause_handling": 216, "candor_turn_taking": 119}:
        raise ValueError("the complete registered v1 CANDOR clips are required")
    return clips


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "cohort", "source-matches", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    cohort = json.loads(args.cohort.read_text())
    clips = load_clips(args.dataset, cohort)
    prior = json.loads(args.source_matches.read_text())
    source_hits = {f"candor_pause_handling/{int(row['clip'])}": {match[0] for match in row["matches"]}
                   for row in prior["matches"]}
    if len(source_hits) != prior["clips_with_match"] or not source_hits.keys() <= clips.keys():
        raise ValueError("existing source matches do not bind to the frozen pause clips")
    edges = shared_audio(clips)
    groups = components(clips, edges, source_hits)
    added = Counter(clip.split("/", 1)[0] for group in groups for clip in group["new_audio_linked_clips"])
    write_json(args.out, {
        "scope": "Positive waveform matches among frozen benchmark clips. Unmatched audio retains unresolved lineage.",
        "cohort_sha256": file_sha(args.cohort), "source_matches_sha256": file_sha(args.source_matches),
        "dataset_revision": cohort["dataset_revision"], "clips_checked": len(clips),
        "minimum_verified_shared_samples": MIN_SHARED_SAMPLES, "minimum_correlation": MIN_CORRELATION,
        "previously_source_matched_clips": len(source_hits), "new_source_linked_clips": added,
        "cross_subset_waveform_links": sum(edge["left"].split("/")[0] != edge["right"].split("/")[0] for edge in edges),
        "waveform_links": edges, "connected_groups": groups,
    })


if __name__ == "__main__":
    main()
