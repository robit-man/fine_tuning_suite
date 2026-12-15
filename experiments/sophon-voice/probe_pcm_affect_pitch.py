"""Test length-preserving pitch-range control on sustained voiced Talker PCM."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from math import expm1
import os
from pathlib import Path

import numpy as np
from scipy.signal import butter, find_peaks, sosfiltfilt

from audit_affect_pitch_clock import compare_pitch
from audit_opening_breath import digest, read_pinned, write_json
from fit_emitted_pause_boundary import RATE, read_pcm
from score_affect_composed_pitch import panel
from score_affect_pitch_range import BASELINE, CANDIDATE, PITCH_HOP, track
from training_suite.training.sophon_voice.latent_targets import _wav


MIN_VOICED_FRAMES = 10
FADE_SAMPLES = RATE // 50
MAX_SHIFT_ST = 1.5


def pitch_marks(pitch, anchor):
    phase = np.cumsum(pitch / RATE)
    phase -= phase[anchor]
    crossings = np.arange(np.ceil(phase[0]), np.floor(phase[-1]) + 1.)
    return np.rint(np.interp(crossings, phase, np.arange(len(pitch)))).astype(int)


def resynthesize_region(source, original_hz, target_hz):
    """Move original pitch-synchronous grains while keeping sample positions and length."""
    if np.array_equal(original_hz, target_hz):
        return source
    reference = float(np.median(original_hz))
    filtered = sosfiltfilt(butter(3, min(750., 1.55 * reference), fs=RATE, output="sos"), source)
    anchor = int(np.argmax(filtered[:min(len(source), round(2. * RATE / reference))]))
    predicted = pitch_marks(original_hz, anchor)
    peaks, _ = find_peaks(filtered)
    if len(predicted) < 3 or not len(peaks):
        return source
    selected = []
    for mark in predicted:
        slack = .24 * RATE / original_hz[mark]
        nearby = peaks[np.abs(peaks - mark) <= slack]
        selected.append(int(nearby[np.argmax(filtered[nearby])]) if len(nearby) else int(mark))
    marks = np.unique(selected)
    destination = pitch_marks(target_hz, anchor)
    summed, weights = np.zeros(len(source)), np.zeros(len(source))
    for start in destination:
        index = int(np.argmin(np.abs(marks - start)))
        old = marks[index]
        preceding = old - marks[index - 1] if index else round(RATE / original_hz[old])
        following = marks[index + 1] - old if index + 1 < len(marks) else round(RATE / original_hz[old])
        left = min(preceding, start, old)
        right = min(following, len(source) - start - 1, len(source) - old - 1)
        taper = np.r_[.5 + .5 * np.cos(np.pi * np.arange(-left, 0) / preceding),
                      .5 + .5 * np.cos(np.pi * np.arange(right + 1) / following)]
        span = slice(start - left, start + right + 1)
        summed[span] += source[old - left:old + right + 1] * taper
        weights[span] += taper
    audible = np.divide(summed, weights, out=source.astype(float), where=weights > 1e-6)
    edge = np.minimum(np.arange(len(source)), np.arange(len(source))[::-1])
    mix = .5 - .5 * np.cos(np.pi * np.minimum(edge / FADE_SAMPLES, 1.))
    return np.rint((1. - mix) * source + mix * audible).clip(-32768, 32767).astype("<i2")


def apply_pitch_range(pcm, pitch_st, voiced, log_range, strength):
    if pcm.ndim != 1 or pcm.dtype != np.int16 or pitch_st.shape != voiced.shape or not 0. <= strength <= 1.5:
        raise ValueError("Use mono PCM16, the matched pYIN clock, and a registered strength")
    reliable = voiced & np.isfinite(pitch_st)
    if not strength or not reliable.any():
        return pcm, []
    changes = np.r_[False, np.abs(np.diff(pitch_st)) > 1.5]
    edges = np.flatnonzero(reliable & (~np.r_[False, reliable[:-1]] | changes))
    ends = np.flatnonzero(reliable & (~np.r_[reliable[1:], False] | np.r_[changes[1:], False])) + 1
    center = float(np.median(pitch_st[reliable]))
    output, edited = pcm.copy(), []
    for start, stop in zip(edges, ends, strict=True):
        if stop - start < MIN_VOICED_FRAMES:
            continue
        lo = max(0, start * PITCH_HOP)
        hi = min(len(pcm), (stop - 1) * PITCH_HOP)
        clock = np.arange(start, stop) * PITCH_HOP
        shift = pitch_st[start:stop] - center
        delta = np.clip(expm1(strength * log_range) * shift, -MAX_SHIFT_ST, MAX_SHIFT_ST)
        source_st = np.interp(np.arange(lo, hi), clock, pitch_st[start:stop])
        target_st = source_st + np.interp(np.arange(lo, hi), clock, delta)
        piece = pcm[lo:hi]
        changed = resynthesize_region(piece, np.exp2(source_st / 12.), np.exp2(target_st / 12.))
        if not np.array_equal(changed, piece):
            output[lo:hi] = changed
            edited.append([int(lo), int(hi)])
    return output, edited


def render_take(job):
    source_root, target_root, base, ident, grade, target, clip = job
    _, pitch, voiced = track((source_root, clip))
    original = read_pcm(source_root / clip["file"])
    candidate, edited = apply_pitch_range(original, pitch, voiced, target, grade / 100.)
    repeated, repeat_ranges = apply_pitch_range(original, pitch, voiced, target, grade / 100.)
    if len(candidate) != len(original) or not np.array_equal(candidate, repeated) or edited != repeat_ranges:
        raise ValueError("The waveform pitch prototype must repeat exactly at the original sample count")
    new = target_root / f"{ident}.wav"
    _wav(new, candidate.tobytes())
    checksum = digest(new)
    _, output_pitch, output_voiced = track((target_root, {"id": ident, "file": new.name, "samples": len(original),
                                                          "waveform_sha256": checksum}))
    measured = compare_pitch((pitch, voiced), (output_pitch, output_voiced), [(lo / RATE, hi / RATE) for lo, hi in edited])
    return {"id": ident, "source": base, "grade": grade, "sha256": checksum, "samples": len(original),
            "edit_intervals": edited, "measured_pitch": measured}


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or not 1 <= args.workers <= 4:
        raise ValueError("Use explicit bounded CPU scope for the waveform pitch prototype")
    plan, takes = panel(args)
    args.out.mkdir(mode=0o700)
    rendered = args.out / "render"
    rendered.mkdir(mode=0o700)
    tasks, controls = [], set()
    for case in plan["cases"]:
        controls.update((case["stock"], case["zero"], *case["arms"][BASELINE].values()))
        for grade, base in case["arms"][BASELINE].items():
            ident = case["arms"][CANDIDATE][grade]
            take = takes[base]
            tasks.append((args.root, rendered, base, ident, int(grade), plan["pitch_targets"][case["style"]],
                         {"id": base, "file": f"render/{base}.wav", "samples": take["replay_samples"],
                          "waveform_sha256": take["waveform_sha256"]}))
    for ident in sorted(controls):
        file = args.root / "render" / f"{ident}.wav"
        if digest(file) != takes[ident]["waveform_sha256"]:
            raise ValueError("A reference waveform changed")
        os.link(file, rendered / file.name)
    outputs = []
    with ProcessPoolExecutor(max_workers=args.workers) as workers:
        for count, row in enumerate(workers.map(render_take, tasks), 1):
            outputs.append(row)
            print(f"PCM pitch prototype {count}/{len(tasks)} {row['id']}", flush=True)
    write_json(args.out / "render.json", {"scope": "Offline pitch-synchronous waveform prototype on fitted Talker speech",
                                           "source_search_sha256": args.search_sha256, "source_render_sha256": args.render_sha256,
                                           "cases": plan["cases"], "original_tracks": len(controls), "rows": outputs})


def register(args):
    plan, original_takes = panel(args)
    replay = read_pinned(args.out / "render.json", args.replay_sha256)
    if (replay["source_search_sha256"] != args.search_sha256 or replay["source_render_sha256"] != args.render_sha256
            or replay["cases"] != plan["cases"]):
        raise ValueError("Use the same fitting scripts and anchors as the original pitch replay")
    render = args.out / "render"
    rows = {}
    for entry in replay["rows"]:
        key, source = entry["id"], entry["source"]
        if key in rows:
            raise ValueError("A pitch waveform identity appeared twice")
        before = render / f"{source}.wav"
        after = render / f"{key}.wav"
        stock = original_takes[source]
        if digest(before) != stock["waveform_sha256"] or digest(after) != entry["sha256"]:
            raise ValueError("An original or edited PCM file changed")
        original, edited = read_pcm(before), read_pcm(after)
        if original.shape != edited.shape or len(original) != entry["samples"] or len(original) != stock["replay_samples"]:
            raise ValueError("The edited waveform must retain its complete sample clock")
        previous = 0
        for start, end in entry["edit_intervals"]:
            if not previous <= start < end <= len(original) or not np.array_equal(original[previous:start], edited[previous:start]):
                raise ValueError("A waveform edit changed samples outside its registered voiced region")
            previous = end
        if not np.array_equal(original[previous:], edited[previous:]):
            raise ValueError("A waveform edit changed samples beyond its final registered region")
        rows[key] = {**stock, "id": key, "fixed_stock": source, "waveform_sha256": entry["sha256"],
                     "native_replay_exact": False, "pcm_repeat_exact": True}
    expected = {key for case in plan["cases"] for key in case["arms"][CANDIDATE].values()}
    if rows.keys() != expected:
        raise ValueError("The candidate does not cover the original case and strength inventory")
    controls = {key for case in plan["cases"] for key in (case["stock"], case["zero"], *case["arms"][BASELINE].values())}
    for key in controls:
        if digest(render / f"{key}.wav") != original_takes[key]["waveform_sha256"]:
            raise ValueError("A registered control was replaced")
        rows[key] = original_takes[key]
    write_json(render / "summary.json", {"scope": "Matched original Talker controls and repeated PCM pitch edits",
                                           "planned": len(rows), "completed": len(rows), "replay_exact": len(rows),
                                           "rows": [rows[key] for key in sorted(rows)]})
    write_json(args.out / "search.json", {**plan, "pitch_render_mode": "voiced-pcm", "waveform_replay_sha256": args.replay_sha256,
                                           "trials": {key: {"waveform_sha256": take["waveform_sha256"]} for key, take in rows.items()}})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--replay-sha256", help="Register a sealed waveform replay for independent scoring")
    for name in ("search", "render"):
        parser.add_argument(f"--{name}-sha256", required=True)
    args = parser.parse_args()
    (register if args.replay_sha256 else run)(args)
