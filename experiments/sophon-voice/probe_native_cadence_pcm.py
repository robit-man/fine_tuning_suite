"""Evaluate packet-bounded time scaling of original Talker speech."""

import argparse
from itertools import accumulate
from math import exp
from pathlib import Path
import wave

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from probe_native_cadence import HOP, RATE, STRENGTHS, frame_targets, panel, segments


DECODER_CHUNK_FRAMES = 16
WINDOW_SAMPLES = 720
SEARCH_SAMPLES = 168
WORD_EDGE_GUARD = RATE // 50
MIN_WORD_INTERIOR = 2 * WINDOW_SAMPLES
JOIN_WINDOW = RATE // 60
JOIN_SLACK = RATE // 160
MIN_JOIN_CORRELATION = .90
MIN_JOIN_RMS = 32768 * 10 ** (-38 / 20)


def packet_boundaries(batches, samples):
    ready = [min(samples, count * DECODER_CHUNK_FRAMES * HOP) for count in accumulate(batches)]
    if not ready or ready[-1] != samples or any(a >= b for a, b in zip((0, *ready), ready)):
        raise ValueError("Archived native decode bursts do not cover the original waveform")
    return [0, *ready]


def overlap_add(source, source_edges, target_edges):
    """Place phase-matched original samples using only this packet."""
    if np.array_equal(source_edges, target_edges):
        return source
    size = int(target_edges[-1])
    window = min(WINDOW_SAMPLES, len(source), size)
    step = max(1, window // 2)
    positions = sorted(set(range(0, size - window, step)) | {size - window})
    if len(positions) == 1:
        # This only occurs on packets shorter than the overlap window.
        return np.rint(np.interp((np.arange(size) + .5) * len(source) / size - .5,
                                 np.arange(len(source)), source)).astype("<i2")
    taper = np.maximum(np.hanning(window), .001)
    audio = np.zeros(size)
    weights = np.zeros(size)
    original = source.astype(np.float64)
    for frame, output in enumerate(positions):
        if frame == 0:
            start = 0
        elif frame == len(positions) - 1:
            start = len(source) - window
        else:
            center = np.interp(output + window / 2, target_edges, source_edges)
            guess = int(np.clip(round(center - window / 2), 0, len(source) - window))
            lo = max(start, guess - SEARCH_SAMPLES)
            hi = max(lo, min(guess + SEARCH_SAMPLES, len(source) - window))
            overlap = positions[frame - 1] + window - output
            past = audio[output:output + overlap] / weights[output:output + overlap]
            search = original[lo:hi + overlap]
            energy = np.r_[0., np.cumsum(search ** 2)]
            similarity = np.correlate(search, past) / np.sqrt(np.maximum(1., energy[overlap:] - energy[:-overlap]))
            start = (lo + int(np.argmax(similarity - .0001 * np.abs(np.arange(lo, hi + 1) - guess)))
                     if np.any(past) else guess)
        audio[output:output + window] += original[start:start + window] * taper
        weights[output:output + window] += taper
    return np.rint(audio / weights).clip(-32768, 32767).astype("<i2")


def packet_scale(pcm, packet_edges, source_edges, target_edges):
    """Limit each time-scale search to already available source audio."""
    if len(pcm) != source_edges[-1] or packet_edges[-1] != len(pcm):
        raise ValueError("Cadence plan and packet clock differ from original PCM")
    output = []
    for start, stop in zip(packet_edges[:-1], packet_edges[1:], strict=True):
        pieces = np.array([start, *[point for point in source_edges if start < point < stop], stop])
        mapped = np.rint(np.interp(pieces, source_edges, target_edges)).astype(int)
        if np.any(np.diff(mapped) <= 0):
            raise ValueError("A packet cadence interval collapsed at the sample clock")
        output.append(overlap_add(pcm[start:stop], pieces - start, mapped - mapped[0]))
    result = np.concatenate(output)
    if len(result) != target_edges[-1]:
        raise ValueError("Packet retiming did not realize the registered output duration")
    return result


def pitch_period_splice(pcm, delta, *, ordered=False, peak_delta=None):
    """Add or remove a similar-phase interval with one crossfade."""
    if not delta:
        return None
    width = len(pcm)
    limit = width // 4
    requested = abs(delta)
    floor = RATE // 500
    if ordered:
        shifts = np.arange(floor, limit + 1)
    else:
        shifts = np.arange(max(floor, requested - JOIN_SLACK), min(limit, requested + JOIN_SLACK) + 1)
    if not len(shifts):
        return None
    direction = 1 if delta > 0 else -1
    largest = shifts[-1]
    before, after = (largest, 0) if direction > 0 else (0, largest)
    available = width - JOIN_WINDOW - before - after
    if available < 0:
        return None
    pivots = sorted({before + round(available * fraction) for fraction in (.25, .5, .75)})
    segments = np.lib.stride_tricks.sliding_window_view(pcm.astype(np.float32), JOIN_WINDOW)
    matches = []
    for pivot in pivots:
        following = pivot - direction * shifts
        frame = segments[pivot]
        reference = frame - frame.mean()
        reference_norm = np.linalg.norm(reference)
        if reference_norm < MIN_JOIN_RMS * np.sqrt(JOIN_WINDOW):
            continue
        options = segments[following]
        centered = options - options.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(centered, axis=1)
        similarity = (centered @ reference) / np.maximum(1., norms * reference_norm)
        ratio = norms / reference_norm
        usable = (similarity >= MIN_JOIN_CORRELATION) & (ratio >= .65) & (ratio <= 1.55)
        matches.append((pivot, following, similarity, usable))

    if peak_delta is not None:
        peak = abs(peak_delta)
        capacity = max((int(shifts[usable & (shifts <= peak)].max(initial=0))
                        for _, _, _, usable in matches), default=0)
        if not capacity:
            return None
        requested = round(min(1., requested / peak) * capacity)
    else:
        capacity = limit

    best = None
    for pivot, following, similarity, usable in matches:
        distance = np.abs(shifts - requested)
        if ordered:
            # Fixed candidates give stronger requests a chance to keep a valid
            # smaller join. Zero remains preferable to an excessive stretch.
            usable &= (distance < requested) & (shifts <= min(capacity, requested + JOIN_SLACK))
            preference = .5 * similarity - distance
        else:
            preference = similarity - .1 * distance / JOIN_SLACK
        if not usable.any():
            continue
        ranks = np.where(usable, preference, -np.inf)
        selected = ranks.argmax()
        if best is None or ranks[selected] > best[0]:
            best = ranks[selected], pivot, following[selected], similarity[selected]
    if best is None:
        return None
    _, pivot, following, similarity = best
    taper = .5 - .5 * np.cos(np.linspace(0., np.pi, JOIN_WINDOW))
    joined = np.rint(segments[pivot] * (1. - taper) + segments[following] * taper).astype("<i2")
    return np.concatenate((pcm[:pivot], joined, pcm[following + JOIN_WINDOW:])), float(similarity)


def scale_word_interiors(pcm, packet_edges, spans, target_samples, *, pitch_period_join=False, ordered=False,
                         peak_samples=None):
    """Retain word edges and all adjacent speech at their original PCM values."""
    output, edits, previous, offset = [], [], 0, 0
    packets = list(zip(packet_edges[:-1], packet_edges[1:], strict=True))
    peaks = [None] * len(spans) if peak_samples is None else peak_samples
    for (first, last, kind), length, peak in zip(spans, target_samples, peaks, strict=True):
        change = length - (last - first) * HOP
        if kind != "word" or not change:
            continue
        start = first * HOP + WORD_EDGE_GUARD
        stop = last * HOP - WORD_EDGE_GUARD
        left, right = max(((max(start, lo), min(stop, hi)) for lo, hi in packets),
                          key=lambda edges: edges[1] - edges[0])
        width = right - left
        if width < MIN_WORD_INTERIOR:
            continue
        limit = width // 4
        delta = min(limit, max(-limit, change))
        match = None
        if pitch_period_join:
            peak_delta = None if peak is None else peak - (last - first) * HOP
            if peak_delta is not None:
                delta = change
            warped = pitch_period_splice(pcm[left:right], delta, ordered=ordered, peak_delta=peak_delta)
            if warped is None:
                continue
            resized, match = warped
            delta = len(resized) - width
        else:
            resized = overlap_add(pcm[left:right], np.array([0, width]), np.array([0, width + delta]))
        output.extend((pcm[previous:left], resized))
        edits.append({"source": [left, right], "output": [left + offset, right + offset + delta],
                      "requested_delta_samples": change, "applied_delta_samples": delta})
        if match is not None:
            edits[-1]["join_correlation"] = match
        previous = right
        offset += delta
    if not edits:
        return pcm, edits
    output.append(pcm[previous:])
    return np.concatenate(output), edits


def archive_pcm(path, record):
    if not record["native_replay_exact"] or digest(path) != record["waveform_sha256"]:
        raise ValueError(f"Cadence input differs from the pinned original Talker waveform: {path.name}")
    with wave.open(str(path), "rb") as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate(), stream.getnframes()) != (
                1, 2, RATE, record["replay_samples"]):
            raise ValueError("Cadence requires the original 24 kHz mono sample clock")
        return np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2")


def run(args):
    from training_suite.training.sophon_voice.latent_targets import _wav

    cases = panel(args, cohort=args.cohort)
    stock = read_pinned(args.stock / "summary.json", args.stock_sha256)
    source = read_pinned(args.stock / "source.json", args.stock_source_sha256)
    if source["arm"] != "stock" or source["sample_rate_hz"] != RATE:
        raise ValueError("Cadence must use the original Talker stock capture")
    captures = {row["id"]: row for row in stock["rows"]}
    originals, results = {}, {}
    args.out.mkdir(mode=0o700)
    for index, (key, case) in enumerate(cases.items(), 1):
        name = case["native"]
        row = captures[name]
        if name not in originals:
            originals[name] = archive_pcm(args.stock / (name + ".wav"), row)
        stock_pcm = originals[name]
        if len(stock_pcm) % HOP:
            raise ValueError("Native stock waveform is not on the exact mel clock")
        boundaries = packet_boundaries(row["native_decoder_batches"], len(stock_pcm))
        pieces, anchors = segments(case["anchors"], len(stock_pcm) // HOP)
        source_edges = [0, *[stop * HOP for _, stop, _ in pieces]]

        def render_for_amount(amounts, strength):
            target_edges = [0, *accumulate(length * HOP for length in frame_targets(pieces, amounts, strength))]
            return packet_scale(stock_pcm, boundaries, source_edges, target_edges)

        audio = {"stock": stock_pcm, "matched": stock_pcm}
        edits = {}
        if args.word_interior:
            word_amount = case["amounts"]["word"]
            peak_samples = None
            if args.calibrate_pitch_join:
                peak_factor = exp(max(STRENGTHS.values()) * word_amount)
                peak_samples = [round((last - first) * HOP * peak_factor) for first, last, _ in pieces]
            for arm, strength in STRENGTHS.items():
                if args.ordered_pitch_join:
                    factor = exp(strength * word_amount)
                    targets = [round((last - first) * HOP * (factor if kind == "word" else 1.))
                               for first, last, kind in pieces]
                else:
                    targets = [length * HOP for length in frame_targets(pieces, {"word": word_amount}, strength)]
                audio[arm], edits[arm] = scale_word_interiors(stock_pcm, boundaries, pieces, targets,
                                                             pitch_period_join=args.pitch_period_join,
                                                             ordered=args.ordered_pitch_join, peak_samples=peak_samples)
        else:
            for arm, strength in STRENGTHS.items():
                audio[arm] = render_for_amount(case["amounts"], strength)
            audio["uniform"] = packet_scale(stock_pcm, boundaries, [0, len(stock_pcm)], [0, len(audio["local"])])
            audio["gap_only"] = render_for_amount({"gap": case["amounts"]["gap"]}, 1.)
        arms = {}
        for arm, pcm in audio.items():
            path = args.out / f"{key}-{arm}.wav"
            _wav(path, pcm.tobytes())
            arms[arm] = {"file": path.name, "sha256": digest(path), "samples": len(pcm)}
        if any(arms[name]["sha256"] != row["waveform_sha256"] for name in ("stock", "matched")):
            raise ValueError("Cadence zero strength must preserve original Talker WAV bytes")
        results[key] = {**case, "anchors": list(anchors.values()), "arms": arms,
                        "text": row["tagged_text"], "language": row["language"]}
        if edits:
            results[key]["word_interior_edits"] = edits
        print(f"progress {index}/{len(cases)} {key}", flush=True)
    write_json(args.out / "renders.json", {"scope": "Time scaling of original Talker PCM inside archived decoder packets.",
                                           "source_sha256": digest(Path(__file__)), "fit_sha256": args.fit_sha256,
                                           "voice_sha256": source["voice_sha256"], "exact_stock": len(originals),
                                           "stock_sha256": args.stock_sha256, "stock_source_sha256": args.stock_source_sha256,
                                           "cohort": args.cohort,
                                           "word_interiors_only": args.word_interior,
                                           "pitch_period_join": args.pitch_period_join,
                                           "ordered_pitch_join": args.ordered_pitch_join,
                                           "calibrated_pitch_join": args.calibrate_pitch_join,
                                           "timing": "Fixed offline stock word boundaries",
                                           "packet_clock": "Original archived Talker decoder bursts",
                                           "cases": results})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("registration", "anchors", "fit", "stock", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("fit", "stock", "stock-source"):
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--cohort", choices=("train", "validation"), default="validation")
    cli.add_argument("--word-interior", action="store_true", help="Protect word edges and all samples between words")
    cli.add_argument("--pitch-period-join", action="store_true", help="Join similar-phase samples with one crossfade")
    cli.add_argument("--ordered-pitch-join", action="store_true", help="Choose from a fixed set of pitch-matched joins")
    cli.add_argument("--calibrate-pitch-join", action="store_true", help="Scale strengths within the feasible timing range")
    args = cli.parse_args()
    if args.pitch_period_join and not args.word_interior:
        cli.error("--pitch-period-join requires --word-interior")
    if args.ordered_pitch_join and not args.pitch_period_join:
        cli.error("--ordered-pitch-join requires --pitch-period-join")
    if args.calibrate_pitch_join and not args.ordered_pitch_join:
        cli.error("--calibrate-pitch-join requires --ordered-pitch-join")
    run(args)
