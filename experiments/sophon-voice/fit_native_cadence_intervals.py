"""Fit a causal cadence mask against complete word and pause intervals."""

from argparse import ArgumentParser
import os
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import block_diag, csr_array

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, words, write_json
from fit_emitted_pause_boundary import HOP as PCM_HOP, RATE, acoustic_features, read_pcm
from fit_native_cadence_consensus import consensus_labels, measured_audio
from fit_native_cadence_mask import HOP_S, classify, features, labels, score, train
from native_pause_support import quiet_positions
from score_native_cadence_mask import key


CLOCKS = ("ctc", "whisper")
MASK_RETENTION_WEIGHT = .10
RESIDUAL_PENALTY = .02
MINIMUM_QUIET_BLOCKS = 3


def interval_weights(intervals, frames):
    """Integrate piecewise-constant mask weights through fractional mel frames."""
    spans = np.asarray(intervals, dtype=np.float64).reshape(-1, 2).clip(0., frames * HOP_S)
    boundaries = np.arange(frames + 1) * HOP_S
    return np.maximum(0., np.minimum(spans[:, 1, None], boundaries[None, 1:])
                      - np.maximum(spans[:, 0, None], boundaries[None, :-1]))


def word_ranges(intervals, clock):
    return {index: ((span[clock]["start_s"], span[clock]["end_s"]) if clock == "ctc" else span[clock])
            for index, span in intervals.items()}


def interior_gaps(spans):
    ordered = sorted(spans)
    return [(spans[left][1], spans[right][0]) for left, right in zip(ordered, ordered[1:])
            if right == left + 1 and spans[right][0] > spans[left][1]]


def quiet_gap_intervals(gaps, ends, quiet):
    """Use sustained PCM quiet inside matched lexical neighbors as pause evidence."""
    result = []
    for begin, end in gaps:
        candidates = np.flatnonzero(quiet & (ends - PCM_HOP >= round(begin * RATE)) & (ends <= round(end * RATE)))
        runs = np.split(candidates, np.flatnonzero(np.diff(candidates) != 1) + 1)
        result.extend(((ends[run[0]] - PCM_HOP) / RATE, ends[run[-1]] / RATE)
                      for run in runs if len(run) >= MINIMUM_QUIET_BLOCKS)
    return result


def projections(intervals, clock, frames, measured_gaps=None):
    spans = word_ranges(intervals, clock)
    words = interval_weights(list(spans.values()), frames).sum(axis=0, keepdims=True)
    gaps = interval_weights(interior_gaps(spans) if measured_gaps is None else measured_gaps, frames)
    return words, gaps[gaps.sum(axis=1) > 0.]


def matrices(rows, clock):
    words = block_diag([csr_array(row["projections"][clock][0]) for row in rows], format="csr")
    gaps = block_diag([csr_array(row["projections"][clock][1]) for row in rows], format="csr")
    word_duration = np.asarray(words.sum(axis=1)).ravel()
    gap_duration = np.asarray(gaps.sum(axis=1)).ravel()
    if np.any(word_duration <= 0.) or not len(gap_duration):
        raise ValueError(f"The {clock} interval fit requires word and gap coverage in every reader split")
    rate = np.array([row["ratio"] - 1. for row in rows])
    gap_rate = np.repeat(rate, [len(row["projections"][clock][1]) for row in rows])
    return (words.multiply((rate / word_duration)[:, None]).tocsr(),
            gaps.multiply(gap_rate[:, None]).tocsr(),
            gaps.multiply((gap_rate / gap_duration)[:, None]).tocsr(),
            np.array([row["human"][clock] for row in rows]))


def fit_residual(rows, variant):
    legacy = train([{**row, "labels": row["legacy_labels"]} for row in rows], variant, calibration_by_reader=True)
    values = np.concatenate([row["data"] for row in rows])
    values = (values - legacy["center"]) / legacy["scale"]
    design = np.column_stack((values, np.ones(len(values))))
    initial = np.r_[legacy["coefficients"], legacy["intercept"] - legacy["threshold"]]
    ramp = legacy["ramp_logits"]
    neutral_logits = design @ initial
    baseline = np.clip(neutral_logits / ramp, 0., 1.)
    targets = [matrices(rows, clock) for clock in CLOCKS]

    def objective(delta):
        logits = (neutral_logits + design @ delta) / ramp
        current = logits.clip(0., 1.)
        retention = current - baseline
        loss = MASK_RETENTION_WEIGHT * np.mean(retention ** 2) + RESIDUAL_PENALTY * np.mean(delta ** 2)
        gradient = 2. * MASK_RETENTION_WEIGHT / len(retention) * retention
        for words, _, gaps, human in targets:
            extension = words @ current
            word_error = np.log1p(extension) - human
            gap_error = gaps @ current
            loss += np.mean(word_error ** 2) + np.mean(gap_error ** 2)
            gradient += words.T @ (2. / len(human) * word_error / (1. + extension))
            gradient += gaps.T @ (2. / len(gap_error) * gap_error)
        gradient *= ((logits > 0.) & (logits < 1.)) / ramp
        return loss, design.T @ gradient + 2. * RESIDUAL_PENALTY / len(delta) * delta

    result = minimize(objective, np.zeros_like(initial), jac=True, method="L-BFGS-B", options={"maxiter": 300})
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"Cadence interval fit stopped: {result.message}")
    delta = result.x
    return legacy, {**legacy, "coefficients": (initial[:-1] + delta[:-1]).tolist(),
                    "intercept": float(legacy["intercept"] + delta[-1])}


def duration_scores(rows, profile):
    weights = np.concatenate([classify(row["mel"], profile) for row in rows])
    results = {}
    for clock in CLOCKS:
        words, gaps, _, human = matrices(rows, clock)
        results[clock] = {"word_cases": len(human), "gaps": gaps.shape[0],
                          "word_log_duration_mae": float(np.mean(np.abs(np.log1p(words @ weights) - human))),
                          "avg_pause_extension_ms": float(np.mean(gaps @ weights) * 1000.)}
    return {"frames": score(rows, profile), "word_clocks": results}


def fit(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Use an explicit CPU scope to fit cadence intervals")
    replay = read_pinned(args.root / "render/summary.json", args.render_sha256)
    mask = read_pinned(args.mask, replay["mask_fit_sha256"])
    timing = read_pinned(args.timing, replay["timing_fit_sha256"])
    anchors = read_pinned(args.anchors / "mels/summary.json", mask["mel_sha256"])
    original = {row["id"]: row for row in anchors["rows"]}
    clocks = {name: measured_audio(args.root, path, pin, catalog, name, args.render_sha256, model)
              for name, path, pin, catalog, model in (
                  ("ctc", args.ctc, args.ctc_sha256, "ctc-input.json", args.aligner_sha256),
                  ("whisper", args.whisper, args.whisper_sha256, "whisper-catalog.json", args.asr_sha256))}
    ratios = {row["id"]: row for group in timing["timing_pairs"].values() for row in group}
    registered = {row["id"]: row for row in mask["cases"]}
    cases = replay["rows"]
    original_render_directory = args.root / "render"
    if (not mask["passed"] or len(cases) != replay["cases"] or len(cases) != len(registered)
            or {row["id"] for row in cases} != registered.keys()):
        raise ValueError("Use every matched case in the original fitting run")
    rows = []
    for case in cases:
        ident = key(case, "stock")
        ctc, whisper = (clocks[name][ident] for name in CLOCKS)
        match = ratios[case["id"]]
        anchor = original[case["anchor"]]
        path = args.anchors / "mels" / anchor["mel"]
        stock_hash = case["arms"]["stock"]["sha256"]
        if (stock_hash != anchor["waveform_sha256"] or stock_hash != ctc["hash"] or stock_hash != whisper["input_sha256"]
                or digest(path) != anchor["mel_sha256"] or any(case[field] != match[field] or case[field] != registered[case["id"]][field]
                 for field in ("actor", "script_sha256", "style"))):
            raise ValueError("Cadence interval targets require the original waveform, script and reader on both clocks")
        mel = np.load(path, allow_pickle=False).astype(np.float64)
        frames = mel.shape[-1]
        consensus = supported_words(case["text"], ctc, whisper)
        measured_gaps = None
        if args.quiet_pause_support:
            path = original_render_directory / case["arms"]["stock"]["file"]
            if digest(path) != stock_hash:
                raise ValueError("Physical pause targets need the original stock waveform")
            ends, acoustic = acoustic_features(read_pcm(path))
            measured_gaps = quiet_gap_intervals(interior_gaps(word_ranges(consensus, "ctc")), ends, quiet_positions(acoustic))
        rows.append({**case, "mel": mel, "data": features(mel, mask["variant"]),
                     "labels": consensus_labels(case["text"], ctc, whisper, frames)[0],
                     "legacy_labels": labels(words(case["text"]), ctc, frames), "human": match["ratios"],
                     "ratio": timing["styles"][case["style"]]["graded_duration_ratios"]["100"],
                     "projections": {clock: projections(consensus, clock, frames, measured_gaps) for clock in CLOCKS}})
        print(f"Cadence interval evidence {len(rows)}/{len(cases)} {case['id']}", flush=True)
    folds = {}
    for actor in sorted({row["actor"] for row in rows}):
        held = [row for row in rows if row["actor"] == actor]
        scripts = {row["script_sha256"] for row in held}
        training = [row for row in rows if row["actor"] != actor and row["script_sha256"] not in scripts]
        original_profile, refined = fit_residual(training, mask["variant"])
        before, after = duration_scores(held, original_profile), duration_scores(held, refined)
        improved = all(after["word_clocks"][clock]["avg_pause_extension_ms"] < before["word_clocks"][clock]["avg_pause_extension_ms"]
                       and after["word_clocks"][clock]["word_log_duration_mae"] <= before["word_clocks"][clock]["word_log_duration_mae"]
                       for clock in CLOCKS)
        folds[actor] = {"fit_cases": len(training), "held_cases": len(held), "original": before,
                        "interval": after, "passed": improved and after["frames"]["passed"]}
        print(f"Cadence interval fold {actor} {'pass' if folds[actor]['passed'] else 'miss'}", flush=True)
    passed = all(row["passed"] for row in folds.values())
    write_json(args.out, {**mask, "passed": passed, "profile": fit_residual(rows, mask["variant"])[1] if passed else None,
                          "folds": {actor: row["interval"]["frames"] for actor, row in folds.items()},
                          "interval_folds": folds, "parent_render_sha256": args.render_sha256,
                          "base_mask_fit_sha256": replay["mask_fit_sha256"],
                          "pause_support": "stock-pcm-quiet" if args.quiet_pause_support else "recognizer-gaps",
                          "interval_word_clocks": {"ctc": args.ctc_sha256, "whisper": args.whisper_sha256}})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "mask", "anchors", "timing", "ctc", "whisper", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("render", "ctc", "whisper", "aligner", "asr"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--quiet-pause-support", action="store_true",
                        help="Require sustained original PCM quiet inside a gap with both adjacent words recognized")
    fit(parser.parse_args())
