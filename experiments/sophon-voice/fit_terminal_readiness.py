"""Train a conservative, causal completion readout on paired human and Talker endpoints."""

from argparse import ArgumentParser
from functools import partial
from pathlib import Path

import numpy as np
import torch
from audit_opening_breath import digest, read_pinned, words, write_json
from fit_punctuation_advance import cadence_endings, evaluate, fit, load_corpus
from prepare_talker_codec_alignment import emitted_codes
from safetensors.torch import load_file
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from tokenizers import Tokenizer

from training_suite.sophon_speech import MARKUP
from training_suite.training.sophon_voice.terminal_readiness import (
    DURATION_FEATURES,
    FEATURES,
    features,
)


def terminal_frames(row, path, suffix, *, linear_time=False):
    if digest(path) != row["latent_sha256"]:
        raise ValueError("Unexpected latent sample")
    frames = load_file(path)["frames"].float()
    clock = row["text_alignment"]
    cursor = torch.tensor(clock["pre_step_cursors"], dtype=torch.long)
    length = len(clock["token_ids"])
    if (
        len(cursor) != len(frames)
        or frames.ndim != 2
        or emitted_codes(len(cursor)) * 960 != row["replay_samples"]
        or not frames.isfinite().all()
        or not torch.all(cursor[1:] >= cursor[:-1])
        or torch.any((cursor < 0) | (cursor >= length))
    ):
        raise ValueError("Invalid native frame clock")
    start = suffix[0] - 1 if suffix else length
    active = (cursor >= start) & (cursor < length - 1)
    position = torch.arange(len(cursor))
    entered = torch.cummax(
        torch.where(torch.cat([torch.tensor([True]), cursor[1:] != cursor[:-1]]), position, 0), 0
    ).values
    age = active.long().cumsum(0) - 1
    indices = position[active & (position > 0)]
    prev = frames[indices - 1]
    earlier = torch.where((indices >= 2)[:, None], frames[(indices - 2).clamp_min(0)], 0.0)
    values = features(
        age[indices], (position - entered)[indices], cursor[indices] > start, prev, earlier, linear_time=linear_time
    )
    ticks = np.array([emitted_codes(int(step)) * 0.04 for step in indices], dtype=np.float64)
    return ticks, values.numpy().astype(np.float64), np.ones(len(indices), bool), frames.shape[1]


def logit(model, row):
    return row.features @ model[0] + model[1]


def fit_duration(rows, *, focus=None):
    """Regress signed time past the aligned deadline, measured in average Talker steps."""
    step_s = emitted_codes(26) * 0.04 / 26
    x = np.concatenate([r.features for r in rows])
    target = np.concatenate([(r.ticks - r.deadline) / step_s for r in rows])
    if not (np.any(target < 0) and np.any(target >= 0)):
        raise ValueError("Duration fit needs frames on both sides of completion")
    # Equal total weight per recording even for very long native stalls.
    weights = np.concatenate([np.full(len(r.ticks), 1.0 / len(r.ticks)) for r in rows])
    if focus is not None:
        if not np.isfinite(focus) or focus <= 0:
            raise ValueError("Expected a positive focus scale")
        local = [
            1 / (1 + ((r.ticks - r.deadline) / (step_s * focus)) ** 2) for r in rows
        ]
        weights = np.concatenate([w / w.sum() for w in local])
    scaler = StandardScaler().fit(x, sample_weight=weights)
    regressor = Ridge(alpha=1.0).fit(
        scaler.transform(x), target, sample_weight=weights / weights.mean()
    )
    coefficient = regressor.coef_ / scaler.scale_
    return coefficient, float(regressor.intercept_ - scaler.mean_ @ coefficient)


def calibrate(train, fit_model, *, by_position=False):
    # Keep all speakers from each checking fold out of that fit. Use the maximum
    # premature score from both those folds and the full fit before validation.
    folds = [None] * len(train)
    group = [r.speaker for r in train]
    if len(set(group)) < 4:
        raise ValueError("Need at least four training speakers")
    for fold, (fitted, checking) in enumerate(
        GroupKFold(4).split(train, groups=group), 1
    ):
        weights = fit_model([train[i] for i in fitted])
        for i in checking:
            folds[i] = logit(weights, train[i])
        print(
            f"{fold}/6 Fitted on {len(fitted)} and predicted {len(checking)} unseen speaker recordings",
            flush=True,
        )
    model = fit_model(train)
    direct = [logit(model, r) for r in train]
    if by_position:
        model, folds, direct = calibrate_positions(train, model, folds, direct)
    early = np.concatenate(
        [
            score[row.ticks < row.deadline]
            for scores in (folds, direct)
            for score, row in zip(scores, train, strict=True)
        ]
    )
    # Explicit numerical headroom for the float32 CUDA graph.
    cutoff = float(early.max() + 1e-4)
    if not np.isfinite(cutoff):
        raise ValueError("No finite completion boundary")
    return (
        model,
        cutoff,
        evaluate(train, folds, cutoff),
        evaluate(train, direct, cutoff),
    )


def calibrate_positions(rows, model, folds, direct):
    """Express two cutoffs as one common threshold and a punctuation offset."""
    early = np.full(2, -np.inf)
    for row, held, full in zip(rows, folds, direct, strict=True):
        spoken_or_mark = row.features[:, 2]
        if not np.isin(spoken_or_mark, (0, 1)).all():
            raise ValueError("Unexpected punctuation flag")
        for kind in (0, 1):
            mask = (row.ticks < row.deadline) & (spoken_or_mark == kind)
            if mask.any():
                early[kind] = max(early[kind], held[mask].max(), full[mask].max())
    if not np.isfinite(early).all():
        raise ValueError("Need premature states for both types of token")
    offset = early.max() - early
    coefficient = model[0].copy()
    coefficient[2] += offset[1] - offset[0]
    adjusted = coefficient, float(model[1] + offset[0])
    shifted = [
        x + offset[r.features[:, 2].astype(int)]
        for x, r in zip(folds, rows, strict=True)
    ]
    predicted = [logit(adjusted, r) for r in rows]
    return adjusted, shifted, predicted


def wait_seconds(report):
    """Include the whole observed delay when a recording never triggers."""
    return sum(
        max(
            0.0,
            (r["original_end_s"] if r["exit_ready_s"] is None else r["exit_ready_s"])
            - r["human_aligned_deadline_s"],
        )
        for r in report["rows"]
    )


def select_frontier(train, registration, baseline):
    if (
        registration["kind"] != "terminal_deadline_focus_v1"
        or registration["focus_steps"] != [None, 4, 2, 1]
        or baseline["model"]["objective"] != "remaining_time"
        or baseline["model"]["features"] != list(DURATION_FEATURES)
    ):
        raise ValueError("Unexpected registered comparison")
    original = calibrate(train, fit_duration)
    if (
        original[0][0].tolist() != baseline["model"]["weights"]
        or original[0][1] != baseline["model"]["bias"]
        or original[1] != baseline["model"]["cutoff"]
        or original[2] != baseline["speaker_folds"]
        or original[3] != baseline["train"]
    ):
        raise ValueError("Original signed training fit failed to reproduce")
    reference = [wait_seconds(group) for group in original[2:]]
    trials, scores = [], []
    for i, focus in enumerate(registration["focus_steps"]):
        result = calibrate(train, partial(fit_duration, focus=focus), by_position=True)
        model, cutoff, folds, full = result
        delay = [wait_seconds(group) for group in (folds, full)]
        passed = (
            delay[0] < reference[0]
            and delay[1] <= reference[1]
            and all(
                g["triggered"] and g["before_human_aligned_deadline"] == 0
                for g in (folds, full)
            )
        )
        trials.append(
            {
                "focus": focus,
                "delay": delay,
                "passes": passed,
                "weights": model[0].tolist(),
                "bias": model[1],
                "cutoff": cutoff,
                "folds": folds,
                "full": full,
            }
        )
        if passed:
            scores.append((sum(delay), i, result))
        print(f"trial {i + 1}/4 delay={delay} accepted={passed}", flush=True)
    chosen = min(scores, default=None)
    return (original if chosen is None else chosen[2]), {
        "baseline_delay": reference,
        "trials": trials,
        "selected": None if chosen is None else chosen[1],
    }


def run(args):
    torch.set_num_threads(1)
    prior = read_pinned(args.prior, args.prior_sha256)
    if digest(args.tokenizer) != prior["tokenizer_sha256"]:
        raise ValueError("Changed tokenizer")
    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    plan = read_pinned(args.plan, prior["source_plan_sha256"])
    panels = [read_pinned(Path(p), pin) for p, pin in args.exclude]
    excluded = {tuple(words(MARKUP.sub("", text))) for panel in panels for _, _, text in panel}
    if not set(prior["excluded_panel_sha256"]).issubset(pin for _, pin in args.exclude):
        raise ValueError("Missing previous panel exclusions")
    marker = prior["cue_token"]
    duration = args.objective == "remaining_time"
    frames = partial(terminal_frames, linear_time=duration)
    groups, misses, voice, width = load_corpus(plan, tokenizer, marker, excluded, features_for=frames)
    train, val = groups["train"], groups["validation"]
    held_speakers = {r.speaker for r in val}
    held_scripts = {r.script for r in val}
    extra, origin = cadence_endings(
        args.cadence,
        prior["cadence_archive"]["registration_sha256"],
        tokenizer,
        marker,
        excluded,
        voice,
        width,
        held_speakers,
        held_scripts,
        features_for=frames,
    )
    if (
        any(origin[k] != prior["cadence_archive"][k] for k in ("source_sha256", "capture_sha256"))
        or prior["voice_sha256"] != voice
    ):
        raise ValueError("Changed acoustic controls")
    scripts = {r.script for r in train}
    for row in extra:
        if row.script not in scripts:
            train.append(row)
            scripts.add(row.script)
    if scripts & (held_scripts | excluded) or held_speakers & {r.speaker for r in train}:
        raise ValueError("Overlapping speaker or text")
    comparison = None
    if args.focus_plan:
        if not duration or not args.baseline or not args.focus_plan_sha256:
            raise ValueError(
                "Duration comparison needs its registered baseline and plan digest"
            )
        registration = read_pinned(args.focus_plan, args.focus_plan_sha256)
        baseline = read_pinned(args.baseline, registration["baseline"])
        if baseline["prior_sha256"] != args.prior_sha256 or baseline[
            "excluded_panel_sha256"
        ] != [pin for _, pin in args.exclude]:
            raise ValueError("Changed duration sources or excluded scripts")
        (model, cutoff, folds, full), comparison = select_frontier(
            train, registration, baseline
        )
    else:
        model, cutoff, folds, full = calibrate(train, fit_duration if duration else fit)
    print(
        f"5/6 Frozen training cutoff {cutoff:.5f} before checking {len(val)} validation pairs",
        flush=True,
    )
    validation = evaluate(val, [logit(model, row) for row in val], cutoff)
    result = {
        "scope": "Last lexical token and punctuation in complete text. Original acoustic frames and human trailing duration.",
        "kind": "terminal_readiness_v1",
        "model": {
            "objective": args.objective,
            "features": list(DURATION_FEATURES if duration else FEATURES),
            "weights": model[0].tolist(),
            "bias": model[1],
            "cutoff": cutoff,
            "width": width,
        },
        "voice_sha256": voice,
        "tokenizer_sha256": prior["tokenizer_sha256"],
        "cue_token": marker,
        "source_plan_sha256": prior["source_plan_sha256"],
        "prior_sha256": args.prior_sha256,
        "cadence_archive": origin,
        "excluded_panel_sha256": [pin for _, pin in args.exclude],
        "exclusions": dict(misses),
        "train_speakers": sorted({r.speaker for r in train}),
        "validation_speakers": sorted(held_speakers),
        "speaker_folds": folds,
        "train": full,
        "validation": validation,
        "qualifies_for_native_replay": all(
            r["before_human_aligned_deadline"] == 0 and r["triggered"] > 0
            for r in (folds, full, validation)
        ),
    }
    if comparison is not None:
        before = baseline["validation"]
        if [r["id"] for r in before["rows"]] != [r["id"] for r in validation["rows"]]:
            raise ValueError("Changed held duration inventory")
        delay = [wait_seconds(r) for r in (before, validation)]
        result["comparison"] = {
            **comparison,
            "validation_delay": delay,
            "plan_sha256": args.focus_plan_sha256,
            "code_sha256": digest(Path(__file__)),
        }
        result["qualifies_for_native_replay"] &= (
            comparison["selected"] is not None and delay[1] <= delay[0]
        )
    write_json(args.out, result)
    print(
        f"6/6 Validation triggered {validation['triggered']}/{len(val)}, early {validation['before_human_aligned_deadline']}, qualifies {result['qualifies_for_native_replay']}",
        flush=True,
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("plan", "tokenizer", "prior", "cadence", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    cli.add_argument("--baseline", type=Path)
    cli.add_argument("--focus-plan", type=Path)
    cli.add_argument("--focus-plan-sha256")
    cli.add_argument("--prior-sha256", required=True)
    cli.add_argument("--objective", choices=("binary", "remaining_time"), default="binary")
    cli.add_argument("--exclude", nargs=2, action="append", required=True)
    run(cli.parse_args())
