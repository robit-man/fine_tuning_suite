"""Train a conservative, causal completion readout on paired human and Talker endpoints."""

from argparse import ArgumentParser
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import torch
from audit_opening_breath import digest, read_pinned, words, write_json
from fit_punctuation_advance import Ending, cadence_endings, evaluate, fit, load_corpus
from prepare_talker_codec_alignment import emitted_codes
from safetensors.torch import load_file
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from tokenizers import Tokenizer

from training_suite.sophon_speech import MARKUP
from training_suite.training.sophon_voice.data import transcript_digest
from training_suite.training.sophon_voice.punctuation_advance import punctuation_suffix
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


def decision_weights(rows, costs, strength):
    """Each recording keeps its original mass. Emphasize the first safe step."""
    if not np.isfinite(strength) or strength < 0:
        raise ValueError("Invalid activity cost strength")
    parts = []
    for row in rows:
        cost = costs[row.identifier]
        if not np.isfinite(cost) or cost < 0 or not len(row.ticks):
            raise ValueError("Invalid training case or activity cost")
        w = np.full(len(row.ticks), 1 / len(row.ticks))
        after = np.flatnonzero(row.ticks >= row.deadline)
        if len(after):
            w[after[0]] += 1 + strength * cost
        parts.append(w)
    return np.concatenate(parts)


def fit_duration(rows, *, focus=None, costs=None, strength=None):
    """Regress signed time past the aligned deadline, measured in average Talker steps."""
    step_s = emitted_codes(26) * 0.04 / 26
    x = np.concatenate([r.features for r in rows])
    target = np.concatenate([(r.ticks - r.deadline) / step_s for r in rows])
    if not (np.any(target < 0) and np.any(target >= 0)):
        raise ValueError("Duration fit needs frames on both sides of completion")
    # Equal total weight per recording even for very long native stalls.
    weights = np.concatenate([np.full(len(r.ticks), 1.0 / len(r.ticks)) for r in rows])
    if costs is not None:
        if focus is not None or strength is None:
            raise ValueError("One duration weighting experiment at a time")
        weights = decision_weights(rows, costs, strength)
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


def acoustic_costs(train, report):
    rows = {r["id"]: r for r in report["rows"]}
    if len(rows) != len(report["rows"]) or rows.keys() != {r.identifier for r in train}:
        raise ValueError("Expected all and only training recordings")
    costs = {}
    for case in train:
        r = rows[case.identifier]
        if r["speaker"] != case.speaker:
            raise ValueError("Changed training speaker")
        native, human = (r[k]["tail"] for k in ("native", "human"))
        costs[case.identifier] = 0.0
        if native is not None and human is not None:
            if any(not 0 <= t["active"] <= t["observed"] for t in (native, human)):
                raise ValueError("Impossible late audio count")
            costs[case.identifier] = max(0, native["active"] - human["active"]) * 0.02
    return costs


def cost_report(group, costs):
    weighted = sum(
        (1 + costs[row["id"]]) * max(0, (
            row["original_end_s"] if row["exit_ready_s"] is None else row["exit_ready_s"]
        ) - row["human_aligned_deadline_s"])
        for row in group["rows"]
    )
    return {"wait": wait_seconds(group), "weighted": weighted}


def attainable(rows, group):
    """Earliest possible action on the archived clock, given the protected deadlines."""
    records = []
    for row, actual in zip(rows, group["rows"], strict=True):
        chosen = actual["exit_ready_s"]
        if (
            actual["id"] != row.identifier
            or actual["human_aligned_deadline_s"] != row.deadline
            or actual["original_end_s"] != row.stock_end
            or not np.isfinite(row.ticks).all()
            or not np.all(np.diff(row.ticks) > 0)
            or np.any(row.ticks > row.stock_end)
            or (chosen is not None and (chosen < row.deadline or chosen not in row.ticks))
        ):
            raise ValueError("Inconsistent terminal decision or training clock")
        valid = row.ticks[row.ticks >= row.deadline]
        first = float(valid[0]) if len(valid) else None
        earliest = row.stock_end if first is None else first
        observed = row.stock_end if chosen is None else chosen
        records.append(dict(
            id=row.identifier, first_safe_step_s=first, exit_ready_s=chosen,
            minimum_wait_s=max(0.0, earliest - row.deadline),
            avoidable_wait_s=observed - earliest,
        ))
    return dict(
        rows=records,
        minimum_wait_s=sum(r["minimum_wait_s"] for r in records),
        avoidable_wait_s=sum(r["avoidable_wait_s"] for r in records),
    )


def fit_margin(rows, *, costs, strength):
    """Keep signed-duration regression and separate the first safe state from earlier states."""
    from scipy.optimize import minimize

    if not np.isfinite(strength) or strength <= 0:
        raise ValueError("Invalid decision margin weight")
    x = np.concatenate([row.features for row in rows])
    step = emitted_codes(26) * 0.04 / 26
    y = np.concatenate([(row.ticks - row.deadline) / step for row in rows])
    weights = np.concatenate([np.full(len(r.ticks), 1 / len(r.ticks)) for r in rows])
    weights /= weights.mean()
    scaler = StandardScaler().fit(x, sample_weight=weights)
    design = np.column_stack([scaler.transform(x), np.ones(len(x))])
    # First safe steps and unsafe states each receive half the classification mass.
    first = np.concatenate([
        (r.ticks >= r.deadline) & (np.cumsum(r.ticks >= r.deadline) == 1)
        for r in rows
    ])
    late = first * np.repeat([1 + costs[r.identifier] for r in rows], [len(r.ticks) for r in rows])
    early = (y < 0) * weights
    if not late.sum() or not early.sum() or not np.isfinite(late).all() or (late < 0).any():
        raise ValueError("Missing early or safe decision evidence")
    risk = (late / late.sum() + early / early.sum()) * (strength * len(y) / 2)
    sign = np.where(y < 0, -1, 1)

    def objective(theta):
        z = design @ theta
        residual = z - y
        hinge = np.maximum(0, 0.5 - sign * z)
        ridge = np.r_[theta[:-1], 0]
        value = weights @ residual**2 + ridge @ ridge + risk @ hinge**2
        gradient = design.T @ (weights * residual - risk * sign * hinge) + ridge
        return value, 2 * gradient

    start = np.linalg.solve(
        design.T @ (weights[:, None] * design) + np.diag(np.r_[np.ones(x.shape[1]), 0]),
        design.T @ (weights * y),
    )
    opt = minimize(objective, start, jac=True, method="L-BFGS-B", options={"ftol": 1e-13, "maxiter": 500})
    if not opt.success or not np.isfinite(opt.x).all():
        raise ValueError("Decision margin optimization failed")
    coefficients = opt.x[:-1] / scaler.scale_
    return coefficients, float(opt.x[-1] - scaler.mean_ @ coefficients)


def activity_frontier(train, registration, original, guard):
    audit = read_pinned(Path(registration["audit"]), registration["audit_sha256"])
    old = read_pinned(Path(registration["baseline"]), registration["baseline_sha256"])
    margin = registration["kind"] == "terminal_activity_margin_v1"
    if (
        (not margin and registration["kind"] != "terminal_activity_cost_v1")
        or registration["weights"] != ([0.1, 1, 10, 100] if margin else [0, 0.25, 1, 4])
        or registration["guard_sha256"] != guard["plan_sha256"]
        or old["decoder_guard"]["plan_sha256"] != guard["plan_sha256"]
        or original[0][0].tolist() != old["model"]["weights"]
        or original[0][1] != old["model"]["bias"]
        or original[1] != old["model"]["cutoff"]
        or original[2] != old["speaker_folds"]
        or original[3] != old["train"]
    ):
        raise ValueError("Guarded duration baseline did not reproduce")
    costs = acoustic_costs(train, audit)
    baseline = [cost_report(g, costs) for g in original[2:]]
    candidates, trials = [], []
    for i, weight in enumerate(registration["weights"]):
        fit_model = partial(fit_margin if margin else fit_duration, costs=costs, strength=weight)
        result = calibrate(train, fit_model, by_position=True)
        model, cutoff, folds, full = result
        metrics = [cost_report(g, costs) for g in result[2:]]
        changed = sum(
            a["exit_ready_s"] != b["exit_ready_s"]
            for a, b in zip(full["rows"], old["train"]["rows"], strict=True)
        )
        passed = (
            changed > 0 and metrics[0]["weighted"] < baseline[0]["weighted"]
            and all(g["triggered"] and not g["before_human_aligned_deadline"] for g in result[2:])
            and all(m[k] <= b[k] for m,b in zip(metrics, baseline, strict=True) for k in b)
        )
        trials.append(dict(strength=weight, metrics=metrics, changed=changed, passed=passed,
            coefficients=model[0].tolist(), bias=model[1], cutoff=cutoff, folds=folds, full=full))
        if passed:
            candidates.append((metrics[0]["weighted"], metrics[1]["weighted"], i, result))
        print(f"cost {i+1}/4 {weight} changed={changed} accepted={passed}", flush=True)
    best = min(candidates, default=None)
    return (best[3] if best else original), {
        "kind": registration["kind"], "costs": costs, "trials": trials, "baseline": baseline,
        "earliest": attainable(train, original[3]),
        "selected": best[2] if best else None,
    }, old["validation"]


def protected_deadlines(rows, clocks, margin):
    """Keep the human deadline and add enough time for native decoder lookahead."""
    if len(rows) != len(clocks) or not 0 < margin <= 1:
        raise ValueError("Invalid recording inventory or decoder margin")
    protected = []
    for r in rows:
        record = clocks[r.identifier]
        if record["prior"]["word_end_s"] != r.last_word or record["prior"]["human_aligned_deadline_s"] != r.deadline:
            raise ValueError("Changed human or native timing")
        end = r.last_word
        if record["native"] is not None:
            end = max(end, record["native"]["last_end_s"])
        protected.append(replace(r, deadline=max(r.deadline, end + margin)))
    return protected


def honor_decoder_lead(train, val, plan_path, pin):
    from audit_terminal_lead import __file__ as lead_code

    plan = read_pinned(plan_path, pin)
    source = Path(plan["root"])
    lead = read_pinned(source / "lead.json", plan["lead"])
    report = read_pinned(source / "audit-plan.json", lead["plan_sha256"])
    clocks = read_pinned(Path(report["pairs"]) / "results.json", report["clocks_sha256"])
    observed = read_pinned(source / "fit.json", report["fit_sha256"])
    triggered = {r["id"] for r in observed["train"]["rows"] if r["exit_ready_s"] is not None}
    measured = [r["lead_samples"] for r in lead["rows"] if r["lead_samples"] is not None]
    if (
        plan["kind"] != "terminal_decoder_lead_v1"
        or lead["code_sha256"] != digest(Path(lead_code))
        or not measured
        or max(measured) != lead["max_lead_samples"]
        or len(measured) != lead["changed"]
        or not len(triggered) == len(lead["rows"]) == lead["triggered"]
        or {r["id"] for r in lead["rows"]} != triggered
        or not triggered <= {r.identifier for r in train}
        or any(not r["archive_through_word"] for r in lead["rows"])
    ):
        raise ValueError("Unverified training decision offsets")
    # Round up to the 20 ms acoustic grid, plus a single clock frame.
    margin = ((max(measured) + 479) // 480 + 1) / 50
    groups = []
    for label, rows in (("train", train), ("validation", val)):
        timing = {r["id"]: r for r in clocks["rows"] if r["split"] == label}
        groups.append(protected_deadlines(rows, timing, margin))
    info = {
        "plan_sha256": pin,
        "lead_sha256": plan["lead"],
        "margin_s": margin,
        "observed_interventions": len(measured),
        "original_deadlines": {r.identifier: r.deadline for r in train + val},
    }
    return groups[0], groups[1], info


def graded_endings(args, tokenizer, marker, excluded_scripts, voice, width, previous_margin):
    path, pin, capture_path, verdict_path, verdict_pin = args
    path, capture, verdict_path = map(Path, (path, capture_path, verdict_path))
    intake = read_pinned(path, pin)
    archive = read_pinned(path.parent / "archive-audit.json", intake["inputs"]["native_archive_audit"])
    recorded = read_pinned(capture / "summary.json", archive["inputs"]["additional"]["capture_sha256"])
    source = read_pinned(capture / "source.json", digest(capture / "source.json"))
    verdict = read_pinned(verdict_path, verdict_pin)
    if source["graded_split"] != "train" or source["voice_sha256"] != voice or verdict["takes"] != 276:
        raise ValueError("Graded timing targets require the same fitting-only original Talker")
    pins = {(row["cohort"], row["id"]): row["waveform_sha256"] for row in archive["rows"]}
    lead = []
    for row in verdict["rows"]:
        if pins[row["cohort"], row["id"]] != row["original_sha256"]:
            raise ValueError("Decoder lead must use the registered fitting-only PCM")
        if row["changed"] and row["triggered_frames"]:
            first_tick = emitted_codes(row["triggered_frames"][0]) * .04
            lead.append(first_tick - row["identical_prefix_s"])
    if not lead:
        raise ValueError("Expected measured decoder lead on the signed-duration replays")
    margin = float(max(previous_margin, (np.ceil(max(lead) / .02) + 1.) * .02))
    measures = {}
    for item in intake["rows"]:
        key = f'{item["id"]}-{item["grade"]}'
        if item["matched_reference_deadline_s"] is not None:
            measures.setdefault(key, []).append(item)
    captures = {row["id"]: row for row in recorded["rows"]}
    rows = []
    for key, targets in measures.items():
        render = captures[key]
        text = render["tagged_text"]
        script = tuple(words(MARKUP.sub("", text)))
        if script in excluded_scripts:
            raise ValueError("Graded fitting text overlaps a protected script")
        if any(item["native_sha256"] != render["waveform_sha256"] or item["text_sha256"] != transcript_digest(text)
               for item in targets):
            raise ValueError("A graded ending differs from the registered teacher comparison")
        suffix = punctuation_suffix(render["text_alignment"]["token_ids"], tokenizer, marker)
        ticks, values, eligible, source_width = terminal_frames(
            render, capture / f"{key}.safetensors", suffix, linear_time=True
        )
        if source_width != width or not len(ticks):
            raise ValueError("A graded ending has no valid native terminal frames")
        last_word = max(item["native_final_word_end_s"] for item in targets)
        deadline = max(last_word + margin, float(np.median([item["matched_reference_deadline_s"] for item in targets])))
        # Hold out all strengths and directions from a text together during fit calibration.
        group = f"graded-script:{transcript_digest(text)}"
        rows.append(Ending(f"graded:{key}", group, script, ticks, values, eligible, last_word, deadline,
                           render["replay_samples"] / 24000))
    if not rows:
        raise ValueError("No usable graded ending labels")
    return rows, {
        "teacher_sha256": pin, "lead_verdict_sha256": verdict_pin, "graded_records": len(rows),
        "distinct_scripts": len({row.script for row in rows}), "decoder_margin_s": float(margin),
        "deadline_in_capture": sum(row.deadline <= row.stock_end for row in rows),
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
    comparison = guard = activity = graded = None
    if args.activity_plan and (not args.guard_plan or not args.activity_plan_sha256):
        raise ValueError("Activity-weighted fit needs the guarded baseline and pinned plan")
    if args.graded_endings and (not args.guard_plan or args.activity_plan):
        raise ValueError("Graded duration supervision requires a measured decoder guard and its own fit")
    if args.guard_plan:
        if not duration or args.focus_plan or not args.guard_plan_sha256:
            raise ValueError("The decoder guard requires one signed-duration comparison")
        train, val, guard = honor_decoder_lead(train, val, args.guard_plan, args.guard_plan_sha256)
        if args.graded_endings:
            extra, graded = graded_endings(args.graded_endings, tokenizer, marker,
                                          excluded | held_scripts | scripts, voice, width, guard["margin_s"])
            train.extend(extra)
            print(f"Loaded {graded['graded_records']} graded endings from {graded['distinct_scripts']} fitting scripts",
                  flush=True)
        outcome = calibrate(train, fit_duration, by_position=True)
        if args.activity_plan:
            registration = read_pinned(args.activity_plan, args.activity_plan_sha256)
            outcome, activity, held = activity_frontier(train, registration, outcome, guard)
        model, cutoff, folds, full = outcome
    elif args.focus_plan:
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
    if guard is not None:
        result["decoder_guard"] = {**guard, "code_sha256": digest(Path(__file__))}
    if graded is not None:
        result["graded_endings"] = graded
    if activity is not None:
        if [r["id"] for r in held["rows"]] != [r["id"] for r in validation["rows"]]:
            raise ValueError("Changed validation recordings")
        delay = [wait_seconds(g) for g in (held, validation)]
        result["activity_cost"] = {
            **activity, "plan_sha256": args.activity_plan_sha256, "validation_wait": delay
        }
        result["qualifies_for_native_replay"] &= activity["selected"] is not None and delay[1] <= delay[0]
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
    cli.add_argument("--guard-plan", type=Path)
    cli.add_argument("--guard-plan-sha256")
    cli.add_argument("--activity-plan", type=Path)
    cli.add_argument("--activity-plan-sha256")
    cli.add_argument("--graded-endings", nargs=5, metavar=("LABELS", "SHA256", "CAPTURE", "VERDICT", "VERDICT_SHA256"))
    cli.add_argument("--prior-sha256", required=True)
    cli.add_argument("--objective", choices=("binary", "remaining_time"), default="binary")
    cli.add_argument("--exclude", nargs=2, action="append", required=True)
    run(cli.parse_args())
