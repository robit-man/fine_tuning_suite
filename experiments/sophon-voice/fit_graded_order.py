"""Fit the adjacent native delivery steps with paired acoustic and lexical supervision."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from types import SimpleNamespace

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch import nn
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, words, write_json
from capture_native_word_mels import load_audited_engine
from fit_e2_reference_residual import differentiate_chunk
from fit_grade_trajectory_replay import Evidence
from fit_graded_lexical_rehearsal import acoustic_groups, capture_assets, generated_example, lexical_loss
from fit_graded_native_delivery import expected_rate, periodicity, prepare
from fit_laugh_text_trajectory import log_pitch, predicted_frames
from fit_talker_code_targets import emit
from native_hift_replay import render_with_excitation
from training_suite.training.sophon_voice.data import transcript_digest


class GradeKnots(nn.Module):
    """Share a trainable correction basis across style directions and strengths."""

    def __init__(self, initial, rank=12, *, high_only=False, bounds=(.12, .12, .12)):
        super().__init__()
        self.register_buffer("initial", initial)
        self.high_only = high_only
        self.bounds = bounds
        self.coefficients = nn.Parameter(torch.zeros(*initial.shape[:2], rank, device=initial.device))
        self.basis = nn.Parameter(torch.empty(rank, initial.shape[-1], device=initial.device))
        nn.init.normal_(self.basis, std=.35)

    def forward(self, index, knot):
        if self.high_only and knot < 2:
            return self.initial[index, knot]
        return self.initial[index, knot] + self.bounds[knot] * (self.coefficients[index, knot] @ self.basis).tanh()

    def condition(self, index, blend, amplitude):
        left = min(int(2 * blend), 1)
        return amplitude * torch.lerp(self(index, left), self(index, left + 1), 2 * blend - left)


def read_order(rows, permitted):
    groups = defaultdict(list)
    for row in rows:
        if row["script"] not in permitted:
            raise ValueError("An order label entered from a protected or unregistered script")
        if not row["use_for_order"]:
            continue
        steps = np.asarray(row["training_steps"], dtype=float)
        if steps.shape != (3,) or not np.isfinite(steps).all() or (steps <= 0).any() or not np.isclose(steps.sum(), 1.):
            raise ValueError("The order targets must follow the registered increasing progression")
        groups[row["script"], row["style"]].append(steps)
    return {key: np.mean(values, axis=0) for key, values in groups.items()}


def human_endpoint_groups(labels, native, excluded, *, merge_readers=False):
    """Admit measured strong endpoints without synthesizing intermediate grades."""
    groups = defaultdict(list)
    seen = set()
    for item in labels:
        anchor = item["native"]
        take = native[anchor["id"]]
        transcript = transcript_digest(item["text"])
        index = item["index"]
        lexical = words(item["text"])
        key = anchor["id"], item["direction"]
        identity = (key, index, item["actor"]) if merge_readers else (key, index)
        if (transcript != item["text_sha256"] or transcript in excluded
                or words(take["tagged_text"]) != lexical or not 1 <= index < len(lexical) - 1
                or lexical[index] != item["word"] or lexical[index - 1:index + 2] != item["neighborhood"]
                or not take["native_replay_exact"]
                or any(take[field] != anchor[field] for field in ("latent_sha256", "waveform_sha256"))
                or identity in seen):
            raise ValueError("Human endpoint lacks a distinct, protected-split native word anchor")
        seen.add(identity)
        start, end = anchor["window_s"]
        neutral_start, neutral_end = item["neutral"]["window_s"]
        neutral_duration = neutral_end - neutral_start
        target = item["endpoint"]
        directed_duration = neutral_duration + target["duration_change_in_agreed_word_span_ms"] / 1000.
        if not (0 <= start < end <= take["audio_seconds"] and 0 < neutral_duration
                and 0 < directed_duration and np.isfinite([start, end, neutral_duration, directed_duration,
                                                            target["pitch_st"], target["periodicity_db"]]).all()):
            raise ValueError("Invalid aligned natural speech target")
        rate = -np.log(np.clip(directed_duration / neutral_duration, .5, 2.))
        groups[key].append({"index": index, "native": {"start_s": start, "end_s": end},
                            "targets": [target["pitch_st"], target["periodicity_db"], rate]})
    if merge_readers:
        for key, observations in groups.items():
            by_word = defaultdict(list)
            for observation in observations:
                by_word[observation["index"]].append(observation)
            merged = []
            for index, alternatives in sorted(by_word.items()):
                anchor = alternatives[0]["native"]
                if any(row["native"] != anchor for row in alternatives):
                    raise ValueError("Readers for the same word must share one independently timed native anchor")
                target = np.median([row["targets"] for row in alternatives], axis=0)
                merged.append({"index": index, "native": anchor, "targets": target.tolist()})
            groups[key] = merged
    return groups


def load_human_endpoints(args, script_path, scripts):
    root, endpoint_pin, mel_pin, provider_path = args.human_endpoints
    root = Path(root)
    labels = read_pinned(root / "human-affect-endpoints.json", endpoint_pin)
    if labels["synthetic_training_registration_sha256"] != digest(script_path):
        raise ValueError("Human targets were screened against a different graded registration")
    provider = read_pinned(Path(provider_path), labels["provider_protection_sha256"])
    excluded = {transcript_digest(case["text"]) for case in provider["cases"].values()}
    excluded.update(row["text_sha256"] for row in scripts)
    root = root / "human-native"
    mels = read_pinned(root / "mels/summary.json", mel_pin)
    source = read_pinned(root / "capture/source.json", mels["capture_source_sha256"])
    native = capture_assets(root, mels["capture_summary_sha256"])
    aggregation = labels.get("reader_aggregation")
    if aggregation not in (None, "median_per_script_direction_word"):
        raise ValueError("Unsupported human endpoint reader aggregation")
    groups = human_endpoint_groups(labels["rows"], native, excluded, merge_readers=aggregation is not None)
    observations = {row["id"]: row for row in mels["rows"]}
    return root, groups, (native, observations, source["seed"], {key: index for index, key in enumerate(native)}), source


def onset_excess(audio, reference):
    windows, baseline = reference
    steps = audio.float().diff().abs()
    peaks = torch.stack([steps[lower - 1:upper - 1].amax() for lower, upper in windows])
    # Fixed stock peaks leave a margin for native consonants and prevent changing the normalization.
    allowed = (1.15 * baseline).clamp_min(.015)
    excess = F.relu(peaks - allowed) / baseline.clamp_min(.03)
    return F.smooth_l1_loss(excess, torch.zeros_like(excess), beta=.25)


def delivery_shift(engine, core, sample, condition, *, guard_onsets=False):
    voice = condition if sample.voice is None else sample.voice + condition
    predicted, advance, stop = predicted_frames(
        engine, core, sample.frames, sample.memory, sample.clock, voice, training=True
    )
    native_frames, native_advance, native_stop = sample.stock
    logits, mu, _ = emit(core.m2, sample.frames + (predicted - native_frames), len(sample.code_reference))
    blocks = list(sample.mels)
    for index, stream, anchor in sample.streams:
        start = index * stream.ch
        updated = differentiate_chunk(stream, mu[None, :, start:start + blocks[index].shape[-1]], recompute=True)
        blocks[index] = blocks[index] + (updated - anchor)
    mel = torch.cat(blocks, dim=-1)
    _, pitch = log_pitch(core.hift, mel)
    audio = render_with_excitation(core.hift, mel, sample.hift_windows, recompute=True)
    rate = expected_rate(advance[:len(sample.frames)])
    measurements = torch.stack((sample.word_mel @ pitch, periodicity(audio, sample.samples, sample.lags),
                                sample.word_talker @ rate), dim=-1)
    lexical = F.kl_div(logits.log_softmax(-1), sample.code_reference, reduction="batchmean", log_target=True)
    preserved = F.smooth_l1_loss(mel[..., ~sample.centers], torch.cat(sample.mels, dim=-1)[..., ~sample.centers])
    timing = F.smooth_l1_loss(advance, native_advance) + F.smooth_l1_loss(stop, native_stop)
    protection = lexical + .3 * preserved + .12 * timing
    if guard_onsets and sample.onsets is not None:
        protection = protection + onset_excess(audio, sample.onsets)
    return measurements - sample.base, protection


def strength_objective(shifts, endpoints, registered_steps):
    scales = shifts.new_tensor([3., 6., .4])
    goals = torch.stack((endpoints[:, 0], endpoints.mean(dim=1), endpoints[:, 1]))
    features = shifts / scales
    error = F.smooth_l1_loss(features, goals / scales, beta=.35)
    if registered_steps is None:
        return error, None
    strong = endpoints[:, 1] / scales
    magnitude = strong.square().sum()
    if magnitude <= 1e-5:
        return error, None
    distances = (features * strong).sum(dim=(1, 2)) / magnitude
    steps = distances - F.pad(distances[:-1], (1, 0))
    order = F.smooth_l1_loss(steps, registered_steps, beta=.25)
    reverse = F.relu(registered_steps * .25 - steps).mean()
    return error + .55 * order + .30 * reverse, steps


def calibrated_strength_objective(shifts, endpoints, registered_steps, emitted, start):
    """Anchor a local decoded-feature gradient at the independently measured starting projections."""
    scales = shifts.new_tensor([3., 6., .4])
    strong = endpoints[:, 1] / scales
    magnitude = strong.square().sum()
    acoustic, _ = strength_objective(shifts, endpoints, None)
    if magnitude <= 1e-5:
        return acoustic, None
    delta = (((shifts - start) / scales) * strong).sum(dim=(1, 2)) / magnitude
    calibrated = emitted + delta
    progression = calibrated - F.pad(calibrated[:-1], (1, 0))
    scale = emitted[2].clamp(.1, 1.)
    normalized = progression / scale
    reverse = F.relu(.08 - normalized).mean()
    if registered_steps is None:
        spacing = normalized.new_zeros(())
    else:
        spacing = F.smooth_l1_loss(normalized, registered_steps, beta=.30)
    high_drift = F.smooth_l1_loss(delta[2] / scale, delta.new_zeros(()), beta=.3)
    return .55 * acoustic + .65 * reverse + .45 * spacing + .2 * high_drift, progression


def acoustic_backward(engine, core, sample, control, index, steps, weight, *, guard_onsets=False, calibration=None):
    # Differentiate the small joint objective first, then recompute one native grade at a time.
    # This preserves its joint gradient without retaining three vocoder graphs.
    snapshots = []
    for level in range(3):
        shift, guard = delivery_shift(engine, core, sample, control(index, level))
        snapshots.append(shift.detach())
        del shift, guard
    snapshot = torch.stack(snapshots)
    projections = snapshot.requires_grad_(True)
    if calibration is None:
        loss, order = strength_objective(projections, sample.targets, steps)
    else:
        loss, order = calibrated_strength_objective(projections, sample.targets, steps, *calibration)
    (coefficients,) = torch.autograd.grad(loss * weight, projections)
    guard = 0.
    levels = (2,) if control.high_only else (0, 1, 2)
    for level in levels:
        condition = control(index, level)
        replay, preservation = delivery_shift(engine, core, sample, condition, guard_onsets=guard_onsets)
        torch.testing.assert_close(replay.detach(), snapshot[level].detach(), rtol=2e-4, atol=3e-5)
        anchor = control.initial[index, level] if control.high_only or calibration is not None else 0.
        (torch.sum(coefficients[level] * replay) + weight * preservation / len(levels)
         + .25 * (condition - anchor).square().mean()).backward()
        guard += float(preservation.detach()) / len(levels)
    return float(loss.detach()) + guard, None if order is None else order.detach().tolist()


def run(args):
    if args.protect_high_onsets and (not args.follow_up or args.human_endpoints):
        raise ValueError("High-grade onset protection requires a pinned graded follow-up checkpoint")
    if args.human_high_only and (not args.follow_up or not args.human_endpoints):
        raise ValueError("A high-grade human endpoint fit requires a pinned graded checkpoint and human targets")
    if args.emitted_anchors and (not args.follow_up or args.human_endpoints or args.protect_high_onsets):
        raise ValueError("Measured generated anchors require a pinned strength checkpoint and their fitting split")
    registration = read_pinned(args.response / "graded-lexical-rehearsal-registration.json", args.lexical_sha256)
    recipe = read_pinned(args.previous / "ordinal-anchor-registration.json", args.order_sha256)
    if recipe["lexical_rehearsal_registration_sha256"] != args.lexical_sha256:
        raise ValueError("The ordinal and lexical recipes do not share the same source cohorts")
    pins = registration["sources"]
    plan_path = args.response / "plan.json"
    plan = read_pinned(plan_path, (args.response / "plan.sha256").read_text().strip())
    previous_fit = read_pinned(args.previous / "fit-3/summary.json", args.previous_fit_sha256)
    if previous_fit["plan_sha256"] != digest(plan_path) or previous_fit["registration_sha256"] != args.lexical_sha256:
        raise ValueError("The strength fit must warm start from the pinned lexical rehearsal")
    checkpoint = args.previous / "fit-3/conditions.safetensors"
    if digest(checkpoint) != previous_fit["conditions_sha256"]:
        raise ValueError("The warm start changed")
    initial = load_file(checkpoint)["global_condition"]
    styles = previous_fit["styles"]
    script_path = args.parent / "registration.json"
    scripts = read_pinned(script_path, pins["script_registration"])["rows"]
    permitted = {row["id"] for row in scripts if row["split"] == "train"}
    protected = {row["id"] for row in scripts if row["split"] == "dev"}
    if set(recipe["held_scripts"]) != protected or set(registration["protected_held_scripts"]) != protected:
        raise ValueError("The registered holdout changed")
    follow_up_pin = None
    emitted = None
    emitted_by_script = {}
    if args.emitted_anchors:
        emitted_path, emitted_pin = args.emitted_anchors
        emitted = read_pinned(Path(emitted_path), emitted_pin)
        if emitted["registration_sha256"] != pins["script_registration"]:
            raise ValueError("Generated anchors come from a different fitting registration")
        expected_styles = {row["id"]: row["style"] for row in scripts if row["split"] == "train"}
        for row in emitted["rows"]:
            vector = np.asarray(row["projection"], dtype=float)
            key = row["script"], row["style"]
            if (expected_styles.get(row["script"]) != row["style"] or key in emitted_by_script
                    or vector.shape != (3,) or not np.isfinite(vector).all()):
                raise ValueError("Unexpected or unmeasured fitting cue strength")
            emitted_by_script[key] = vector
        if {key[0] for key in emitted_by_script} != permitted:
            raise ValueError("The emitted strength anchor must cover the original fitting scripts")
    if args.follow_up:
        prior_path, follow_up_pin = args.follow_up
        prior_path = Path(prior_path)
        prior = read_pinned(prior_path, follow_up_pin)
        if emitted is None:
            compatible = (prior["order_sha256"] == args.order_sha256 and prior["lexical_registration_sha256"] == args.lexical_sha256
                          and prior["styles"] == styles)
        else:
            compatible = (emitted["checkpoint_summary_sha256"] == follow_up_pin
                          and emitted["checkpoint_sha256"] == prior["conditions_sha256"]
                          and prior["styles"][:len(styles)] == styles)
        if (not compatible or prior["plan_sha256"] != digest(plan_path) or prior["parent_fit_sha256"] != plan["fit_sha256"]
                or set(prior["protected_held_scripts"]) != protected):
            raise ValueError("The follow-up checkpoint came from different training or held speech")
        checkpoint = prior_path.with_name("conditions.safetensors")
        if digest(checkpoint) != prior["conditions_sha256"]:
            raise ValueError("The follow-up checkpoint changed")
        initial = load_file(checkpoint)["global_condition"]
        styles = prior["styles"]
    order = read_order(recipe["rows"], permitted)
    local = read_pinned(args.response / "local-native-aligned.json", pins["local_targets"])
    groups = acoustic_groups(args, local)
    if any(identifier in protected for _, identifier, _ in groups):
        raise ValueError("A protected word entered the acoustic optimizer")
    original_fit = read_pinned(args.parent / "fit-3/summary.json", plan["fit_sha256"])
    inherited_path = args.parent / "fit-3/conditions.safetensors"
    if digest(inherited_path) != original_fit["checkpoint_sha256"]:
        raise ValueError("The native condition used to generate the retention evidence changed")
    inherited = load_file(inherited_path)["global_condition"]
    by_style = dict(zip(original_fit["styles"], inherited, strict=True))
    reference = torch.stack([by_style.get(style, torch.zeros_like(inherited[0])) for style in styles])
    drift = read_pinned(args.response / "grade-training-word-drift.json", pins["word_drift"])
    scope = args.response / "capture-train"
    identity = read_pinned(scope / "source.json", drift["capture_source_sha256"])
    if emitted is not None and emitted["voice_sha256"] != identity["voice_sha256"]:
        raise ValueError("The emitted anchors use a different voice conditioning")
    assets = {}
    human_groups = {}
    if args.human_endpoints:
        human_root, human_groups, human_assets, human_source = load_human_endpoints(args, script_path, scripts)
        if identity["voice_sha256"] != human_source["voice_sha256"]:
            raise ValueError("Human training needs the original pinned native voice anchors")
        new_styles = sorted({style for _, style in human_groups} - set(styles))
        initial = torch.cat((initial, initial.new_zeros((len(new_styles), *initial.shape[1:]))))
        styles = styles + new_styles
        assets[human_root] = human_assets
    else:
        human_root = None
    original = read_pinned(args.parent / "mels/summary.json", original_fit["mels_sha256"])
    archived = capture_assets(args.parent, original["capture_summary_sha256"])
    native = {row["id"]: row for row in read_pinned(scope / "summary.json", pins["capture"])["rows"]}
    engine, core = load_audited_engine(args, identity)
    core.hift.f0_predictor.to(torch.float64)
    torch.manual_seed(20261216)
    high_only = args.protect_high_onsets or args.human_high_only
    human_styles = {style for _, style in human_groups}
    bounds = (.035, .035, .015) if emitted is not None else (.12, .12, .12)
    control = GradeKnots(initial.cuda(), high_only=high_only, bounds=bounds)
    original_control = SimpleNamespace(parent=reference.cuda())
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    rehearsal = []
    historical = () if emitted is not None else (("code", registration["code_contrasts"]),
                                                 ("retained", registration["clean_grade_rehearsal"]))
    for name, inputs in historical:
        for item in inputs:
            if item["script"] not in permitted:
                raise ValueError("A protected script entered lexical rehearsal")
            if args.human_high_only and item["style"] not in human_styles:
                continue
            if high_only and plan["arms"][item["condition"]]["strong_fraction"] <= .5:
                continue
            example = generated_example(args, engine, core, original_control, styles, plan, archived, native,
                                        item, name == "code")
            rehearsal.append((name, example))
    if emitted is not None:
        stock = Evidence(Path(emitted["archive_capture"]), {row["stock"]["id"]: row["stock"] for row in emitted["rehearsal"]},
                         engine, core)
        by_source = defaultdict(dict)
        cases = {row["id"]: row for row in scripts if row["split"] == "train"}
        for row in emitted["rehearsal"]:
            script = row["stock"]["id"].removesuffix("-stock")
            if (script not in cases or cases[script]["text"] != row["take"]["tagged_text"]
                    or cases[script]["style"] != row["style"] or row["grade"] not in ("low", "medium", "high")
                    or row["id"] != row["take"]["id"] or not row["id"].startswith(script + "-")):
                raise ValueError("Generated lexical rehearsal crossed its fitting registration")
            by_source[row["source"]][row["id"]] = row["take"]
        replay = {folder: Evidence(Path(folder), takes, engine, core, stock_evidence=stock)
                  for folder, takes in by_source.items()}
        for row in emitted["rehearsal"]:
            rehearsal.append(("emitted", replay[row["source"]].lexical(row)))
    acoustic = []
    examples = [("acoustic", *key, targets) for key, targets in groups.items()
                if not args.human_high_only or key[2] in human_styles]
    examples.extend(("human", human_root, *key, targets) for key, targets in human_groups.items())
    for position, (lane, root, identifier, style, targets) in enumerate(examples, 1):
        if root not in assets:
            receipt = root / "mels/summary.json"
            mel_sha = digest(receipt)
            if mel_sha not in {row["mels_sha256"] for row in local["native_sources"]}:
                raise ValueError("Unexpected native mel snapshot")
            mels = read_pinned(receipt, mel_sha)
            capture_source = read_pinned(root / "capture/source.json", mels["capture_source_sha256"])
            rows = capture_assets(root, mels["capture_summary_sha256"])
            mel_rows = {row["id"]: row for row in mels["rows"]}
            indices = {key: index for index, key in enumerate(rows)}
            assets[root] = rows, mel_rows, capture_source["seed"], indices
        rows, mel_rows, seed, indices = assets[root]
        torch.manual_seed(seed + indices[identifier])
        prepared = prepare(root, engine, core, {"style": style}, rows[identifier], mel_rows[identifier], targets,
                           measure_onsets=args.protect_high_onsets)
        if prepared is not None:
            acoustic.append((lane, prepared))
        print(f"prepare {position}/{len(examples)} {lane} {identifier} {style} "
              f"words={0 if prepared is None else len(prepared.targets)}", flush=True)
    steps = {key: torch.as_tensor(value, dtype=torch.float32, device="cuda") for key, value in order.items()}
    calibration = {}
    for _, sample in acoustic:
        key = sample.identifier, sample.style
        if key in emitted_by_script:
            index = styles.index(sample.style)
            start = torch.stack([delivery_shift(engine, core, sample, control.initial[index, level])[0].detach()
                                 for level in range(3)])
            calibration[key] = start.new_tensor(emitted_by_script[key]), start
    onset_windows = sum(len(row.onsets[0]) for _, row in acoustic if row.onsets is not None)
    if args.protect_high_onsets and onset_windows == 0:
        raise ValueError("No verified word-start windows entered the fit")
    schedule = acoustic + rehearsal
    strengths = Counter((lane, row.style) for lane, row in schedule)
    optimizer = torch.optim.AdamW(control.parameters(), lr=.006, foreach=False)
    outcomes = []
    total = 2 * len(schedule)
    for epoch in range(2):
        for lane, sample in Random(20261216 + epoch).sample(schedule, len(schedule)):
            optimizer.zero_grad(set_to_none=True)
            index = styles.index(sample.style)
            weight = (1.25 if lane == "acoustic" else 1.) / np.sqrt(strengths[lane, sample.style])
            if lane == "acoustic":
                identifier = sample.identifier
                loss, measured = acoustic_backward(
                    engine, core, sample, control, index, steps.get((sample.identifier, sample.style)), weight,
                    guard_onsets=args.protect_high_onsets, calibration=calibration.get((sample.identifier, sample.style)),
                )
            elif lane == "human":
                identifier = sample.identifier
                condition = control(index, 2)
                movement, preservation = delivery_shift(engine, core, sample, condition)
                scales = movement.new_tensor([3., 6., .4])
                term = F.smooth_l1_loss(movement / scales, sample.targets / scales, beta=.35)
                anchor = control.initial[index, 2] if args.human_high_only else 0.
                (weight * (term + preservation) + .25 * (condition - anchor).square().mean()).backward()
                loss = float(term.detach() + preservation.detach())
                measured = movement.detach().mean(dim=0).tolist()
            elif lane == "emitted":
                identifier = sample.key
                knot = ("low", "medium", "high").index(sample.setting[0])
                condition = control(index, knot)
                term, measure = lexical_loss(engine, core, sample, condition)
                (1.5 * weight * term + .25 * (condition - control.initial[index, knot]).square().mean()).backward()
                loss, measured = float(term.detach()), float(measure)
            else:
                identifier = sample.key
                condition = control.condition(index, *sample.setting)
                term, measure = lexical_loss(engine, core, sample, condition)
                anchor = 0.
                if high_only:
                    blend, amplitude = sample.setting
                    anchor = amplitude * torch.lerp(control.initial[index, 1], control.initial[index, 2], 2 * blend - 1)
                (term * weight + .25 * (condition - anchor).square().mean()).backward()
                loss, measured = float(term.detach()), float(measure)
            norm = torch.nn.utils.clip_grad_norm_(control.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
            outcomes.append({"lane": lane, "id": identifier, "style": sample.style, "loss": loss,
                             "measured": measured, "gradient": float(norm)})
            print(f"update {len(outcomes)}/{total} {lane} {sample.style} loss={loss:.6f}", flush=True)
    path = args.out / "conditions.safetensors"
    with torch.no_grad():
        knots = torch.stack([torch.stack([control(i, j) for j in range(3)]) for i in range(len(styles))])
    save_file({"global_condition": knots.cpu().contiguous()}, path)
    write_json(args.out / "summary.json", {
        "scope": "Direct fitted three-step ordinal acoustic supervision and generated lexical rehearsal",
        "order_sha256": args.order_sha256, "lexical_registration_sha256": args.lexical_sha256,
        "warm_start_sha256": args.previous_fit_sha256, "parent_fit_sha256": plan["fit_sha256"],
        "plan_sha256": digest(plan_path), "conditions_sha256": digest(path), "styles": styles,
        "grades": ["low", "medium", "high"], "protected_held_scripts": sorted(protected), "updates": outcomes,
        "acoustic_examples": sum(lane == "acoustic" for lane, _ in acoustic), "ordered_acoustic_examples": sum(
            lane == "acoustic" and (row.identifier, row.style) in order for lane, row in acoustic
        ), "retained_rehearsals": len(rehearsal), "peak_mib": torch.cuda.max_memory_reserved() / 1024 ** 2,
        "follow_up_sha256": follow_up_pin,
        **({"high_onset_protection": {"windows": onset_windows, "lower_knots_fixed": True,
                                     "peak_margin": 1.15, "minimum_peak": .015}}
           if args.protect_high_onsets else {}),
        "human_endpoint_binding": None if not args.human_endpoints else {
            "labels_sha256": args.human_endpoints[1], "mels_sha256": args.human_endpoints[2],
            "registered_words": sum(map(len, human_groups.values())),
            "optimized_words": sum(len(row.targets) for lane, row in acoustic if lane == "human"),
            "optimized_examples": sum(lane == "human" for lane, _ in acoustic),
        },
        **({"human_high_only": {"fitted_directions": sorted(human_styles), "lower_knots_fixed": True}}
           if args.human_high_only else {}),
        **({"emitted_calibration": {"anchors_sha256": emitted_pin, "calibrated_examples": len(calibration),
                                    "rehearsals": len(rehearsal), "condition_bounds": list(bounds)}}
           if emitted is not None else {}),
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("parent", "response", "previous", "out", "audit", "model", "upstream"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("order-sha256", "lexical-sha256", "previous-fit-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--follow-up", nargs=2, metavar=("SUMMARY", "SHA256"))
    parser.add_argument("--protect-high-onsets", action="store_true")
    parser.add_argument("--human-high-only", action="store_true")
    parser.add_argument("--emitted-anchors", nargs=2, metavar=("FILE", "SHA256"))
    parser.add_argument("--human-endpoints", nargs=4, metavar=("ROOT", "LABEL_SHA256", "MEL_SHA256", "PROVIDER_PANEL"))
    run(parser.parse_args())
