"""Test waveform-supervised Talker condition updates on disjoint training scripts."""

from collections import Counter
import json
from math import isfinite
from pathlib import Path
from statistics import mean

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from audit_opening_breath import digest, read_pinned
from compare_native_vocoder_energy import differentiable_spread, load_model, vocode, waveform_spread
from compare_phrase_energy_readouts import paired_ci
from phrase_common_descent import common_direction, gradient_vectors
from training_suite.training.sophon_voice.analysis_encoder import _json


STEP_SCALES = (0.125, 0.25, 0.5, 1.0)
PROTECTED = ("phrase_voiced_error", "replay_code_loss", "loss", "pitch_error_sum_st")


def read_registration(args, rows, links, groups, styles):
    plan = read_pinned(args.phrase_waveform_guard, args.phrase_waveform_guard_sha256)
    for name, expected in (("optimizer_pairs", args.registration_sha256),
                           ("existing_optimizer_fit", args.phrase_fit_sha256),
                           ("warm_start", args.initial_fit_sha256)):
        if plan[name]["sha256"] != expected:
            raise ValueError(f"Waveform guard binding changed for {name}")
    evidence = {}
    for name in ("fresh_waveform_confirmation", "native_condition_proof"):
        pin = plan[name]
        evidence[name] = read_pinned(Path(pin["path"]), pin["sha256"])
    fresh, native = evidence["fresh_waveform_confirmation"], evidence["native_condition_proof"]
    if not fresh["confirm_forward_accuracy"] or fresh["waveforms"] != 72 or native["checks"] != len(styles):
        raise ValueError("Waveform guard requires the qualifying forward and native-gradient evidence")
    protection = plan.get("proposal_protection", "pooled")
    if protection not in ("pooled", "per_actor"):
        raise ValueError("Unknown waveform proposal protection policy")
    splits, texts, strata = {"proposal": {}, "transfer": {}}, set(), Counter()
    if "prior_guard" in plan:
        item = plan["prior_guard"]
        prior = read_pinned(Path(item["path"]), item["sha256"])
        if plan["protected_optimizer_validation"] != prior["protected_optimizer_validation"]:
            raise ValueError("The expanded guard must keep the earlier sealed optimizer cases")
        if set(plan["protected_optimizer_validation"]).intersection(rows):
            raise ValueError("Reserved optimizer cases cannot enter an expanded guard")
        prior_texts = {row["text_sha256"] for row in prior["probes"]}
        cohort = {"proposal": set(groups["train"]), "transfer": set(groups["validation"])}
        if prior_texts.intersection(link["text_sha256"] for link in links.values()):
            raise ValueError("Expanded waveform probes reuse a previously opened guard script")
    else:
        if set(plan["protected_optimizer_validation"]) != set(groups["validation"]):
            raise ValueError("Waveform guard requires the sealed optimizer validation set")
        cohort = {split: set(groups["train"]) for split in splits}
    for probe in plan["probes"]:
        key, split, style, length = (probe[field] for field in ("case", "split", "style", "length_stratum"))
        text = probe["text_sha256"]
        if (split not in splits or key not in cohort[split] or key in splits[split] or text in texts
                or style != links[key]["style"] or text != links[key]["text_sha256"]
                or probe["speaker_id"] != links[key]["speaker_id"]
                or probe["acoustic_target"] != links[key]["acoustic_target"]
                or probe["native_reference"] != Path(rows[key]["pair"]["native_latent_file"]).stem):
            raise ValueError(f"Waveform guard probe changed or overlaps: {key}")
        splits[split][key] = probe
        texts.add(text)
        strata[split, style, length] += 1
    if "prior_guard" in plan:
        if any(splits[split].keys() != cohort[split] for split in cohort):
            raise ValueError("Expanded waveform guard must score the full admitted cohort")
        style_counts = Counter((split, row["style"]) for split, cases in splits.items() for row in cases.values())
        if any(style_counts[split, style] < 2 for split in splits for style in styles):
            raise ValueError("Expanded waveform guard requires at least two scripts per style and cohort")
    else:
        expected = Counter((split, style, length) for split in splits for style in styles
                           for length in ("shorter", "longer"))
        if strata != expected or set(splits["proposal"]).intersection(splits["transfer"]):
            raise ValueError("Waveform guard requires one disjoint script for each split, style and length")
    fitting_styles = list(styles)
    if protection == "per_actor":
        actor_counts = Counter((row["style"], row["speaker_id"]) for row in splits["proposal"].values())
        actors = {actor for _, actor in actor_counts}
        if len(actors) < 2:
            raise ValueError("Per-actor proposal protection requires at least two actors")
        fitting_styles = [style for style in styles if all(actor_counts[style, actor] >= 2 for actor in actors)]
        if not fitting_styles or plan.get("fitting_styles", styles) != fitting_styles:
            raise ValueError("Per-actor fitting styles must match the complete registered actor coverage")
    return {**splits, "phase_seed": fresh["phase_seed"], "proposal_protection": protection,
            "fitting_styles": fitting_styles, "phase_direction_audit": plan.get("phase_direction_audit"),
            "forward_search": plan.get("forward_search"),
            "recording_direction_diagnostic": plan.get("recording_direction_diagnostic"),
            "actor_direction_search": plan.get("actor_direction_search")}


class WaveformMeasure:
    def __init__(self, args, audit, registration):
        weights = args.model / "e2/hift.safetensors"
        self.model, self.source = load_model(args.upstream, audit, weights, registration["phase_seed"])
        self.probes = registration["proposal"] | registration["transfer"]
        self.references = {}
        self.phase_direction_audit = bool(registration.get("phase_direction_audit"))

    def measure(self, key, mel, original, target, *, training):
        probe = self.probes[key]
        if mel.shape[-1] != probe["mel_frames"]:
            raise ValueError(f"Waveform guard mel clock changed for {key}")
        reference = probe["native_reference"]
        candidate = mel.detach().cpu()
        with torch.no_grad():
            if reference not in self.references:
                wave, _ = vocode(self.model, self.source, original.detach().cpu())
                self.references[reference] = waveform_spread(wave.numpy())
            wave, excitation = vocode(self.model, self.source, candidate)
        movement = waveform_spread(wave.numpy()) - self.references[reference]
        residual = movement - target
        metrics = {"waveform_energy_error_db": abs(residual), "waveform_delta_db": movement}
        if training:
            with torch.enable_grad():
                active = candidate.requires_grad_()
                fixed = self.model.decode(x=active.unsqueeze(0), s=excitation, finalize=True).squeeze(0)
                torch.testing.assert_close(wave, fixed.detach(), rtol=0, atol=0)
                spread = differentiable_spread(fixed)
                derivative, = torch.autograd.grad(spread, active)
                fixed = (mel * derivative.to(mel)).sum()
                metrics["waveform_energy_loss"] = fixed * (1 if residual >= 0 else -1)
                if self.phase_direction_audit:
                    from audit_vocoder_energy_directions import phase_averaged_slope

                    averaged, changed = phase_averaged_slope(self.model, self.source, active, wave, derivative)
                    metrics.update(fixed_phase_slope=fixed, average_phase_slope=(mel * averaged.to(mel)).sum(),
                                   effective_phase_shifts=changed)
        return metrics


def score(key, condition, evaluate, waveform):
    with torch.no_grad():
        loss, terms = evaluate(key, condition, training=False, waveform=waveform)
    values = {name: float(terms[name]) for name in (
        "waveform_energy_error_db", "phrase_energy_error_db", "phrase_voiced_error", "replay_code_loss")}
    values.update(loss=float(loss), pitch_contexts=0., pitch_error_sum_st=0.)
    if "pitch_contexts" in terms:
        values.update(pitch_contexts=float(terms["pitch_contexts"]), pitch_error_sum_st=float(terms["pitch_error_sum_st"]))
    if not all(isfinite(value) for value in values.values()):
        raise ValueError(f"Nonfinite waveform guard metric for {key}")
    return values


def paired_change(baseline, candidate):
    if baseline.keys() != candidate.keys() or not baseline:
        raise ValueError("Waveform guard requires complete matched cases")
    if any(baseline[key]["pitch_contexts"] != candidate[key]["pitch_contexts"] for key in baseline):
        raise ValueError("Waveform guard pitch coverage changed")
    difference = {metric: mean(candidate[key][metric] - baseline[key][metric] for key in baseline)
                  for metric in ("waveform_energy_error_db", *PROTECTED)}
    contexts = sum(row["pitch_contexts"] for row in baseline.values())
    return {"mean_change": difference, "cases": len(baseline), "pitch_contexts": int(contexts),
            "passed": difference["waveform_energy_error_db"] < 0 and all(difference[name] <= 0 for name in PROTECTED)}


def compare_actors(baseline, candidate, actors):
    comparison = paired_change(baseline, candidate)
    by_actor = {actor: paired_change({key: baseline[key] for key in cases}, {key: candidate[key] for key in cases})
                for actor, cases in actors.items()}
    comparison["passed"] &= all(row["passed"] for row in by_actor.values())
    return {**comparison, "by_actor": by_actor}


def mean_gradients(keys, condition, evaluate, waveform):
    totals, counts = {}, Counter()
    for key in keys:
        active = condition.detach().requires_grad_()
        loss, terms = evaluate(key, active, training=True, waveform=waveform)
        axes = ("phrase_voiced_loss", "waveform_energy_loss")
        gradients = gradient_vectors({**terms, "loss": loss}, active, axes, additional=("loss",))
        for name, gradient in gradients.items():
            totals[name] = totals[name] + gradient if name in totals else gradient
            counts[name] += 1
    return {name: value / counts[name] for name, value in totals.items()}


def proposal_gradients(keys, condition, evaluate, waveform):
    return list(mean_gradients(keys, condition, evaluate, waveform).values())


def confirm_condition_directions(args, contract, registration, styles, warm, evaluate, waveform, prepare_transfer):
    study = registration["phase_direction_audit"]
    evidence = {name: read_pinned(Path(pin["path"]), pin["sha256"]) for name, pin in study.items() if name != "deltas"}
    archive = evidence["archive"]
    reference = archive["metrics"][0]["references"]["recomputed_excitation"]
    past, endpoint = evidence["baseline_transfer"], evidence["endpoint"]
    if (archive["eligible"] != 58 or archive["metrics"][0]["scale"] != .01
            or reference["phase_average_minus_fixed_error_ci95_db"][1] >= 0
            or reference["sign_matches"]["phase_averaged_vocoder"] <= reference["sign_matches"]["vocoder"]
            or past["styles_proposed"] != 0 or any(row["selected"] for row in past["rows"].values())
            or {key for row in past["rows"].values() for key in row["baseline"]} != registration["transfer"].keys()
            or endpoint["styles"] != styles or endpoint["audit_sha256"] != contract["audit_sha256"]
            or endpoint["voice_sha256"] != contract["voice_sha256"]):
        raise ValueError("Fresh phase confirmation requires the qualified archive and baseline-only native scripts")
    pin = study["deltas"]
    path = Path(pin["path"])
    if digest(path) != pin["sha256"] or pin["sha256"] != endpoint["best"]["condition_sha256"]:
        raise ValueError("The native phase confirmation direction differs from its original checkpoint")
    target = load_file(path)["global_condition"].to(warm)
    if target.shape != warm.shape or not torch.isfinite(target).all():
        raise ValueError("Native phase confirmation requires a finite original condition table")
    direction = target - warm
    norm = direction.norm(dim=1, keepdim=True)
    if (norm <= 0).any():
        raise ValueError("Native phase confirmation needs a nonzero direction for every style")
    direction = direction / norm * args.rate * warm.shape[1] ** .5
    prepare_transfer(registration["transfer"])
    rows = []
    fractions = STEP_SCALES[:2]
    names = ("fixed_phase_slope", "average_phase_slope")
    for key, probe in registration["transfer"].items():
        index = styles.index(probe["style"])
        active = warm[index].detach().requires_grad_()
        loss, terms = evaluate(key, active, training=True, waveform=waveform)
        slopes = {}
        for number, name in enumerate(names):
            gradient, = torch.autograd.grad(terms[name], active, retain_graph=number == 0)
            slopes[name] = float(gradient @ direction[index])
        shifts = terms["effective_phase_shifts"]
        del loss, terms
        with torch.no_grad():
            _, baseline = evaluate(key, active.detach(), training=False, waveform=waveform)
            trials = []
            for fraction in fractions:
                _, candidate = evaluate(key, active.detach() + fraction * direction[index], training=False, waveform=waveform)
                response = candidate["waveform_delta_db"] - baseline["waveform_delta_db"]
                observed = {"fraction": fraction, "actual_db": response,
                            **{name: value * fraction for name, value in slopes.items()}}
                if not all(isfinite(value) for value in observed.values()):
                    raise ValueError(f"Nonfinite phase confirmation measurement for {key}")
                trials.append(observed)
        rows.append({"case": key, "style": probe["style"], "text_sha256": probe["text_sha256"],
                     "effective_phase_shifts": shifts, "trials": trials})
        print(json.dumps({"phase": "native-phase-confirmation", "done": len(rows), "total": len(registration["transfer"]),
                          "case": key}), flush=True)
    scripts = np.array([row["text_sha256"] for row in rows])
    summary = []
    for index, fraction in enumerate(fractions):
        actual = np.array([row["trials"][index]["actual_db"] for row in rows])
        predicted = {name: np.array([row["trials"][index][name] for row in rows]) for name in names}
        errors = {name: np.abs(values - actual) for name, values in predicted.items()}
        summary.append({"fraction": fraction, "mae_db": {name: float(values.mean()) for name, values in errors.items()},
                        "sign_matches": {name: int((np.sign(values) == np.sign(actual)).sum())
                                         for name, values in predicted.items()},
                        "paired_ci95_db": paired_ci(errors[names[1]], errors[names[0]], scripts)})
    primary = summary[0]
    _json(args.out / "summary.json", {"scope": "Phase direction proof through pinned native Talker and E2 conditioning",
          "contract": contract, "measured": len(rows), "metrics": summary, "rows": rows,
          "admit_phase_direction_fit": (primary["paired_ci95_db"][1] < 0
                                        and primary["sign_matches"][names[1]] > primary["sign_matches"][names[0]])})


def search_measured_directions(args, contract, registration, styles, warm, evaluate, waveform):
    study = registration["forward_search"]
    if registration["proposal_protection"] != "per_actor" or not study["endpoints"]:
        raise ValueError("Measured direction search requires a pinned actor-balanced proposal cohort")
    directions = {}
    for name, endpoint in study["endpoints"].items():
        item, vector_pin = endpoint["summary"], endpoint["conditions"]
        source = read_pinned(Path(item["path"]), item["sha256"])
        if (any(source[key] != contract[key] for key in ("styles", "audit_sha256", "voice_sha256"))
                or source["best"]["condition_sha256"] != vector_pin["sha256"]
                or digest(Path(vector_pin["path"])) != vector_pin["sha256"]):
            raise ValueError(f"The earlier native endpoint changed: {name}")
        target = load_file(vector_pin["path"])["global_condition"].to(warm)
        if target.shape != warm.shape or not torch.isfinite(target).all():
            raise ValueError(f"The earlier endpoint changed native condition geometry: {name}")
        vector = target - warm
        norm = vector.norm(dim=1, keepdim=True)
        if (norm <= 0).any():
            raise ValueError(f"The earlier endpoint lacks a direction for some styles: {name}")
        directions[name] = vector / norm * args.rate * warm.shape[1] ** .5
    deltas = torch.zeros_like(warm)
    results, done = {}, 0
    fractions = STEP_SCALES[:2]
    for index, style in enumerate(styles):
        keys = [key for key, row in registration["proposal"].items() if row["style"] == style]
        actors = {}
        for key in keys:
            actors.setdefault(registration["proposal"][key]["speaker_id"], []).append(key)
        baseline = {key: score(key, warm[index], evaluate, waveform) for key in keys}
        trials = []
        if style in registration["fitting_styles"]:
            for name, direction in directions.items():
                for fraction in fractions:
                    condition = warm[index] + direction[index] * fraction
                    candidate = {key: score(key, condition, evaluate, waveform) for key in keys}
                    trials.append({"direction": name, "fraction": fraction, "observed": candidate,
                                   **compare_actors(baseline, candidate, actors)})
        selected = min((row for row in trials if row["passed"]), default=None,
                       key=lambda row: row["mean_change"]["waveform_energy_error_db"])
        if selected is not None:
            deltas[index] = directions[selected["direction"]][index] * selected["fraction"]
        results[style] = {"baseline": baseline, "trials": trials,
                          "selected": ({key: selected[key] for key in ("direction", "fraction")}
                                       if selected is not None else None)}
        done += len(keys)
        print(json.dumps({"phase": "forward-search", "done": done, "total": len(registration["proposal"]),
                          "style": style, "selected": results[style]["selected"]}), flush=True)
    vectors = args.out / "proposal-deltas.safetensors"
    save_file({"delta": deltas.cpu()}, vectors)
    _json(args.out / "summary.json", {"scope": "Development-only measured native direction selection",
          "contract": contract, "measured": done, "fractions": fractions, "rows": results,
          "styles_proposed": sum(row["selected"] is not None for row in results.values()),
          "proposal_deltas_sha256": digest(vectors)})


def measure_recording_directions(args, contract, registration, styles, warm, evaluate, waveform):
    pin = registration["recording_direction_diagnostic"]["global_measurement"]
    previous = read_pinned(Path(pin["path"]), pin["sha256"])
    fields = ("audit_sha256", "voice_sha256", "registration_sha256", "initial_fit_sha256",
              "targets_sha256", "phrase_fit_sha256", "learning_rate")
    if any(previous["contract"][field] != contract[field] for field in fields):
        raise ValueError("The recording diagnostic requires the original native baseline and proposal cohort")
    references = {key: value for row in previous["rows"].values() for key, value in row["baseline"].items()}
    if references.keys() != registration["proposal"].keys() or registration["proposal_protection"] != "per_actor":
        raise ValueError("The recording diagnostic requires the complete opened actor-balanced proposal cohort")

    fractions = STEP_SCALES[:2]
    by_style = {style: index for index, style in enumerate(styles)}
    selected_steps, rows = {}, {}
    for done, (key, probe) in enumerate(registration["proposal"].items(), 1):
        style = probe["style"]
        condition = warm[by_style[style]]
        baseline = score(key, condition, evaluate, waveform)
        if baseline != references[key]:
            raise ValueError(f"Recording diagnostic did not reproduce the original baseline for {key}")
        gradients = proposal_gradients((key,), condition, evaluate, waveform)
        direction, geometry = common_direction(torch.stack(gradients))
        trials = []
        if direction is not None:
            step = -args.rate * condition.numel() ** .5 * direction / direction.norm()
            for fraction in fractions:
                candidate = score(key, condition + fraction * step, evaluate, waveform)
                trials.append({"fraction": fraction, "observed": candidate,
                               **paired_change({key: baseline}, {key: candidate})})
        selected = min((trial for trial in trials if trial["passed"]), default=None,
                       key=lambda trial: trial["mean_change"]["waveform_energy_error_db"])
        if selected is not None:
            selected_steps[key] = (selected["fraction"] * step).detach().cpu().contiguous()
        rows[key] = {"style": style, "speaker_id": probe["speaker_id"], "geometry": geometry,
                     "baseline": baseline, "trials": trials,
                     "selected_fraction": None if selected is None else selected["fraction"]}
        print(json.dumps({"phase": "recording-direction", "done": done, "total": len(references),
                          "style": style, "case": key, "selected": rows[key]["selected_fraction"]}), flush=True)

    teacher_steps = None
    if selected_steps:
        destination = args.out / "training-case-deltas.safetensors"
        save_file(selected_steps, destination)
        teacher_steps = digest(destination)
    _json(args.out / "summary.json", {
        "scope": "Training-only diagnostic of independent directions with access to human target audio",
        "contract": contract, "previous_global_measurement_sha256": pin["sha256"],
        "fractions": fractions, "measured": len(rows), "cases_with_qualifying_steps": len(selected_steps),
        "training_case_deltas_sha256": teacher_steps, "rows": rows,
        "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
    })


def actor_direction_axes(gradients):
    """Use shared protection gradients and their orthogonal signed waveform axis."""
    energy, protection = [], []
    for actor in gradients:
        gradient = actor["waveform_energy_loss"]
        norm = gradient.norm()
        if norm > 0:
            energy.append(gradient / norm)
        protection.extend(value for name, value in actor.items() if name != "waveform_energy_loss")
    preserving, geometry = common_direction(torch.stack(protection))
    if preserving is None:
        return None, geometry
    preserving = -preserving / preserving.norm()
    waveform = torch.zeros_like(preserving)
    if energy:
        waveform = -torch.stack(energy).mean(0)
        waveform = waveform - (waveform @ preserving) * preserving
        norm = waveform.norm()
        if norm > 1e-5:
            waveform = waveform / norm
        else:
            waveform = torch.zeros_like(preserving)
    return (preserving, waveform), {**geometry, "waveform_axis": bool(waveform.norm() > 0)}


def search_actor_directions(args, contract, registration, styles, warm, evaluate, waveform):
    pin = registration["actor_direction_search"]
    previous = read_pinned(Path(pin["path"]), pin["sha256"])
    fields = ("audit_sha256", "voice_sha256", "registration_sha256", "initial_fit_sha256",
              "targets_sha256", "phrase_fit_sha256", "learning_rate")
    if any(previous["contract"][field] != contract[field] for field in fields):
        raise ValueError("Actor direction search requires the original native baseline and proposal cohort")
    references = {key: value["baseline"] for key, value in previous["rows"].items()}
    if references.keys() != registration["proposal"].keys() or registration["proposal_protection"] != "per_actor":
        raise ValueError("Actor direction search requires the complete actor-balanced proposal cohort")

    fractions = STEP_SCALES[:2]
    results, done = {}, 0
    deltas = torch.zeros_like(warm)
    for index, style in enumerate(styles):
        condition = warm[index]
        actors = {}
        for key, probe in registration["proposal"].items():
            if probe["style"] == style:
                actors.setdefault(probe["speaker_id"], []).append(key)
        keys = sorted(key for group in actors.values() for key in group)
        baseline = {key: score(key, condition, evaluate, waveform) for key in keys}
        if any(value != references[key] for key, value in baseline.items()):
            raise ValueError(f"Actor direction search did not reproduce the original {style} baseline")
        print(json.dumps({"phase": "actor-direction-search", "done": done, "total": len(references),
                          "style": style, "verified_baselines": len(baseline)}), flush=True)
        axes, geometry = None, {"decision": "insufficient_actor_support"}
        if style in registration["fitting_styles"]:
            gradients = [mean_gradients(group, condition, evaluate, waveform) for group in actors.values()]
            axes, geometry = actor_direction_axes(gradients)
        trials = []
        selected = None
        if axes is not None:
            preserving, energy = axes
            signs = (-1, 0, 1) if geometry["waveform_axis"] else (0,)
            for fraction in fractions:
                for sign in signs:
                    orientation = preserving + sign * energy
                    step = args.rate * condition.numel() ** .5 * fraction * orientation / orientation.norm()
                    observed = {key: score(key, condition + step, evaluate, waveform) for key in keys}
                    trial = {"fraction": fraction, "waveform_sign": sign, "observed": observed,
                             **compare_actors(baseline, observed, actors)}
                    trials.append(trial)
                    print(json.dumps({"phase": "actor-direction-search", "done": done, "total": len(references),
                                      "style": style, "trial": len(trials), "trial_passed": trial["passed"]}),
                          flush=True)
                    if trial["passed"] and (selected is None or trial["mean_change"]["waveform_energy_error_db"]
                                            < selected["mean_change"]["waveform_energy_error_db"]):
                        deltas[index] = step
                        selected = trial
        results[style] = {"baseline": baseline, "trials": trials, "geometry": geometry,
                          "selected": {key: selected[key] for key in ("fraction", "waveform_sign")}
                          if selected is not None else None}
        done += len(keys)
        print(json.dumps({"phase": "actor-direction-search", "done": done, "total": len(references),
                          "style": style, "selected": results[style]["selected"]}), flush=True)
    vectors = args.out / "proposal-deltas.safetensors"
    save_file({"delta": deltas.cpu()}, vectors)
    _json(args.out / "summary.json", {"scope": "Development-only actor-balanced exact waveform direction search",
          "contract": contract, "recording_measurement_sha256": pin["sha256"], "measured": done,
          "fractions": fractions, "rows": results, "proposal_deltas_sha256": digest(vectors),
          "styles_proposed": sum(row["selected"] is not None for row in results.values()),
          "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2})


def run(args, audit, contract, registration, styles, warm, evaluate, prepare_transfer):
    waveform = WaveformMeasure(args, audit, registration)
    if registration.get("actor_direction_search"):
        return search_actor_directions(args, contract, registration, styles, warm, evaluate, waveform)
    if registration.get("recording_direction_diagnostic"):
        return measure_recording_directions(args, contract, registration, styles, warm, evaluate, waveform)
    if registration.get("phase_direction_audit"):
        return confirm_condition_directions(args, contract, registration, styles, warm, evaluate, waveform, prepare_transfer)
    if registration.get("forward_search"):
        return search_measured_directions(args, contract, registration, styles, warm, evaluate, waveform)
    deltas = torch.zeros_like(warm)
    proposals = {}
    done = 0
    total = len(registration["proposal"]) + len(registration["transfer"])
    for index, style in enumerate(styles):
        keys = [key for key, row in registration["proposal"].items() if row["style"] == style]
        condition = warm[index]
        baseline = {key: score(key, condition, evaluate, waveform) for key in keys}
        actors = {}
        if registration["proposal_protection"] == "per_actor":
            for key in keys:
                actor = registration["proposal"][key]["speaker_id"]
                actors.setdefault(actor, []).append(key)
        direction = None
        geometry = {"decision": "insufficient_actor_support"}
        if style in registration["fitting_styles"]:
            gradient_groups = actors.values() if actors else (keys,)
            gradients = [vector for cases in gradient_groups
                         for vector in proposal_gradients(cases, condition, evaluate, waveform)]
            direction, geometry = common_direction(torch.stack(gradients))
        trials = []
        selected = None
        if direction is not None:
            step = -args.rate * (condition.numel() ** .5) * direction
            for scale in STEP_SCALES:
                candidate = {key: score(key, condition + scale * step, evaluate, waveform) for key in keys}
                trials.append({"scale": scale, "observed": candidate, **compare_actors(baseline, candidate, actors)})
            selected = min((trial for trial in trials if trial["passed"]), default=None,
                           key=lambda trial: trial["mean_change"]["waveform_energy_error_db"])
            if selected is not None:
                deltas[index] = selected["scale"] * step
        proposals[style] = {"baseline": baseline, "geometry": geometry, "trials": trials,
                            "selected_scale": selected["scale"] if selected is not None else None}
        done += len(keys)
        print(json.dumps({"phase": "proposal", "done": done, "total": total,
                          "style": style, "selected_scale": proposals[style]["selected_scale"]}), flush=True)
    vectors = args.out / "proposal-deltas.safetensors"
    save_file({"delta": deltas.cpu()}, vectors)
    _json(args.out / "proposal.json", {"contract": contract, "step_scales": STEP_SCALES, "rows": proposals,
                                      "protection": registration["proposal_protection"],
                                      "proposal_deltas_sha256": digest(vectors)})

    prepare_transfer(registration["transfer"])
    results = {}
    for index, style in enumerate(styles):
        keys = [key for key, row in registration["transfer"].items() if row["style"] == style]
        baseline = {key: score(key, warm[index], evaluate, waveform) for key in keys}
        selected = proposals[style]["selected_scale"] is not None
        candidate = ({key: score(key, warm[index] + deltas[index], evaluate, waveform) for key in keys}
                     if selected else baseline)
        results[style] = {"selected": selected, "baseline": baseline, "candidate": candidate,
                          **paired_change(baseline, candidate)}
        done += len(keys)
        print(json.dumps({"phase": "transfer", "done": done, "total": total,
                          "style": style, "selected": selected, "passed": results[style]["passed"]}), flush=True)
    selected_results = [row for row in results.values() if row["selected"]]
    unsupported = sorted(set(styles) - set(registration["fitting_styles"]))
    _json(args.out / "summary.json", {
        "scope": "Training-only original Talker conditioning with a full CPU vocoder forward acceptance check",
        "contract": contract, "proposal_sha256": digest(args.out / "proposal.json"),
        "styles_proposed": len(selected_results), "styles_passed": sum(row["passed"] for row in selected_results),
        "unsupported_styles": unsupported,
        "admit_optimizer_validation": (not unsupported and bool(selected_results)
                                       and all(row["passed"] for row in selected_results)
                                       and any(row["pitch_contexts"] for row in selected_results)),
        "rows": results, "peak_reserved_mib": torch.cuda.max_memory_reserved() / 1024**2,
    })
