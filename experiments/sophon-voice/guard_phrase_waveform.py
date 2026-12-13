"""Test waveform-supervised Talker condition updates on disjoint training scripts."""

from collections import Counter
import json
from math import isfinite
from pathlib import Path
from statistics import mean

from safetensors.torch import save_file
import torch

from audit_opening_breath import digest, read_pinned
from compare_native_vocoder_energy import differentiable_spread, load_model, vocode, waveform_spread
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
            "fitting_styles": fitting_styles}


class WaveformMeasure:
    def __init__(self, args, audit, registration):
        weights = args.model / "e2/hift.safetensors"
        self.model, self.source = load_model(args.upstream, audit, weights, registration["phase_seed"])
        self.probes = registration["proposal"] | registration["transfer"]
        self.references = {}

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
        residual = waveform_spread(wave.numpy()) - self.references[reference] - target
        metrics = {"waveform_energy_error_db": abs(residual)}
        if training:
            with torch.enable_grad():
                active = candidate.requires_grad_()
                fixed = self.model.decode(x=active.unsqueeze(0), s=excitation, finalize=True).squeeze(0)
                torch.testing.assert_close(wave, fixed.detach(), rtol=0, atol=0)
                spread = differentiable_spread(fixed)
                derivative, = torch.autograd.grad(spread, active)
                # Use the fixed-excitation derivative only to propose the next condition.
                metrics["waveform_energy_loss"] = (mel * derivative.to(mel)).sum() * (1 if residual >= 0 else -1)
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


def proposal_gradients(keys, condition, evaluate, waveform):
    totals, counts = {}, Counter()
    for key in keys:
        active = condition.detach().requires_grad_()
        loss, terms = evaluate(key, active, training=True, waveform=waveform)
        axes = ("phrase_voiced_loss", "waveform_energy_loss")
        gradients = gradient_vectors({**terms, "loss": loss}, active, axes, additional=("loss",))
        for name, gradient in gradients.items():
            totals[name] = totals[name] + gradient if name in totals else gradient
            counts[name] += 1
    return [value / counts[name] for name, value in totals.items()]


def run(args, audit, contract, registration, styles, warm, evaluate, prepare_transfer):
    waveform = WaveformMeasure(args, audit, registration)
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
                comparison = paired_change(baseline, candidate)
                by_actor = {actor: paired_change({key: baseline[key] for key in cases},
                                                 {key: candidate[key] for key in cases})
                            for actor, cases in actors.items()}
                comparison["passed"] &= all(row["passed"] for row in by_actor.values())
                trials.append({"scale": scale, "observed": candidate, "by_actor": by_actor, **comparison})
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
