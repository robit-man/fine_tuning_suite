"""Fit original Talker conditions with measured spectral, word and timing safeguards."""

from argparse import ArgumentParser
from collections import defaultdict
import fcntl
import math
import os
from pathlib import Path
from types import SimpleNamespace

from safetensors.torch import save
import torch

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_delivery import GRADED_STRENGTHS, LEXICAL_GUARDS
from phrase_common_descent import common_direction
from probe_native_spectral_gradients import load_setup, prepare_evaluation
from training_suite.training.sophon_voice.analysis_encoder import _atomic, _json


OBJECTIVES = ("native_mel_effort", *LEXICAL_GUARDS, "replay_cursor_loss", "replay_stop_loss")
ACCEPTANCE = {"maximum_increase_full_or_opening_lexical_loss": 0.,
              "maximum_increase_cursor_or_ending_loss": 0.,
              "required_spectral_improvement_at_any_strength": True,
              "check_spectral_loss_at_each_strength": True}


def read_asset(item):
    return read_pinned(Path(item["path"]), item["sha256"])


def check_schedule(plan, audit_sha256):
    inputs = plan["inputs"]
    targets, registry, guard, anchors, probe, hold = (
        read_asset(inputs[key]) for key in ("spectral_targets", "optimizer", "guarded", "anchors", "probe", "frozen_hold")
    )
    by_id = {row["case"]: row for row in targets["rows"]}
    cases = [case for batch in plan["batches"] for case in batch["cases"]]
    if (plan["strengths"] != list(GRADED_STRENGTHS) or plan["acceptance"] != ACCEPTANCE
            or plan["optimizer_validation_audio_opened"] is not False
            or len(cases) != plan["fitting_cases"] or len(by_id) != len(targets["rows"])
            or sorted(cases) != sorted(by_id) or not set(cases) <= set(registry["groups"]["train"])
            or set(cases) & set(registry["groups"]["validation"])):
        raise ValueError("The schedule must cover the whole spectral fitting set without opening validation")
    if (guard["audit_sha256"] != audit_sha256 or len(guard["styles"]) != len(set(guard["styles"]))
            or set(guard["styles"]) != {row["style"] for row in by_id.values()}):
        raise ValueError("The guarded warm start does not match the registered optimizer")
    expected = {"native_registration_sha256": "optimizer", "frozen_hold_sha256": "frozen_hold",
                "calibration_sha256": "calibration"}
    if (any(targets[key] != inputs[source]["sha256"] for key, source in expected.items())
            or guard["registration_sha256"] != inputs["optimizer"]["sha256"]
            or guard["targets_sha256"] != inputs["paired_frames"]["sha256"]
            or guard["native_lexical_replay_sha256"] != inputs["lexical_replay"]["sha256"]
            or anchors["targets_sha256"] != inputs["spectral_targets"]["sha256"]
            or probe["anchors_sha256"] != inputs["anchors"]["sha256"]
            or probe["targets_sha256"] != inputs["spectral_targets"]["sha256"]
            or probe["guarded_sha256"] != inputs["guarded"]["sha256"]
            or probe["cases"] != len(probe["rows"]) or not probe["rows"]
            or any(row["case"] not in by_id or not row["zero_mel_exact"] for row in probe["rows"])):
        raise ValueError("The original guarded, spectral and neutral preflight receipts must match")
    protected = [row for group in hold["cohorts"].values() for row in group]
    for batch in plan["batches"]:
        rows = [by_id[key] for key in batch["cases"]]
        if (len({row["actor"] for row in rows}) < 2 or any(row["split"] != "train" or row["style"] != batch["style"]
                                                        for row in rows)):
            raise ValueError("Each batch must preserve its registered fitting style and reader mixture")
        for row in rows:
            link = registry["links"][row["case"]]
            if ((row["actor"], row["script_sha256"], row["style"], row["native_reference"]) !=
                    (link["speaker_id"], link["text_sha256"], link["style"], link["native_reference"])):
                raise ValueError(f"Original paired-stimulus metadata changed for {row['case']}")
    for field, reserved_field in (("actor", "speaker"), ("script_sha256", "script_sha256")):
        if {row[field] for row in by_id.values()} & {row[reserved_field] for row in protected}:
            raise ValueError("A fitting case overlaps the independent qualification inventory")
    radii = plan["line_search_l2_radii"]
    if not radii or sorted(set(radii), reverse=True) != radii or any(not math.isfinite(r) or r <= 0 for r in radii):
        raise ValueError("Use the registered positive finite step radii in descending order")
    return by_id


def batch_losses(evaluators, current, *, with_gradient=False, progress=None):
    current = current.detach().requires_grad_()
    totals = current.new_zeros((len(GRADED_STRENGTHS), len(OBJECTIVES)), dtype=torch.float64)
    gradients = current.new_zeros((*totals.shape, *current.shape)) if with_gradient else None
    for number, evaluate in enumerate(evaluators, 1):
        for level, strength in enumerate(GRADED_STRENGTHS):
            terms, _ = evaluate(current, strength, protect_timing=True)
            totals[level].add_(torch.stack(terms).detach())
            if with_gradient:
                for objective, term in enumerate(terms):
                    vector, = torch.autograd.grad(term, current, retain_graph=objective + 1 < len(terms))
                    gradients[level, objective].add_(vector.detach())
        if progress is not None:
            progress(number)
    totals /= len(evaluators)
    if not torch.isfinite(totals).all():
        raise ValueError("Measured objective losses must be finite")
    return totals, gradients / len(evaluators) if with_gradient else None


def accepts(before, after):
    return bool((after <= before).all() and (after[:, 0] < before[:, 0]).any())


def update_batch(evaluators, start, radii, *, gradient_progress=None):
    before, gradients = batch_losses(evaluators, start, with_gradient=True, progress=gradient_progress)
    direction, solution = common_direction(gradients.flatten(0, 1))
    trace = {"before": before.cpu().tolist(), "common_descent": solution, "trials": [], "accepted_radius": None}
    if direction is None:
        return start, trace
    direction = direction / direction.norm()
    for radius in radii:
        proposed = start - radius * direction
        after, _ = batch_losses(evaluators, proposed)
        accepted = accepts(before, after)
        trace["trials"].append({"condition_step_l2": radius, "losses": after.cpu().tolist(), "accepted": accepted})
        if accepted:
            trace["accepted_radius"] = radius
            return proposed, trace
    return start, trace


def make_evaluators(setup, paths, targets, batch):
    return [prepare_evaluation(setup.engine, setup.core, paths.paired_frames.parent, setup.sources[key],
                               setup.refs, targets[key], setup.scale) for key in batch["cases"]]


def save_progress(path, identity, controls, history):
    state = {"identity": identity, "controls": controls.detach().cpu(), "history": history}
    _atomic(path, lambda stream: torch.save(state, stream))


def fit(args, plan, targets):
    paths = SimpleNamespace(**vars(args))
    for key, field in (("guarded", "guarded"), ("paired_frames", "paired_frames"), ("anchors", "anchors"),
                       ("spectral_targets", "targets"), ("calibration", "calibration"), ("lexical_replay", "lexical")):
        asset = plan["inputs"][key]
        setattr(paths, field, Path(asset["path"]))
        setattr(paths, field + "_sha256", asset["sha256"])
    identity = {"plan_sha256": args.plan_sha256, "audit_sha256": args.audit_sha256,
                "worker_sha256": digest(Path(__file__)), "device": args.gpu,
                "torch": str(torch.__version__), "memory_mib": args.memory_mib}
    progress = args.out / "progress.pt"
    if args.resume and (args.out / "summary.json").exists():
        raise ValueError("The fitting run has already sealed a decision")
    state = torch.load(progress, map_location="cpu", weights_only=True) if progress.exists() else None
    if state is not None and (not args.resume or state["identity"] != identity):
        raise ValueError("Resume requires the original sealed inputs, runner and lease device")
    setup = load_setup(paths)
    history = state["history"] if state else []
    controls = state["controls"].to(setup.controls) if state else setup.controls.clone()
    batches = plan["batches"]
    if (controls.shape != setup.controls.shape or not torch.isfinite(controls).all()
            or [row["cases"] for row in history] != [row["cases"] for row in batches[:len(history)]]):
        raise ValueError("Resume must preserve the registered batch order and finite control geometry")
    _json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib, "pid": os.getpid()})
    completed_pairs = sum(len(row["cases"]) for row in history)
    for number, batch in enumerate(batches[len(history):], len(history) + 1):
        key = setup.styles.index(batch["style"])
        style = batch["style"]

        def report_gradient(pairs):
            print(f"Spectral gradient pairs {completed_pairs + pairs}/{plan['fitting_cases']} {style}", flush=True)

        evaluators = make_evaluators(setup, paths, targets, batch)
        updated, trace = update_batch(evaluators, controls[:, key], plan["line_search_l2_radii"],
                                      gradient_progress=report_gradient)
        controls[:, key].copy_(updated)
        history.append({**batch, **trace})
        save_progress(progress, identity, controls, history)
        del evaluators
        completed_pairs += len(batch["cases"])
        print(f"Spectral batches {number}/{len(batches)} {style} accepted_radius={trace['accepted_radius']}",
              flush=True)

    # Measure spillover from later updates across every batch for each changed style.
    sums = defaultdict(list)
    changed = [style for index, style in enumerate(setup.styles)
               if not torch.equal(controls[:, index], setup.controls[:, index])]
    checked = [batch for batch in batches if batch["style"] in changed]
    for number, batch in enumerate(checked, 1):
        index = setup.styles.index(batch["style"])
        evaluators = make_evaluators(setup, paths, targets, batch)
        baseline, _ = batch_losses(evaluators, setup.controls[:, index])
        after, _ = batch_losses(evaluators, controls[:, index])
        sums[batch["style"]].append((len(batch["cases"]), baseline, after))
        del evaluators
        print(f"Fitting envelope batches {number}/{len(checked)} {batch['style']}", flush=True)
    decisions, selected = {}, []
    for index, style in enumerate(setup.styles):
        if style not in sums:
            decisions[style] = {"accepted": False, "reason": "no_changed_control"}
            continue
        examples = sum(size for size, _, _ in sums[style])
        baseline = sum(size * old for size, old, _ in sums[style]) / examples
        trial = sum(size * new for size, _, new in sums[style]) / examples
        accepted = accepts(baseline, trial)
        decisions[style] = {"accepted": accepted, "cases": examples, "baseline": baseline.cpu().tolist(),
                            "trial": trial.cpu().tolist()}
        if accepted:
            selected.append(style)
        else:
            controls[:, index].copy_(setup.controls[:, index])
    best = None
    if selected:
        path = args.out / "conditions.safetensors"
        tensors = {name: tensor.cpu().contiguous()
                   for name, tensor in zip(("global_condition", "strength_curvature"), controls, strict=True)}
        _atomic(path, lambda stream: stream.write(save(tensors)))
        best = {"condition_sha256": digest(path), "styles": selected}
    guard = read_asset(plan["inputs"]["guarded"])
    write_json(args.out / "summary.json", {
        "scope": "Fitting-only native spectral batch optimization. Original emitted and held qualification pending.",
        "contract": identity, "audit_sha256": args.audit_sha256, "registration_sha256": guard["registration_sha256"],
        "voice_sha256": guard["voice_sha256"], "initial_fit_sha256": plan["inputs"]["guarded"]["sha256"],
        "styles": setup.styles, "seed": guard["seed"], "graded_latent_strengths": plan["strengths"],
        "objectives": OBJECTIVES, "batches": history, "batch_steps_accepted": sum(
            row["accepted_radius"] is not None for row in history
        ), "fitting_envelope": decisions, "best": best, "optimizer_validation_audio_opened": False,
    })


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("plan", "model", "upstream", "audit", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("plan-sha256", "audit-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", required=True, type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    plan = read_pinned(args.plan, args.plan_sha256)
    targets = check_schedule(plan, args.audit_sha256)
    args.out.mkdir(mode=0o700, exist_ok=args.resume)
    with (args.out / ".training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fit(args, plan, targets)


if __name__ == "__main__":
    main()
