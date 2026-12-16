"""Fit native grade controls against measured delivery and verified speech-code repairs."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from random import Random

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from compare_native_expression import read_clocks
from fit_graded_lexical_rehearsal import lexical_loss, recorded_example
from fit_graded_native_delivery import load_training_data, prepare, validate_case_splits
from fit_graded_order import GradeKnots, delivery_shift


GRADES = {"light": 0, "strong": 1}


def endpoint_values(axes, stock_word):
    pitch, harmonicity = (axes[key] for key in ("pitch_st", "harmonicity_db"))
    durations = (stock_word["ctc"]["end_s"] - stock_word["ctc"]["start_s"],
                 stock_word["whisper"][1] - stock_word["whisper"][0]) if stock_word is not None else ()
    timing = [axes[key] for key in ("ctc_duration_ms", "whisper_duration_ms")]
    rates = []
    if durations and min(durations) > 0 and all(cell["observed"] is not None for cell in timing):
        seconds = np.asarray(durations)
        for key in ("observed", "target"):
            change = np.asarray([cell[key] for cell in timing]) / 1000.
            rates.append(float(-np.log(np.clip((seconds + change) / seconds, .5, 2.)).mean()))
    else:
        rates = [None, None]
    return ([pitch["observed"], harmonicity["observed"], rates[0]],
            [pitch["target"], harmonicity["target"], rates[1]])


def measured_endpoint(sample, row, stock_spans):
    indexed = {word["index"]: word for word in row["words"]}
    result = np.full((2, len(sample.word_indices), 3), np.nan)
    for slot, index in enumerate(sample.word_indices):
        if index in indexed:
            result[:, slot] = endpoint_values(indexed[index]["axes"], stock_spans.get(index))
    support = np.isfinite(result).all(axis=0)
    if not support.any():
        return None
    tensor = sample.base.new_tensor(np.where(support, result, 0.))
    return tensor[0], tensor[1], torch.as_tensor(support, device=sample.base.device)


def load_emitted(entry, label_root, parent_pin, registration_pin, native_identity, cases):
    path = Path(entry["path"])
    directory = label_root / entry["cohort"]
    if path.resolve() != (directory / "emitted-word-endpoints.json").resolve():
        raise ValueError("An emitted endpoint points outside the registered fitting cohort")
    data = read_pinned(path, entry["sha256"])
    score = read_pinned(directory / "fitting-verdict.json", data["score_sha256"])
    capture = directory / "fitting"
    metadata = read_pinned(capture / "summary.json", score["capture_sha256"])
    source = read_pinned(capture / "source.json", data["capture_source_sha256"])
    native = {take["id"]: take for take in metadata["rows"]}
    if (data["grading_fit_sha256"] != parent_pin or source["grading_fit_sha256"] != parent_pin
            or data["registration_sha256"] != registration_pin or score["registration_sha256"] != registration_pin
            or source["script_registration_sha256"] != registration_pin or source["graded_split"] != "train"
            or score["split"] != "train" or len(data["rows"]) != entry["eligible_grades"]
            or data["clock_evidence_sha256"] != score["clock_evidence_sha256"]
            or data["clock_evidence_sha256"] != digest(directory / "fitting-clock/clock-evidence.sha256")
            or any(source[key] != native_identity[key] for key in ("voice_sha256", "audit_sha256", "upstream_commit"))):
        raise ValueError("Emitted grades must use the same training registration, voice, and starting checkpoint")
    ctc, whisper = read_clocks(directory / "fitting-clock", native)
    scored = {row["id"]: row for row in score["rows"]}
    identities = set()
    for row in data["rows"]:
        case = cases[row["id"]]
        arm = row["grade"]
        key = row["id"], arm
        if (arm not in GRADES or key in identities or row["style"] != case["style"]
                or row["text_sha256"] != case["text_sha256"]
                or row["original_score_sha256"] != data["score_sha256"]):
            raise ValueError("An emitted label changed its case, grade or score")
        identities.add(key)
        for name, grade in (("stock", "stock"), ("conditioned", arm)):
            take = row[name]
            observed = scored[case["id"]]["arms"][grade]
            clip = native[take["id"]]
            if (take["id"] != f'{case["id"]}-{grade}' or observed["edit_counts"] != [0, 0]
                    or clip["tagged_text"] != case["text"] or not clip["native_replay_exact"]
                    or not take["sha256"] == clip["waveform_sha256"] == observed["sha256"]
                    == ctc[take["id"]]["hash"] == whisper[take["id"]]["input_sha256"]):
                raise ValueError("Expected byte-matched and lexically retained fitting speech")
    return data["rows"], native, capture, ctc, whisper


def adjacent_grade_loss(estimate, anchor, other, grade, scale):
    """Fit positive adjacent steps on the same measured words and axes."""
    _, target, mask, _, _ = anchor
    other_estimate, other_anchor = other
    _, other_target, other_mask, _, _ = other_anchor
    shared = mask & other_mask
    if not shared.any():
        return None
    light, strong = (estimate, other_estimate) if grade == 0 else (other_estimate, estimate)
    direction = ((target if grade == 1 else other_target) / scale)[shared]
    size = direction.square().sum()
    if size <= 1e-6:
        return None
    light_step = ((light / scale)[shared] * direction).sum() / size
    strong_step = (((strong - light) / scale)[shared] * direction).sum() / size
    return (F.relu(.05 - light_step) + F.relu(.05 - strong_step)) / 2


@torch.no_grad()
def protected_optimizer_step(optimizer, parameters, guard_gradients):
    """Project the actual AdamW update onto the non-worsening guard half-space."""
    previous = [parameter.clone() for parameter in parameters]
    optimizer.step()
    changes = [parameter - old for parameter, old in zip(parameters, previous, strict=True)]
    directional = sum((change * guard).sum() for change, guard in zip(changes, guard_gradients, strict=True))
    norm_squared = sum(guard.square().sum() for guard in guard_gradients)
    correction = directional.clamp_min(0.) / norm_squared.clamp_min(1e-20)
    for parameter, guard in zip(parameters, guard_gradients, strict=True):
        parameter.sub_(correction * guard)
    return directional.item()


def fit(args):
    labels = read_pinned(args.labels, args.labels_sha256)
    hybrids = {}
    if args.component_targets is not None:
        targets = read_pinned(args.component_targets, args.component_targets_sha256)
        if targets["labels_sha256"] != args.labels_sha256:
            raise ValueError("The hybrid targets use a different set of emitted anchors")
        for row in targets["rows"]:
            key = row["cohort"], row["id"], row["grade"]
            if key in hybrids or row["arm"] not in ("stock_codes", "stock_residual") or row["edits"] != [0, 0]:
                raise ValueError("Require unique word-exact component targets")
            hybrids[key] = row
        if not hybrids:
            raise ValueError("The component manifest admits no fitting grades")
    parent = read_pinned(args.parent / "summary.json", labels["parent_fit_sha256"])
    weights = args.parent / "conditions.safetensors"
    if digest(weights) != parent["checkpoint_sha256"]:
        raise ValueError("The sealed starting weights changed")
    inherited = load_file(weights)["global_condition"]
    styles = parent["styles"]
    if inherited.ndim != 3 or inherited.shape[:2] != (len(styles), len(GRADES)) or not torch.isfinite(inherited).all():
        raise ValueError("Require finite parent light and strong conditions for every saved style")
    cohorts = {}
    all_cases = []
    identity = None
    for name, root, prefix in (("original", args.root, ""), ("additional", args.supplement, "additional_")):
        registration_pin = parent[f"{prefix}registration_sha256"]
        plan, source, inputs, _ = load_training_data(root, registration_pin, parent[f"{prefix}mels_sha256"])
        all_cases.extend(plan["rows"])
        if identity is None:
            identity = source
        elif any(identity[key] != source[key] for key in ("voice_sha256", "audit_sha256", "upstream_commit")):
            raise ValueError("The rehearsal must use one original voice and model")
        cohorts[name] = registration_pin, {row[1]["id"]: row for row in inputs if row[1]["split"] == "train"}
    validate_case_splits(all_cases)
    assets = {}
    for entry in labels["emitted_acoustic_sources"]:
        name = entry["cohort"]
        registration_pin, inputs = cohorts[name]
        assets[name] = load_emitted(entry, args.labels.parent, labels["parent_fit_sha256"], registration_pin,
                                    identity, {key: item[1] for key, item in inputs.items()})
    if assets.keys() != cohorts.keys() or len(labels["emitted_acoustic_sources"]) != len(cohorts):
        raise ValueError("Require every registered acoustic fitting cohort once")
    engine, core = load_audited_engine(args, identity)
    core.hift.f0_predictor.to(torch.float64)
    torch.manual_seed(identity["seed"])
    controls = GradeKnots(inherited.cuda(), bounds=(.035, .05))
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})

    repairs = []
    _, generated, capture, _, _ = assets["original"]
    original_cases = cohorts["original"][1]
    if (digest(capture / "summary.json") != labels["capture_summary_sha256"]
            or digest(capture / "source.json") != labels["capture_source_sha256"]):
        raise ValueError("Code repairs must use the same fitting capture as the component probe")
    for row in labels["code_repairs"]:
        case = original_cases[row["script"]][1]
        grade = GRADES[row["condition"]]
        take = generated[f'{row["script"]}-{row["condition"]}']
        donor = generated[f'{row["script"]}-{row["retained_condition"]}']
        stock = generated[f'{row["script"]}-stock']
        memory_path = capture / f'{stock["id"]}.safetensors'
        if (digest(memory_path) != stock["latent_sha256"] or case["style"] != row["style"]
                or take["tagged_text"] != case["text"] or donor["tagged_text"] != case["text"]
                or row["code_swap_edits"] != [0, 0]
                or (take["latent_sha256"], take["waveform_sha256"]) != (row["bad_latent_sha256"], row["bad_pcm_sha256"])
                or (donor["latent_sha256"], donor["waveform_sha256"])
                != (row["retained_latent_sha256"], row["retained_pcm_sha256"])):
            raise ValueError("A code-repair label changed its verified native frames, text or waveform")
        base = controls.initial[styles.index(case["style"]), grade]
        sample = recorded_example(engine, core, capture, take, stock, memory_path, base, case["style"], (grade, 1.),
                                  donor=donor, expected_code_changes=row["different_hard_codes"])
        repairs.append(("code", grade, sample, None))

    emitted = []
    hybrid_counts = Counter()
    prepared = {}
    for cohort, (endpoints, generated, capture, ctc, whisper) in assets.items():
        inputs = cohorts[cohort][1]
        for row in endpoints:
            identifier = row["id"]
            if identifier not in prepared:
                prepared[identifier] = prepare(inputs[identifier][0], engine, core, *inputs[identifier][1:],
                                               measure_onsets=True)
            sample = prepared[identifier]
            if sample is None:
                continue
            stock_id = row["stock"]["id"]
            stock_spans = supported_words(generated[stock_id]["tagged_text"], ctc[stock_id], whisper[stock_id])
            measured = measured_endpoint(sample, row, stock_spans)
            if measured is None:
                continue
            observed, target, mask = measured
            grade = GRADES[row["grade"]]
            base = controls.initial[styles.index(sample.style), grade]
            rehearsal = None
            if args.generated_guard_weight:
                stock = generated[stock_id]
                stock_path = capture / f"{stock_id}.safetensors"
                if digest(stock_path) != stock["latent_sha256"]:
                    raise ValueError("The emitted rehearsal uses different original text memory")
                directed = generated[row["conditioned"]["id"]]
                hybrid = hybrids.pop((cohort, identifier, row["grade"]), None)
                component = {}
                if hybrid is not None:
                    if (hybrid["style"] != sample.style or hybrid["directed_latent_sha256"] != directed["latent_sha256"]
                            or hybrid["stock_latent_sha256"] != stock["latent_sha256"]):
                        raise ValueError("Hybrid rehearsal changed the stock or directed native frames")
                    component = {
                        "donor": stock, "expected_code_changes": hybrid["native_code_changes"],
                        "component": "code" if hybrid["arm"] == "stock_codes" else "residual",
                    }
                    hybrid_counts[hybrid["arm"]] += 1
                rehearsal = recorded_example(
                    engine, core, capture, directed, stock, stock_path, base, sample.style, (grade, 1.),
                    **component,
                )
            with torch.no_grad():
                baseline_shift, _ = delivery_shift(engine, core, sample, base)
            emitted.append(("acoustic", grade, sample, (observed, target, mask, baseline_shift, rehearsal)))
            print(f"prepared {len(emitted)} {identifier} {row['grade']} cells={int(mask.sum())}", flush=True)
    if hybrids:
        raise ValueError(f"{len(hybrids)} registered hybrid grades did not reach the emitted training schedule")
    if not repairs or not emitted:
        raise ValueError("Require measured delivery anchors and verified generated-history repairs")

    schedule = emitted + repairs
    counts = Counter((lane, sample.style) for lane, _, sample, _ in schedule)
    parameters = tuple(controls.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=.004, foreach=False)
    paired = {(sample.identifier, grade): anchor for _, grade, sample, anchor in emitted}
    results = []
    total = 2 * len(schedule)
    for epoch in range(2):
        for lane, grade, sample, anchor in Random(identity["seed"] + epoch).sample(schedule, len(schedule)):
            optimizer.zero_grad(set_to_none=True)
            condition = controls(styles.index(sample.style), grade)
            generated_loss = None
            adjacent = None
            guard_gradients = None
            directional = None
            if lane == "acoustic":
                observed, target, mask, baseline_shift, rehearsal = anchor
                shift, protection = delivery_shift(engine, core, sample, condition, guard_onsets=True)
                scale = shift.new_tensor([3., 6., .4])
                estimate = observed + (shift - baseline_shift)
                error = F.smooth_l1_loss((estimate / scale)[mask], (target / scale)[mask])
                guard = protection
                loss = error + protection
                if rehearsal is not None:
                    generated_loss, _ = lexical_loss(engine, core, rehearsal, condition)
                    weighted_rehearsal = args.generated_guard_weight * generated_loss
                    guard = guard + weighted_rehearsal
                    loss = loss + weighted_rehearsal
                key = sample.identifier
                if args.guard_adjacent_steps:
                    mate = paired.get((key, 1 - grade))
                    if mate is not None:
                        with torch.no_grad():
                            mate_condition = controls(styles.index(sample.style), 1 - grade)
                            mate_shift, _ = delivery_shift(engine, core, sample, mate_condition)
                            mate_estimate = mate[0] + (mate_shift - mate[3])
                        adjacent = adjacent_grade_loss(estimate, anchor, (mate_estimate, mate), grade, scale)
                        if adjacent is not None:
                            loss = loss + .4 * adjacent
                    guard_gradients = torch.autograd.grad(guard, parameters, retain_graph=True)
            else:
                loss, error = lexical_loss(engine, core, sample, condition)
                key = sample.key
            if not torch.isfinite(loss):
                raise ValueError(f"Nonfinite {lane} loss for {key}")
            (loss / np.sqrt(counts[lane, sample.style])).backward()
            gradient = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            if guard_gradients is None:
                optimizer.step()
            else:
                directional = protected_optimizer_step(optimizer, parameters, guard_gradients)
            results.append({"lane": lane, "id": key, "grade": grade, "loss": float(loss.detach()),
                            "measured_loss": float(error.detach()), "gradient": float(gradient),
                            **({"adjacent_loss": adjacent.item()} if adjacent is not None else {}),
                            **({"guard_directional_before_projection": directional} if directional is not None else {}),
                            **({"generated_guard_loss": float(generated_loss.detach())}
                               if generated_loss is not None else {})})
            print(f"update {len(results)}/{total} {lane} {key} loss={float(loss.detach()):.6f}", flush=True)
    if any(not any(row["gradient"] > 0 for row in results if row["lane"] == lane) for lane in ("acoustic", "code")):
        raise ValueError("Both supervision lanes must reach the shared condition parameters")
    if args.guard_adjacent_steps and not any("adjacent_loss" in row for row in results):
        raise ValueError("The registered acoustic schedule has no common adjacent-grade targets")
    with torch.no_grad():
        trained = torch.stack([torch.stack([controls(index, grade) for grade in range(len(GRADES))])
                               for index in range(len(styles))]).cpu().contiguous()
    output = args.out / "conditions.safetensors"
    save_file({"global_condition": trained}, output)
    write_json(args.out / "summary.json", {
        "scope": "Verified fitting-only code repairs and measured emitted grade targets on the original Talker",
        "registration_sha256": parent["registration_sha256"],
        "additional_registration_sha256": parent["additional_registration_sha256"],
        "mels_sha256": parent["mels_sha256"], "additional_mels_sha256": parent["additional_mels_sha256"],
        "labels_sha256": args.labels_sha256, "parent_fit_sha256": labels["parent_fit_sha256"],
        "styles": styles, "grades": list(GRADES), "checkpoint_sha256": digest(output),
        "code_repairs": len(repairs), "emitted_grades": len(emitted),
        "generated_guard_weight": args.generated_guard_weight,
        **({"guard_adjacent_steps": True,
            "adjacent_updates": sum("adjacent_loss" in row for row in results),
            "guard_projected_updates": sum(row.get("guard_directional_before_projection", 0.) > 0 for row in results)}
           if args.guard_adjacent_steps else {}),
        "generated_rehearsals": sum(item[3][4] is not None for item in emitted),
        **({"component_targets_sha256": args.component_targets_sha256, "component_rehearsals": dict(hybrid_counts)}
           if args.component_targets is not None else {}),
        "emitted_cells": sum(int(item[3][2].sum()) for item in emitted), "updates": results,
        "peak_mib": torch.cuda.max_memory_reserved() / 1024**2,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "supplement", "parent", "labels", "audit", "model", "upstream", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("labels-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", required=True, type=int)
    parser.add_argument("--generated-guard-weight", type=float, default=0.)
    parser.add_argument("--guard-adjacent-steps", action="store_true")
    parser.add_argument("--component-targets", type=Path)
    parser.add_argument("--component-targets-sha256")
    args = parser.parse_args()
    if not np.isfinite(args.generated_guard_weight) or args.generated_guard_weight < 0.:
        parser.error("--generated-guard-weight must be finite and nonnegative")
    if args.guard_adjacent_steps and not args.generated_guard_weight:
        parser.error("Protected adjacent grades require measured generated-speech rehearsal")
    if bool(args.component_targets) != bool(args.component_targets_sha256) or (
            args.component_targets and not args.generated_guard_weight):
        parser.error("Component targets need a digest and a positive --generated-guard-weight")
    fit(args)
