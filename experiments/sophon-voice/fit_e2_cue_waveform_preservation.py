"""Fit the native laughter correction against broadband speech and paired packet phase."""

from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
from random import Random
from types import SimpleNamespace

import torch
from safetensors.torch import save_file
from torch.utils.checkpoint import checkpoint

from audit_e2_voiced_laugh_targets import load_optimizer, trial_masks
from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from fit_e2_native_waveform_projection import onset_error, optimizer_epoch, prepare_onset_guard, word_error
from fit_e2_packet_residual import BANDS, apply_residual, load_residual
from fit_e2_packet_waveform import band_levels, waveform_objective
from fit_paired_whisper_mel import verified_file
from fit_e2_phase_phone_preservation import (
    PhaseTargets, load_phase_phone_fit, loss_inputs, phase_retention_cost, phone_cost,
)
from fit_e2_voiced_laugh_support import native_cue_column, verify_target_receipts
from native_emitted_join_loss import emitted_join_cost
from native_hift_replay import render_with_excitation
from native_hift_source import prepare_native_source
from native_phone_supervision import confident_phone_cost, phone_teacher, phone_timing_cost, posterior
from replay_e2_native_cue_readouts import (
    REFINEMENT, REHEARSED_REFINEMENT, TRAINED_REFINEMENT, apply_cue_refinement, cue_mix, load_readouts,
    readout_scores, replay_cohort,
)
from replay_e2_packet_residual import replay_packetwise


def word_transient_guard(audio, anchors, cue):
    guard = prepare_onset_guard(audio, anchors)
    if guard is None:
        return None
    # The broadband envelope uses a centered 20 ms STFT at 5 ms steps. Preserve
    # both word attacks and interiors where the causal correction can change the PCM.
    time = torch.arange(guard.frames.numel(), device=audio.device) / 200
    for word in anchors.values():
        guard.frames |= (time >= word["start_s"]) & (time <= word["end_s"])
    index = (torch.arange(guard.frames.numel(), device=audio.device) // 4).clamp_max(len(cue) - 1)
    guard.frames &= cue_mix(cue)[index] > 0
    return guard if guard.frames.any() else None


def pulse_level(audio, example):
    left, right = example.cue_range
    bands = band_levels(audio, example.response)[0, left:right]
    return 2 * torch.linalg.vector_norm(example.projector @ bands)


def training_inputs(engine, core, phones, training, teachers, admitted, cue_rows, current, detector, context, policy,
                    warm=None):
    groups = loss_inputs(engine, core.hift, phones, training, teachers, {**policy, "min_cue_types": 1})
    keys = {(str(source), row["id"]): (row, item, anchors) for source, row, item, anchors in training}
    for take in (take for group in groups.values() for take in group):
        example = take.example
        key = example.evidence["source"], example.evidence["id"]
        row, item, anchors = keys[key]
        teacher = teachers[Path(key[0]), key[1]]
        extra = torch.zeros_like(teacher.learn)
        if key in admitted:
            proof = admitted[key]
            *_, expanded = trial_masks(teacher, item, anchors, policy, proof["edge_seconds"])
            if int((expanded & ~teacher.learn).sum()) != proof["new_target_frames"]:
                raise ValueError("The signed training targets must match the independent native admission")
            if proof["admitted"]:
                extra = expanded & ~teacher.learn
        cue = native_cue_column(cue_rows[key], row, example.mel.shape[-1])
        with torch.no_grad():
            baseline = replay_packetwise(current, teacher.mel[None], 1.).to(engine.dev)
            score = readout_scores(detector, teacher.mel[None], cue, context).to(engine.dev)
            cue = cue.to(engine.dev)
            guard_cue = torch.ones_like(cue) if warm is not None else cue
            active = cue_mix(cue) > 0 if warm is None else torch.ones_like(teacher.learn, device=engine.dev)
            extra = extra.to(engine.dev) & active
            learn = (teacher.learn.to(engine.dev) & active) | extra
            preserve = ~learn & active
            weights = torch.where(teacher.preserve.to(engine.dev), policy["seed_word_weight"], policy["outside_weight"])
            take.phase = PhaseTargets(teacher.residual.to(engine.dev), learn, preserve, weights * preserve)
            guard = word_transient_guard(example.stock, anchors, guard_cue)
            retained = None
            if warm is not None and example.projector is not None:
                raw = replay_packetwise(warm, teacher.mel[None], 1.)[:, :BANDS].to(engine.dev) - example.mel[:, :BANDS]
                seed = apply_cue_refinement(example.mel, baseline, raw, score, cue)
                retained = pulse_level(render_with_excitation(core.hift, seed, example.windows), example)
        example.evidence.update(learned_phase_frames=int(learn.sum()), interior_phase_frames=int(extra.sum()),
                                protected_broadband_frames=int(guard.frames.sum()) if guard is not None else 0,
                                retained_pulse_db=float(retained) if retained is not None else None)
        yield take, (baseline, score, cue, guard, retained)


def fit(args, engine, core, phones, specialist, prepared, policy, control=None):
    random = Random(policy["seed"])
    parameters = tuple(parameter for model in (specialist, control) if model is not None
                       for parameter in model.parameters() if parameter.requires_grad)
    optimizer = torch.optim.AdamW(parameters, lr=policy["wave_lr"])
    rows = [take.example.evidence for take, _ in prepared]
    groups = {}
    for take, sources in prepared:
        groups.setdefault(take.example.evidence["cue"], []).append((take, sources))
    write_json(args.out / "training-evidence.json", {"rows": rows})
    total = len(prepared) * policy["wave_epochs"]
    step = 0
    proof = None
    for _ in range(policy["wave_epochs"]):
        for take, (baseline, score, cue, guard, retained) in optimizer_epoch(groups, random):
            example = take.example
            if control is not None:
                baseline = apply_residual(control, example.mel, 1.)
            features = baseline
            if cue.any():
                raw = apply_residual(specialist, example.mel, 1.)[:, :BANDS] - example.mel[:, :BANDS]
                features = apply_cue_refinement(example.mel, baseline, raw, score, cue)
            pcm = render_with_excitation(core.hift, features, example.windows, recompute=True)
            waveform, error, pulse = waveform_objective(pcm, example, policy)
            phones_out = checkpoint(lambda audio: posterior(phones, audio), pcm, use_reentrant=False)
            phonetic = sum(phone_cost(phones_out, take.phones, take.timed, policy["phone_tail_fraction"]))
            phase = phase_retention_cost(features[0, :BANDS] - example.mel[0, :BANDS], take.phase)
            onset = onset_error(pcm, guard) if guard is not None else pcm.sum() * 0.
            if proof is None and guard is not None and float(onset.detach()) > 0.:
                gradients = torch.autograd.grad(onset, parameters, retain_graph=True, allow_unused=True)
                norm = sum(float(gradient.detach().square().sum()) for gradient in gradients if gradient is not None) ** .5
                if not 0. < norm < float("inf"):
                    raise ValueError("Broadband word preservation must reach the cue correction through native PCM")
                proof = args.out / "broadband-gradient.json"
                write_json(proof, {"id": example.evidence["id"], "gradient_norm": norm,
                                   "aligned_frames": int(guard.frames.sum()), "update": step + 1})
                del gradients
            loss = (waveform + policy["phone_weight"] * phonetic + policy["phase_retention_weight"] * phase
                    + args.broadband_weight * onset
                    + policy["word_weight_loss"] * word_error(pcm, example.stock, take.intervals, policy["worst_words"])
                    + policy["emitted_join_weight"] * emitted_join_cost(pcm, take.joins))
            if take.timing is not None:
                loss += policy["phone_timing_weight"] * phone_timing_cost(phones_out, take.timing)
            if control is not None:
                loss += confident_phone_cost(phones_out, take.phones, take.timed, phones.config.pad_token_id)
            if retained is not None:
                loss += (pulse_level(pcm, example) - retained).clamp_min(0.) / 10.
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step()
            step += 1
            print(f"update {step}/{total} {example.evidence['id']} loss {float(loss.detach()):.5f} "
                  f"broadband {float(onset.detach()):.5f} phase {float(phase.detach()):.5f} "
                  f"pcm {float(error):.5f} pulse_delta_db {float(pulse) - example.reference_pulse if pulse is not None else None} "
                  f"peak_reserved_mib {torch.cuda.max_memory_reserved() // 1048576}", flush=True)
    if proof is None:
        raise ValueError("No native broadband gradient was verified")
    return proof, step


def run(args):
    torch.set_num_threads(2)
    policy, fixed_fit, identity, corpus, teachers = load_optimizer(args)
    admitted = verify_target_receipts(args)
    detector = read_pinned(args.detectors, args.detectors_sha256)
    for field in ("policy_sha256", "phase_plan_sha256", "fitting_inventory_sha256", "native_cue_state_sha256"):
        if detector[field] != getattr(args, field):
            raise ValueError("Use the same pinned cue state, phase plan and optimizer receipts")
    native = read_pinned(args.native_cue_state, args.native_cue_state_sha256)
    cue_rows = {(row["source"], row["id"]): row for row in native["rows"]}
    if len(cue_rows) != len(native["rows"]) or cue_rows.keys() != {(str(path), row["id"]) for path, row, _, _ in corpus}:
        raise ValueError("Cue state must cover the exact frozen corpus")
    excluded = args.validation_archive.resolve()
    training = [row for row in corpus if row[0] != excluded
                and (args.rehearsal_fit is not None or row[2]["cue"] == "laugh on words")]
    validation = [row for row in corpus if row[0] == excluded]
    upstream_training = read_pinned(args.parent_fitting_inventory, fixed_fit["fitting_inventory_sha256"])
    if (not training or not validation or excluded in {Path(source["root"]).resolve() for source in upstream_training["sources"]}
            or set(admitted) != {(str(path), row["id"]) for path, row, item, _ in corpus if item["cue"] == "laugh on words"}):
        raise ValueError("Require verified phrase targets and an archive excluded from the original residual and new fit")
    folds = load_readouts(args, detector, corpus)
    current = load_phase_phone_fit(args.fit, fixed_fit).eval().requires_grad_(False)
    warm = control = None
    if args.rehearsal_fit is not None:
        seed = read_pinned(args.rehearsal_fit, args.rehearsal_fit_sha256)
        expected = {"base_fit_sha256": args.fit_sha256, "cue_models_sha256": args.detectors_sha256,
                    "validation_source": str(excluded), "fitting_inventory_sha256": args.fitting_inventory_sha256,
                    "phase_plan_sha256": args.phase_plan_sha256, "native_cue_state_sha256": args.native_cue_state_sha256,
                    "phones_sha256": fixed_fit["phones_sha256"], "policy_sha256": args.policy_sha256}
        if any(seed[key] != value for key, value in expected.items()) or seed.get("rehearsal_fit_sha256"):
            raise ValueError("Rehearse from the pinned broadband cue fit with the same omitted archive")
        path = verified_file(args.rehearsal_fit.parent, "cue-waveform.safetensors", seed["weights_sha256"])
        warm = load_residual(path).eval().requires_grad_(False)
        control = deepcopy(current)
        control.correction.train().requires_grad_(True)
    specialist = deepcopy(warm if warm is not None else current.correction).train().requires_grad_(True)
    engine, core = load_audited_engine(args, identity)
    core.hift.eval().requires_grad_(False)
    prepare_native_source(core.hift)
    phones = phone_teacher(args.phones, read_pinned(args.phones, fixed_fit["phones_sha256"])).to(engine.dev)
    specialist.to(engine.dev)
    if control is not None:
        control.to(engine.dev)
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    inputs = list(training_inputs(engine, core, phones, training, teachers, admitted, cue_rows, current,
                                 folds[excluded]["native_cue_state"], detector["context_frames"], policy, warm))
    proof, updates = fit(args, engine, core, phones, specialist, inputs, policy, control)
    path = args.out / "cue-waveform.safetensors"
    specialist = specialist.eval().cpu()
    save_file(specialist.state_dict(), path)
    control_sha256 = None
    if control is not None:
        control = control.eval().cpu()
        control_path = args.out / "rehearsed-base.safetensors"
        save_file(control.correction.state_dict(), control_path)
        control_sha256 = digest(control_path)
    report = args.out / "fit.json"
    write_json(report, {"scope": "Native waveform training for the specialist inside compiled laughter spans",
                        "training_sources": sorted({str(row[0]) for row in training}), "training_clips": len(training),
                        "validation_source": str(excluded), "validation_clips": len(validation), "updates": updates,
                        "base_fit_sha256": args.fit_sha256, "cue_models_sha256": args.detectors_sha256,
                        "fitting_inventory_sha256": args.fitting_inventory_sha256, "phase_plan_sha256": args.phase_plan_sha256,
                        "native_cue_state_sha256": args.native_cue_state_sha256, "phones_sha256": fixed_fit["phones_sha256"],
                        "policy_sha256": args.policy_sha256, "broadband_weight": args.broadband_weight,
                        "rehearsal_fit_sha256": args.rehearsal_fit_sha256, "rehearsed_base_sha256": control_sha256,
                        "training_sha256": digest(args.out / "training-evidence.json"),
                        "gradient_sha256": digest(proof), "weights_sha256": digest(path)})
    del phones, inputs
    validation_args = SimpleNamespace(**{**vars(args), "out": args.out / "validation", "specialist_fit_sha256": digest(report)})
    if warm is None:
        replay_cohort(validation_args, engine, core, validation, teachers, cue_rows, folds, current, detector,
                      ("current_fit", REFINEMENT, TRAINED_REFINEMENT), specialist)
    else:
        replay_cohort(validation_args, engine, core, validation, teachers, cue_rows, folds, current, detector,
                      ("current_fit", TRAINED_REFINEMENT, REHEARSED_REFINEMENT), warm, (control, specialist))


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("root", "origin", "policy", "fitting-inventory", "phase-plan", "fit", "parent-fitting-inventory",
                 "parent-phase-plan", "mel-audit", "native-render", "word-score", "additional-evidence",
                 "native-cue-state", "detectors", "validation-archive", "phones", "audit", "upstream", "model", "out"):
        cli.add_argument("--" + name, type=Path, required=True)
    for name in ("target", "origin", "policy", "fitting-inventory", "phase-plan", "fit", "mel-audit", "native-render",
                 "word-score", "additional-evidence", "native-cue-state", "detectors"):
        cli.add_argument("--" + name + "-sha256", required=True)
    cli.add_argument("--memory-mib", type=int, required=True)
    cli.add_argument("--gpu", required=True)
    cli.add_argument("--broadband-weight", type=float, default=2.)
    cli.add_argument("--rehearsal-fit", type=Path)
    cli.add_argument("--rehearsal-fit-sha256")
    args = cli.parse_args()
    if not 0. < args.broadband_weight < float("inf"):
        cli.error("Use a finite positive weight for broadband word preservation")
    if bool(args.rehearsal_fit) != bool(args.rehearsal_fit_sha256):
        cli.error("Provide the rehearsal initializer and its pinned SHA-256 together")
    run(args)
