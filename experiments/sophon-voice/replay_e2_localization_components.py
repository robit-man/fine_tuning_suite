"""Swap initialized and fitted E2 components on native optimizer speech."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median

import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from fit_e2_packet_residual import load_residual, phase_features
from fit_e2_packet_waveform import records
from fit_e2_phase_phone_preservation import fitting_corpus, load_phase_phone_fit, phase_teachers, reference_example, seed_examples
from fit_paired_whisper_mel import verified_file
from native_e2_localization import LocalizedResidual, load_localized
from native_emitted_join_loss import emitted_joins
from native_hift_replay import pcm16_bytes
from native_hift_source import prepare_native_source, render_native_source
from replay_e2_packet_residual import replay_packetwise
from score_e2_packet_lookahead import SAMPLE_RATE, compare_fixed_joins, cue_bounds, fixed_join_measures, measures
from training_suite.training.sophon_voice.latent_targets import _wav


def component_models(args):
    fit = read_pinned(args.fit / "fit.json", args.fit_sha256)
    inputs = {"target_sha256": args.target_sha256, "origin_sha256": args.origin_sha256,
              "policy_sha256": args.policy_sha256, "phase_plan_sha256": args.phase_plan_sha256,
              "fitting_inventory_sha256": args.fitting_inventory_sha256, "seed_summary_sha256": args.seed_summary_sha256}
    if any(fit[key] != value for key, value in inputs.items()):
        raise ValueError("The crossed components must share the fitted source speech and initial correction")
    localization = fit["localization"]
    if localization["seed_summary_sha256"] != args.support_summary_sha256:
        raise ValueError("Use the detector checkpoint from the start of the fit")
    support = read_pinned(args.support_summary, args.support_summary_sha256)
    seed = read_pinned(args.seed_summary, args.seed_summary_sha256)
    initialized_correction = load_residual(verified_file(args.seed_summary.parent, "balanced-seed.safetensors",
                                                         seed["summary"]["seed_sha256"]))
    initialized_detector = verified_file(args.support_summary.parent, "phase-support.safetensors", support["weights_sha256"])
    initial = load_localized(initialized_correction, initialized_detector, support["context_frames"])
    fitted = load_phase_phone_fit(args.fit, fit)
    if initial.support_context != fitted.support_context:
        raise ValueError("The two detectors must use the same feature history")
    frames = initial.support_context
    return {"initial-initial": initial, "initial-fitted": LocalizedResidual(initial.correction, fitted.readout, frames).eval(),
            "fitted-initial": LocalizedResidual(fitted.correction, initial.readout, frames).eval(), "fitted-fitted": fitted}


def detector_counts(model, mel, teacher):
    score = model.support_logits(phase_features(mel))[0].sigmoid()
    selected = score >= .90
    return {"teacher_frames": int(teacher.learn.sum()), "protected_frames": int(teacher.preserve.sum()),
            "selected_frames": int(selected.sum()), "selected_teacher_frames": int((selected & teacher.learn).sum()),
            "selected_protected_frames": int((selected & teacher.preserve).sum())}


def summarize(rows, names):
    supported = [row for row in rows if row["stock_measures"].get("cue_packet_db") is not None and row["teacher_frames"]]
    if not supported:
        raise ValueError("Require original teacher cues with at least two E2 packets")
    arm_summary = {}
    for name in names:
        all_takes = [row["arms"][name] for row in rows]
        cues = [row["arms"][name] for row in supported]
        arm_summary[name] = {
            "median_cue_delta_db": median(take["cue_delta_db"] for take in cues),
            "median_eligible_join_peak_delta_db": median(take["peak_delta_db"] for take in cues),
            "median_eligible_join_prominence_delta_db": median(take["prominence_delta_db"] for take in cues),
            "median_all_join_peak_delta_db": median(take["peak_delta_db"] for take in all_takes),
            "median_all_join_prominence_delta_db": median(take["prominence_delta_db"] for take in all_takes),
            "added_step_outliers": sum(take["added_step_outliers"] for take in all_takes),
            "join_step_opportunities": sum(take["supported_steps"] for take in all_takes),
        }
    comparisons = {}
    for name, initial, changed in (
        ("detector_with_initial_correction", "initial-initial", "initial-fitted"),
        ("detector_with_fitted_correction", "fitted-initial", "fitted-fitted"),
        ("correction_with_initial_detector", "initial-initial", "fitted-initial"),
        ("correction_with_fitted_detector", "initial-fitted", "fitted-fitted"),
    ):
        comparisons[name] = {
            "median_paired_cue_change_db": median(row["arms"][changed]["cue_delta_db"] - row["arms"][initial]["cue_delta_db"]
                                                  for row in supported),
            "median_paired_join_peak_change_db": median(row["arms"][changed]["peak_delta_db"] - row["arms"][initial]["peak_delta_db"]
                                                        for row in rows),
        }
    return {"clips": len(rows), "measured_teacher_cues": len(supported), "arms": arm_summary, "paired_changes": comparisons,
            "detectors": {label: {key: sum(row["detectors"][label][key] for row in rows)
                                  for key in rows[0]["detectors"][label]} for label in rows[0]["detectors"]}}


@torch.no_grad()
def run(args):
    policy = read_pinned(args.policy, args.policy_sha256)
    original, target = records(args.root, args.target_sha256, ("optimize",))
    identity = read_pinned(args.root / "render/source.json", target["source_sha256"])
    corpus = fitting_corpus(args, original, identity)
    paired = read_pinned(args.origin / "context/summary.json", args.origin_sha256)
    teachers = phase_teachers(args, corpus, seed_examples(args.root, args.origin, paired, original, policy), policy)
    models = component_models(args)
    engine, core = load_audited_engine(args, identity)
    core.hift.eval().requires_grad_(False)
    prepare_native_source(core.hift)
    args.out.mkdir(mode=0o700)
    context = args.out / "context"
    context.mkdir()
    write_json(args.out / "ready.json", {"gpu": args.gpu, "clips": len(corpus)})
    rows = []
    for index, (root, row, item, anchors) in enumerate(corpus, 1):
        key = row["id"]
        teacher = teachers[root, key]
        example = reference_example(engine, core.hift, row, item, anchors, root, policy)
        mel = example.mel.cpu()
        if not torch.equal(mel[0], teacher.mel):
            raise ValueError("The component comparison must use the same original mel as the phase teacher")
        prefix = f"{index:03d}-{key}"
        stock_path = context / f"{prefix}-stock.wav"
        stock_path.hardlink_to(root / "render" / f"{key}.wav")
        geometry = {"samples": len(example.stock), "vocoder_joins": emitted_joins(example.windows, len(example.stock))}
        stock = {"file": stock_path.name, "waveform_sha256": row["waveform_sha256"], **geometry}
        window = cue_bounds(item, anchors, len(example.stock) / SAMPLE_RATE)
        stock_measures = measures(args.out, stock, window)
        stock_joins = fixed_join_measures(args.out, stock)
        arms = {}
        for name, model in models.items():
            corrected = replay_packetwise(model, mel, 1.).to(engine.dev)
            pcm = pcm16_bytes(render_native_source(core.hift, corrected, example.windows))
            if len(pcm) != 2 * len(example.stock):
                raise ValueError("Keep all component swaps on the original PCM sample clock")
            path = context / f"{prefix}-{name}.wav"
            _wav(path, pcm)
            take = {"file": path.name, "waveform_sha256": digest(path), **geometry}
            measured = measures(args.out, take, window)
            arms[name] = {**take, **compare_fixed_joins(stock_joins, fixed_join_measures(args.out, take)),
                          "cue_delta_db": (measured["cue_packet_db"] - stock_measures["cue_packet_db"]
                                           if stock_measures.get("cue_packet_db") is not None else None)}
        detectors = {name: detector_counts(models[arm], mel, teacher)
                     for name, arm in (("initial", "initial-initial"), ("fitted", "fitted-fitted"))}
        rows.append({"id": key, "source": str(root), "cue": item["cue"], "teacher_frames": int(teacher.learn.sum()),
                     "stock": stock, "stock_measures": stock_measures, "detectors": detectors, "arms": arms})
        print(f"complete {index}/{len(corpus)} {key}", flush=True)
    write_json(args.out / "summary.json", {"scope": "Four full-gain component combinations on verified native fitting PCM",
               "fit_sha256": args.fit_sha256, "fitting_inventory_sha256": args.fitting_inventory_sha256,
               "phase_plan_sha256": args.phase_plan_sha256, "seed_summary_sha256": args.seed_summary_sha256,
               "support_summary_sha256": args.support_summary_sha256, "summary": summarize(rows, models), "rows": rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "origin", "model", "audit", "upstream", "policy", "fitting-inventory", "phase-plan", "out", "fit",
                 "seed-summary", "support-summary"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("gpu", "target-sha256", "origin-sha256", "policy-sha256", "fitting-inventory-sha256", "phase-plan-sha256",
                 "fit-sha256", "seed-summary-sha256", "support-summary-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    run(parser.parse_args())
