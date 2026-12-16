"""Test whether causal phase support transfers into voiced laughter across archives."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

from safetensors.torch import save_file
import torch

from audit_e2_voiced_laugh_targets import load_optimizer, trial_masks
from audit_opening_breath import digest, read_pinned, write_json
from fit_e2_packet_residual import phase_features
from fit_e2_phase_support_readout import fit, join, summarize
from native_e2_localization import PACKET_FRAMES, support_features


def corpus_windows(corpus, teachers, context, policy, audited, *, feature_mode="mel", cue_rows=None):
    groups = defaultdict(list)
    for archive, row, item, anchors in corpus:
        key = row["id"]
        teacher = teachers[archive, key]
        new_frames = torch.zeros_like(teacher.learn)
        if item["cue"] == "laugh on words":
            proof = audited[str(archive), key]
            *_, expanded = trial_masks(teacher, item, anchors, policy, proof["edge_seconds"])
            proposed = expanded & ~teacher.learn
            if int(proposed.sum()) != proof["new_target_frames"]:
                raise ValueError("Use the same word-interior phase targets verified in native PCM")
            if proof["admitted"]:
                new_frames = proposed
        legal = support_features(phase_features(teacher.mel[None]), context, feature_mode)[0]
        if cue_rows is not None:
            cue = native_cue_column(cue_rows[str(archive), key], row, len(legal))
            legal = torch.cat((legal, cue), dim=1)
        position = torch.arange(len(teacher.learn)) % 16
        groups[archive].append((legal, teacher.learn, teacher.preserve, position, new_frames))
    return {source: join(items) for source, items in groups.items()}


def native_cue_column(evidence, row, frames):
    if (evidence["waveform_sha256"] != row["waveform_sha256"] or evidence["mel_frames"] != frames):
        raise ValueError("The native cue feature must use the original E2 waveform clock")
    cue = torch.zeros(frames, 1)
    previous_end = 0
    for start, end in evidence["native_span_frames"]:
        if not previous_end <= start < end <= frames:
            raise ValueError("Native cue spans must be ordered and fit the waveform clock")
        cue[start:end] = 1.
        previous_end = end
    return cue


def train(data, seed, steps, priority=None, *, cue_protection_priority=1.):
    windows, legacy, protected, position, additional = data
    if priority is None:
        return fit((windows, legacy, protected, position), seed, steps)[0]
    labels = legacy | additional
    weights = torch.where(additional, priority, 1.)
    if cue_protection_priority > 1.:
        # A compiled cue can overlap protected speech. Rehearse those hard negatives explicitly.
        weights[protected & ~labels & (windows[:, -1] == 1.)] = cue_protection_priority
    return fit((windows, labels, protected & ~additional, position), seed, steps, example_priority=weights)[0]


@torch.no_grad()
def evaluate(model, data):
    windows, legacy, protected, _, additional = data
    scores = model(windows).sigmoid()
    # Exclude the added targets when comparing retention of the original positives.
    current = ~additional
    saved = summarize(scores[current], legacy[current], protected[current])
    additional_scores = scores[additional]
    if not len(additional_scores):
        raise ValueError("Every removed archive must contain verified word-interior targets")
    interior_trial = additional | protected
    interior = summarize(scores[interior_trial], additional[interior_trial], (protected & current)[interior_trial])
    return {"legacy_support_average_precision": saved["average_precision"],
            "interior_vs_protected_average_precision": interior["average_precision"],
            "interior_score_median": float(additional_scores.median()),
            "interior_at_least_half": int((additional_scores >= .5).sum()),
            "interior_at_least_nine_tenths": int((additional_scores >= .90).sum()),
            "protected_at_least_half": int(((scores >= .5) & protected & current).sum()),
            "protected_at_least_nine_tenths": int(((scores >= .90) & protected & current).sum()),
            "outside_targets": int((protected & current).sum())}


def verify_target_receipts(args):
    sections = [{name: getattr(args, name) for name in (
        "mel_audit", "mel_audit_sha256", "native_render", "native_render_sha256", "word_score", "word_score_sha256")}]
    use_native_admission = args.additional_evidence is not None
    if use_native_admission:
        evidence = read_pinned(args.additional_evidence, args.additional_evidence_sha256)
        sections.extend(evidence["sections"])
    evaluated = {}
    for section in sections:
        audit = read_pinned(Path(section["mel_audit"]), section["mel_audit_sha256"])
        native = read_pinned(Path(section["native_render"]), section["native_render_sha256"])
        words = read_pinned(Path(section["word_score"]), section["word_score_sha256"])
        if (audit["fit_sha256"] != args.fit_sha256 or native["fit_sha256"] != args.fit_sha256
                or native["mel_audit_sha256"] != section["mel_audit_sha256"]
                or words["render_sha256"] != section["native_render_sha256"]):
            raise ValueError("Native word evidence must describe the pinned phase targets and original correction")
        clips = {(clip["archive"], clip["archive_id"]): clip for clip in native["clips"]}
        checks = {case["id"]: case["arms"]["interior-target"] for case in words["cases"]}
        keys = {(row["archive"], row["id"]) for row in audit["rows"]}
        if keys != clips.keys() or checks.keys() != {clip["id"] for clip in clips.values()} or evaluated.keys() & keys:
            raise ValueError("Verify exactly one complete native and word comparison for each optimizer case")
        if not use_native_admission and any(words["arms"]["interior-target"].values()):
            raise ValueError("Use the pinned word-interior targets that preserved both native word clocks")
        for row in audit["rows"]:
            key = row["archive"], row["id"]
            clip = clips[key]
            branch = clip["arms"]["interior-target"]
            legacy = clip["arms"]["legacy-target"]
            misses = checks[clip["id"]]
            if row["new_target_frames"] != clip["new_target_frames"]:
                raise ValueError("Target support counts must match across the causal and native replays")
            # The pooled detector uses only interiors whose measured waveform helped and kept the original words.
            improved_cue = (branch["cue_delta_db"] is not None and legacy["cue_delta_db"] is not None
                            and branch["cue_delta_db"] < min(0., legacy["cue_delta_db"]))
            clean = not (misses["added_word_checks"] or misses["lost_timed_words"] or branch["added_step_outliers"])
            admitted = row["new_target_frames"] > 0 and (not use_native_admission or (improved_cue and clean))
            evaluated[key] = {"source": key[0], "id": key[1], "new_target_frames": row["new_target_frames"],
                              "edge_seconds": audit["edge_seconds"], "admitted": admitted,
                              "pulse_better_than_legacy": improved_cue, "word_and_step_checks_preserved": clean}
    return evaluated


def fit_native_cue(args, corpus, teachers, policy, audited):
    evidence = read_pinned(args.native_cue_state, args.native_cue_state_sha256)
    for key in ("fitting_inventory_sha256", "phase_plan_sha256", "additional_evidence_sha256"):
        if evidence[key] != getattr(args, key):
            raise ValueError("Native cue features must use the same pinned optimizer and admission evidence")
    rows = {(row["source"], row["id"]): row for row in evidence["rows"]}
    if len(rows) != len(evidence["rows"]) or rows.keys() != {(str(archive), row["id"]) for archive, row, _, _ in corpus}:
        raise ValueError("Native cue features must cover the exact optimizer inventory")
    context = 2 * PACKET_FRAMES
    sources = corpus_windows(corpus, teachers, context, policy, audited, feature_mode="packet-history", cue_rows=rows)

    def neutralize_cue(data):
        features, *labels = data
        features = features.clone()
        features[:, -1] = 0.
        return features, *labels

    folds = []
    for source, validation in sources.items():
        training = join([data for archive, data in sources.items() if source != archive])
        control = train(neutralize_cue(training), policy["seed"], args.steps, args.interior_priority)
        candidate = train(training, policy["seed"], args.steps, args.interior_priority)
        protected = train(training, policy["seed"], args.steps, args.interior_priority,
                          cue_protection_priority=args.cue_protection_priority)
        fold_dir = args.out / "folds" / f"{len(folds) + 1:02d}"
        fold_dir.mkdir(parents=True, exist_ok=False)
        fold = {"source": str(source), "interior_frames": int(validation[-1].sum()), "weights": {}}
        for key, model, data in (("packet_history_control", control, neutralize_cue(validation)),
                                 ("native_cue_state", candidate, validation),
                                 ("protected_native_cue_state", protected, validation)):
            path = fold_dir / f"{key}.safetensors"
            save_file(model.state_dict(), path)
            fold[key] = evaluate(model, data)
            fold["weights"][key] = {"file": str(path.relative_to(args.out)), "sha256": digest(path)}
        folds.append(fold)
        print(f"completed fold {len(folds)}/{len(sources)} {source.name}", flush=True)
    all_data = join(list(sources.values()))
    for arm, data, protection in (("packet-history-control", neutralize_cue(all_data), 1.),
                                  ("native-cue-state", all_data, 1.),
                                  ("protected-native-cue-state", all_data, args.cue_protection_priority)):
        pooled = train(data, policy["seed"], args.steps, args.interior_priority, cue_protection_priority=protection)
        save_file(pooled.state_dict(), args.out / f"{arm}.safetensors")
    write_json(args.out / "summary.json", {
        "scope": "Optimizer-only archive-disjoint comparison of packet history with and without native cue state",
        "native_cue_state_sha256": args.native_cue_state_sha256, "fitting_inventory_sha256": args.fitting_inventory_sha256,
        "phase_plan_sha256": args.phase_plan_sha256, "policy_sha256": args.policy_sha256,
        "steps_per_fold": args.steps, "interior_priority": args.interior_priority, "context_frames": context,
        "cue_protection_priority": args.cue_protection_priority,
        "native_feature": "compiled_laughter_span_at_emitted_cursor", "folds": folds,
        "weights_sha256": {path.stem: digest(path) for path in sorted(args.out.glob("*.safetensors"))}})


def run(args):
    torch.set_num_threads(2)
    policy, parent, _, corpus, teachers = load_optimizer(args)
    audited = verify_target_receipts(args)
    if audited.keys() != {(str(archive), row["id"]) for archive, row, item, _ in corpus if item["cue"] == "laugh on words"}:
        raise ValueError("Verify native word-interior targets for the entire speech-laughter fitting subset")
    if args.native_cue_state:
        return fit_native_cue(args, corpus, teachers, policy, audited)
    context = parent["localization"]["context_frames"]
    by_source = corpus_windows(corpus, teachers, context, policy, audited)
    packet_context = 2 * PACKET_FRAMES
    packet_sources = (corpus_windows(corpus, teachers, packet_context, policy, audited, feature_mode="packet-history")
                      if args.compare_packet_history else None)
    folds = []
    for source, validation in by_source.items():
        training = join([data for archive, data in by_source.items() if source != archive])
        legacy = train(training, policy["seed"], args.steps)
        expanded = train(training, policy["seed"], args.steps, args.interior_priority)
        metrics = {"source": str(source), "interior_frames": int(validation[-1].sum()),
                   "legacy_training": evaluate(legacy, validation), "expanded_training": evaluate(expanded, validation)}
        if packet_sources is not None:
            packet_training = join([data for archive, data in packet_sources.items() if source != archive])
            packet = train(packet_training, policy["seed"], args.steps, args.interior_priority)
            metrics["packet_history_training"] = evaluate(packet, packet_sources[source])
        folds.append(metrics)
        print(f"completed fold {len(folds)}/{len(by_source)} {source.name}", flush=True)
    final = train(join(list(by_source.values())), policy["seed"], args.steps, args.interior_priority)
    args.out.mkdir(parents=True, exist_ok=False)
    weights = args.out / "phase-support.safetensors"
    save_file(final.state_dict(), weights)
    packet_receipt = None
    if packet_sources is not None:
        packet = train(join(list(packet_sources.values())), policy["seed"], args.steps, args.interior_priority)
        packet_weights = args.out / "phase-support-packet-history.safetensors"
        save_file(packet.state_dict(), packet_weights)
        packet_receipt = {"weights_sha256": digest(packet_weights), "file": packet_weights.name,
                          "context_frames": packet_context, "features": "packet-history"}
    write_json(args.out / "summary.json", {"scope": "Fitting-only archive-disjoint causal word-interior support comparison",
               "phase_plan_sha256": args.phase_plan_sha256, "fitting_inventory_sha256": args.fitting_inventory_sha256,
               "policy_sha256": args.policy_sha256, "weights_sha256": digest(weights), "context_frames": context,
               "mel_audit_sha256": args.mel_audit_sha256, "word_score_sha256": args.word_score_sha256,
               "additional_evidence_sha256": args.additional_evidence_sha256, "target_admission": list(audited.values()),
               "steps_per_fold": args.steps, "interior_priority": args.interior_priority,
               "packet_history_model": packet_receipt, "folds": folds})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("root", "origin", "policy", "fitting-inventory", "phase-plan", "fit", "mel-audit", "native-render", "word-score", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("target-sha256", "origin-sha256", "policy-sha256", "fitting-inventory-sha256", "phase-plan-sha256",
                 "fit-sha256", "mel-audit-sha256", "native-render-sha256", "word-score-sha256"):
        cli.add_argument(f"--{name}", required=True)
    for name in ("parent-fitting-inventory", "parent-phase-plan", "additional-evidence", "native-cue-state"):
        cli.add_argument(f"--{name}", type=Path)
    cli.add_argument("--additional-evidence-sha256")
    cli.add_argument("--native-cue-state-sha256")
    cli.add_argument("--cue-protection-priority", type=float, default=4.)
    cli.add_argument("--steps", type=int, required=True)
    cli.add_argument("--interior-priority", type=float, required=True)
    cli.add_argument("--compare-packet-history", action="store_true")
    args = cli.parse_args()
    if args.steps <= 0 or not 1. <= args.interior_priority < float("inf"):
        cli.error("Use positive training steps and a finite interior priority of at least one")
    if not 1. < args.cue_protection_priority < float("inf"):
        cli.error("Use a finite cue protection priority greater than one")
    if bool(args.additional_evidence) != bool(args.additional_evidence_sha256):
        cli.error("Provide additional native evidence and its SHA-256 together")
    if bool(args.native_cue_state) != bool(args.native_cue_state_sha256):
        cli.error("Provide native cue state and its SHA-256 together")
    if args.native_cue_state and args.compare_packet_history:
        cli.error("Use either the matched cue-state comparison or the raw and packet-history comparison")
    run(args)
