"""Test whether causal phase support transfers into voiced laughter across archives."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

from safetensors.torch import save_file
import torch

from audit_e2_voiced_laugh_targets import load_optimizer, trial_masks
from audit_opening_breath import digest, read_pinned, write_json
from fit_e2_phase_support_readout import causal_windows, fit, join, summarize


def corpus_windows(corpus, teachers, context, policy, edge_seconds, audited):
    groups = defaultdict(list)
    for archive, row, item, anchors in corpus:
        key = row["id"]
        teacher = teachers[archive, key]
        new_frames = torch.zeros_like(teacher.learn)
        if item["cue"] == "laugh on words":
            *_, expanded = trial_masks(teacher, item, anchors, policy, edge_seconds)
            new_frames = expanded & ~teacher.learn
            if int(new_frames.sum()) != audited[str(archive), key]["new_target_frames"]:
                raise ValueError("Use the same word-interior phase targets verified in native PCM")
        legal = causal_windows(teacher.mel, context)
        position = torch.arange(len(teacher.learn)) % 16
        groups[archive].append((legal, teacher.learn, teacher.preserve, position, new_frames))
    return {source: join(items) for source, items in groups.items()}


def train(data, seed, steps, priority=None):
    windows, legacy, protected, position, additional = data
    if priority is None:
        return fit((windows, legacy, protected, position), seed, steps)[0]
    labels = legacy | additional
    weights = torch.where(additional, priority, 1.)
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
    return {"legacy_support_average_precision": saved["average_precision"],
            "interior_score_median": float(additional_scores.median()),
            "interior_at_least_half": int((additional_scores >= .5).sum()),
            "interior_at_least_nine_tenths": int((additional_scores >= .90).sum()),
            "protected_at_least_half": int(((scores >= .5) & protected & current).sum()),
            "protected_at_least_nine_tenths": int(((scores >= .90) & protected & current).sum()),
            "outside_targets": int((protected & current).sum())}


def run(args):
    torch.set_num_threads(2)
    policy, parent, _, corpus, teachers = load_optimizer(args)
    audit = read_pinned(args.mel_audit, args.mel_audit_sha256)
    native = read_pinned(args.native_render, args.native_render_sha256)
    words = read_pinned(args.word_score, args.word_score_sha256)
    if (audit["fit_sha256"] != args.fit_sha256 or native["mel_audit_sha256"] != args.mel_audit_sha256
            or words["render_sha256"] != args.native_render_sha256 or words["clips"] != len(audit["rows"])
            or any(words["arms"]["interior-target"].values())):
        raise ValueError("Use the pinned word-interior targets that preserved both native word clocks")
    context = parent["localization"]["context_frames"]
    audited = {(row["archive"], row["id"]): row for row in audit["rows"]}
    by_source = corpus_windows(corpus, teachers, context, policy, audit["edge_seconds"], audited)
    folds = []
    for source, validation in by_source.items():
        training = join([data for archive, data in by_source.items() if source != archive])
        legacy = train(training, policy["seed"], args.steps)
        expanded = train(training, policy["seed"], args.steps, args.interior_priority)
        folds.append({"source": str(source), "interior_frames": int(validation[-1].sum()),
                      "legacy_training": evaluate(legacy, validation), "expanded_training": evaluate(expanded, validation)})
        print(f"completed fold {len(folds)}/{len(by_source)} {source.name}", flush=True)
    final = train(join(list(by_source.values())), policy["seed"], args.steps, args.interior_priority)
    args.out.mkdir(parents=True, exist_ok=False)
    weights = args.out / "phase-support.safetensors"
    save_file(final.state_dict(), weights)
    write_json(args.out / "summary.json", {"scope": "Fitting-only archive-disjoint causal word-interior support comparison",
               "phase_plan_sha256": args.phase_plan_sha256, "fitting_inventory_sha256": args.fitting_inventory_sha256,
               "policy_sha256": args.policy_sha256, "weights_sha256": digest(weights), "context_frames": context,
               "mel_audit_sha256": args.mel_audit_sha256, "word_score_sha256": args.word_score_sha256,
               "steps_per_fold": args.steps, "interior_priority": args.interior_priority, "folds": folds})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("root", "origin", "policy", "fitting-inventory", "phase-plan", "fit", "mel-audit", "native-render", "word-score", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("target-sha256", "origin-sha256", "policy-sha256", "fitting-inventory-sha256", "phase-plan-sha256",
                 "fit-sha256", "mel-audit-sha256", "native-render-sha256", "word-score-sha256"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--steps", type=int, required=True)
    cli.add_argument("--interior-priority", type=float, required=True)
    args = cli.parse_args()
    if args.steps <= 0 or not 1. <= args.interior_priority < float("inf"):
        cli.error("Use positive training steps and a finite interior priority of at least one")
    run(args)
