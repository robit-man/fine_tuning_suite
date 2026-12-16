"""Fit the causal E2 initialization with smooth penalties outside paired-origin targets."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json
from fit_e2_packet_residual import BANDS, fit as fit_absolute_penalty, phase_features
from fit_e2_packet_waveform import records
from fit_e2_phase_phone_preservation import seed_examples
from fit_paired_whisper_mel import MelResidual
from training_suite.training.sophon_voice.data import transcript_digest


def fit(examples, policy, label):
    torch.manual_seed(policy["seed"])
    features = [phase_features(row.mel[None])[0] for row in examples]
    bank = torch.cat(features, dim=-1)
    center = bank.mean(dim=-1)[None, :, None]
    spread = bank.std(dim=-1).clamp_min(.1)[None, :, None]
    bound = torch.zeros_like(center)
    bound[:, :BANDS] = policy["bound"]
    model = MelResidual(center, spread, bound, torch.zeros_like(bound))
    optimizer = torch.optim.AdamW(model.parameters(), lr=policy["lr"])
    supported = [i for i, row in enumerate(examples) if row.learn.any()]
    if not supported:
        raise ValueError("Every optimizer fold must have word-guarded teacher frames")
    for step in range(1, policy["updates"] + 1):
        selection = torch.randperm(len(examples))[:policy["batch_size"]].tolist()
        selection[0] = supported[(step - 1) % len(supported)]
        length = max(features[i].shape[-1] for i in selection)
        mels = torch.stack([F.pad(features[i], (0, length - features[i].shape[-1])) for i in selection])
        estimates = model.residual(mels)[:, :BANDS]
        matched, preserve, continuity = [], [], []
        for slot, index in enumerate(selection):
            example = examples[index]
            prediction = estimates[slot, :, :features[index].shape[-1]]
            if example.learn.any():
                chosen = prediction[:, example.learn]
                matched.append(F.smooth_l1_loss(chosen, example.residual[:, example.learn], beta=.15)
                               + policy["energy_weight"] * chosen.mean(dim=-1).abs().mean())
            weights = torch.where(example.preserve, policy["seed_word_weight"], policy["outside_weight"])
            outside = ~example.learn
            # A squared penalty keeps a restoring gradient without the fixed
            # absolute-loss slope that pulled small teacher corrections to zero.
            preserve.append((prediction[:, outside].square() * weights[outside]).mean())
            continuity.append(prediction.diff(dim=-1).square().mean())
        loss = (torch.stack(matched).mean() + torch.stack(preserve).mean()
                + policy["smooth_weight"] * torch.stack(continuity).mean())
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite balanced phase objective")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    print(f"{label} {policy['updates']} updates loss {float(loss.detach()):.6f}", flush=True)
    return model.eval()


@torch.no_grad()
def measure(model, example):
    analog = model.residual(phase_features(example.mel[None]))[0, :BANDS]
    support = example.learn
    guarded = example.preserve
    taught = example.residual[:, support]
    return {"teacher_elements": taught.numel(),
            "zero_error_sum": float(taught.abs().sum()),
            "error_sum": float((analog[:, support] - taught).abs().sum()),
            "teacher_correction_sum": float(analog[:, support].abs().sum()),
            "guarded_elements": analog[:, guarded].numel(),
            "guarded_correction_sum": float(analog[:, guarded].abs().sum())}


def run(args):
    policy = read_pinned(args.policy, args.policy_sha256)
    torch.set_num_threads(2)
    original, _ = records(args.root, args.target_sha256, ("optimize",))
    paired = read_pinned(args.origin / "context/summary.json", args.origin_sha256)
    if paired["target_sha256"] != args.target_sha256:
        raise ValueError("Use the registered matching source for the paired phase traces")
    examples = seed_examples(args.root, args.origin, paired, original, policy)
    by_cue = defaultdict(list)
    families = [transcript_digest(item["text"]) for _, item, _ in original]
    if len(set(families)) != len(families):
        raise ValueError("Keep each normalized fitting transcript in a single fold")
    for index, row in enumerate(examples):
        by_cue[row.info["cue"]].append(index)
    folds = [sorted(index for group in by_cue.values() for index in group[fold::policy["folds"]])
             for fold in range(policy["folds"])]
    measurements = []
    args.out.mkdir(mode=0o700)
    for number, test in enumerate(folds, 1):
        optimizer = [row for i, row in enumerate(examples) if i not in test]
        baseline = fit_absolute_penalty(optimizer, policy, policy["seed_word_weight"], f"absolute fold {number}")
        model = fit(optimizer, policy, f"family fold {number}/{len(folds)}")
        measurements.extend({"id": examples[i].info["id"], "family": families[i], "fold": number,
                             **measure(model, examples[i]), "absolute_penalty": measure(baseline, examples[i])}
                            for i in test)
    elements = sum(row["teacher_elements"] for row in measurements)
    guarded = sum(row["guarded_elements"] for row in measurements)
    summary = {
        "zero_teacher_mae": sum(row["zero_error_sum"] for row in measurements) / elements,
        "absolute_penalty_teacher_mae": sum(row["absolute_penalty"]["error_sum"] for row in measurements) / elements,
        "absolute_penalty_guarded_mean_abs_correction": sum(
            row["absolute_penalty"]["guarded_correction_sum"] for row in measurements) / guarded,
        "teacher_mae": sum(row["error_sum"] for row in measurements) / elements,
        "teacher_mean_abs_correction": sum(row["teacher_correction_sum"] for row in measurements) / elements,
        "guarded_mean_abs_correction": sum(row["guarded_correction_sum"] for row in measurements) / guarded,
        "teacher_elements": elements, "guarded_elements": guarded,
    }
    summary["teacher_transfer"] = summary["teacher_mae"] < summary["zero_teacher_mae"]
    if summary["teacher_transfer"]:
        model = fit(examples, policy, "complete causal seed")
        save_file(model.state_dict(), args.out / "balanced-seed.safetensors")
        summary["seed_sha256"] = digest(args.out / "balanced-seed.safetensors")
    write_json(args.out / "summary.json", {"scope": "Omitted-transcript evaluation on optimizer-only E2 origin targets",
        "policy_sha256": args.policy_sha256, "target_sha256": args.target_sha256, "origin_sha256": args.origin_sha256,
        "folds": len(folds), "summary": summary, "rows": measurements})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "origin", "policy", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("target-sha256", "origin-sha256", "policy-sha256"):
        parser.add_argument("--" + name, required=True)
    run(parser.parse_args())
