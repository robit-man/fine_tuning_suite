"""Test causal localization of a paired E2 phase correction on fitting speech."""

from argparse import ArgumentParser
from pathlib import Path

from safetensors.torch import save_file
import torch
from torch import nn
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json
from fit_e2_packet_residual import phase_features
from fit_e2_packet_waveform import records
from fit_e2_phase_phone_preservation import fitting_corpus, phase_teachers, seed_examples
from fit_paired_whisper_mel import CONTEXT


def causal_windows(mel, context_frames=CONTEXT):
    features = phase_features(mel[None])[0]
    padded = F.pad(features[None], (context_frames - 1, 0), mode="replicate")[0]
    windows = padded.unfold(1, context_frames, 1).permute(1, 0, 2)
    return windows.flatten(1)


class SupportReadout(nn.Module):
    def __init__(self, center, spread):
        super().__init__()
        self.register_buffer("center", center)
        self.register_buffer("spread", spread)
        self.layers = nn.Sequential(nn.Linear(center.numel(), 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, windows):
        return self.layers(((windows - self.center) / self.spread).clamp(-5., 5.)).squeeze(-1)


def join(items):
    return tuple(torch.cat(fields) for fields in zip(*items, strict=True))


def fit(dataset, seed, steps):
    windows, labels, protected, position = dataset
    generator = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    model = SupportReadout(windows.mean(0), windows.std(0).clamp_min(.1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.002)
    weights = 1. + protected.float()
    positive = (~labels).sum() / labels.sum()
    if not torch.isfinite(positive) or positive <= 0:
        raise ValueError("The fitting fold needs both supported and unsupported frames")
    for _ in range(steps):
        subset = torch.randperm(len(labels), generator=generator)[:2048]
        objective = F.binary_cross_entropy_with_logits(model(windows[subset]), labels[subset].float(),
                                                       weight=weights[subset], pos_weight=positive)
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        optimizer.step()
    counts = torch.bincount(position, minlength=16).clamp_min(1)
    phase_prior = torch.bincount(position[labels], minlength=16) / counts
    return model.eval(), phase_prior


def summarize(scores, labels, protected):
    # Group equal scores so the phase-only baseline cannot benefit from the sort order.
    _, inverse = torch.unique(scores, sorted=True, return_inverse=True)
    count = torch.bincount(inverse).flip(0).cumsum(0)
    positives = torch.bincount(inverse[labels], minlength=len(count)).flip(0)
    cumulative = positives.cumsum(0)
    average_precision = ((cumulative / count) * positives).sum() / labels.sum()
    points = []
    for threshold in (.5, .65, .8, .9, .95):
        selected = scores >= threshold
        true = (labels & selected).sum()
        points.append({"threshold": threshold, "selected_frames": int(selected.sum()),
                       "precision": float(true / selected.sum()) if selected.any() else None,
                       "recall": float(true / labels.sum()),
                       "protected_activation_rate": float((selected & protected).sum() / protected.sum())})
    return {"average_precision": float(average_precision), "operating_points": points}


@torch.no_grad()
def evaluate(model, phase_prior, data):
    windows, labels, protected, position = data
    return {"frames": len(labels), "support_frames": int(labels.sum()), "protected_frames": int(protected.sum()),
            "causal_mel": summarize(model(windows).sigmoid(), labels, protected),
            "packet_position": summarize(phase_prior[position], labels, protected)}


def run(args):
    torch.set_num_threads(2)
    policy = read_pinned(args.policy, args.policy_sha256)
    original, target = records(args.root, args.target_sha256, ("optimize",))
    identity = read_pinned(args.root / "render/source.json", target["source_sha256"])
    paired = read_pinned(args.origin / "context/summary.json", args.origin_sha256)
    corpus = fitting_corpus(args, original, identity)
    teachers = phase_teachers(args, corpus, seed_examples(args.root, args.origin, paired, original, policy), policy)
    by_source = {}
    for (root, _), teacher in teachers.items():
        windows = causal_windows(teacher.mel, args.context_frames)
        position = torch.arange(len(teacher.learn)) % 16
        by_source.setdefault(root, []).append((windows, teacher.learn, teacher.preserve, position))
    datasets = {root: join(items) for root, items in by_source.items()}
    if len(datasets) < 2:
        raise ValueError("Measure transfer across separate fitting archives")
    folds = []
    for root, validation in datasets.items():
        training = join([data for source, data in datasets.items() if source != root])
        model, phase_prior = fit(training, policy["seed"], args.steps)
        folds.append({"archive": str(root), **evaluate(model, phase_prior, validation)})
        print(f"completed fold {len(folds)}/{len(datasets)} {root.name}", flush=True)
    model, _ = fit(join(list(datasets.values())), policy["seed"], args.steps)
    args.out.mkdir(parents=True, exist_ok=False)
    weights = args.out / "phase-support.safetensors"
    save_file(model.state_dict(), weights)
    write_json(args.out / "summary.json", {
        "scope": "Causal frame support, with each fitting archive scored after training on the others",
        "phase_plan_sha256": args.phase_plan_sha256, "fitting_inventory_sha256": args.fitting_inventory_sha256,
        "policy_sha256": args.policy_sha256, "weights_sha256": digest(weights), "context_frames": args.context_frames,
        "steps_per_fold": args.steps, "folds": folds,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "origin", "policy", "phase-plan", "fitting-inventory", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("target-sha256", "origin-sha256", "policy-sha256", "phase-plan-sha256", "fitting-inventory-sha256"):
        parser.add_argument("--" + name, required=True)
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--context-frames", type=int, default=CONTEXT)
    args = parser.parse_args()
    if args.steps <= 0 or args.context_frames <= 0:
        parser.error("Use positive optimizer steps and a positive causal context")
    run(args)
