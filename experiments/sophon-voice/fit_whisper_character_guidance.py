"""Train a causal native whisper residual with lexical evidence from the original E2 input."""

import argparse
from collections import Counter
import os
from pathlib import Path

from safetensors.torch import save_file
import torch
from torch.nn import functional as F

from audit_opening_breath import digest, write_json
from fit_whisper_dual_recognizer import load_aligned
from fit_whisper_native_state import NativeStateResidual
from fit_whisper_phone_aligned_mels import read_manifest
from fit_whisper_same_take import batch, input_rows
from probe_whisper_character_frames import character_labels, features, fit_ridge, ridge_logits


STEPS = 120
BATCH_SIZE = 6
TEMPERATURE = .35


def checked_frames(takes, labels, field):
    return torch.cat([features(getattr(take, field), labels[take.key].nonzero().flatten()) for take in takes])


def calibrate(takes, labels):
    observed = torch.cat([labels[take.key][labels[take.key] > 0] for take in takes])
    code = fit_ridge(checked_frames(takes, labels, "native"), observed)
    target = fit_ridge(checked_frames(takes, labels, "stock"), observed)
    supervision = {}
    for take in takes:
        frame_ids = labels[take.key].nonzero().flatten()
        names = labels[take.key][frame_ids]
        logits = ridge_logits(features(take.native, frame_ids), code)
        confidence = (logits / TEMPERATURE).softmax(-1)
        source = F.one_hot(names, num_classes=confidence.shape[1]).to(confidence)
        supervision[take.key] = frame_ids, .6 * source + .4 * confidence
    return target, supervision


def fit(takes, guide, supervision, base, seed):
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    selected = [take for take in takes if len(supervision[take.key][0])]
    stats = torch.cat([torch.cat((take.stock, take.native))[:, take.supported] for take in takes], dim=-1)
    model = NativeStateResidual(base, stats.mean(1)[None, :, None], stats.std(1).clamp_min(.1)[None, :, None])
    speakers = Counter(take.actor for take in selected)
    weights = torch.tensor([speakers[take.actor] ** -.5 for take in selected])
    optimizer = torch.optim.AdamW((part for part in model.parameters() if part.requires_grad), lr=.001)
    for step in range(STEPS):
        picked = [selected[int(index)] for index in torch.multinomial(
            weights, BATCH_SIZE, replacement=True, generator=generator
        )]
        stock, condition, _, mask = batch(picked)
        optimizer.zero_grad(set_to_none=True)
        predicted = model(stock, condition)
        with torch.no_grad():
            previous = base(stock)
        projects, targets = [], []
        for index, take in enumerate(picked):
            positions, posterior = supervision[take.key]
            projects.append(features(predicted[index], positions))
            targets.append(posterior)
        # Select represented classes before cross-entropy so zero targets never multiply masked logits.
        known = guide[-1]
        logits = ridge_logits(torch.cat(projects), guide)[:, known] / TEMPERATURE
        lexical = F.cross_entropy(logits, torch.cat(targets)[:, known])
        shift = predicted - previous
        spectral = shift.square().mean(dim=1)[mask].mean()
        valid_edges = mask[:, 1:] & mask[:, :-1]
        edge_error = shift.diff().abs().mean(dim=1)[valid_edges].mean()
        loss = lexical + .15 * spectral + .08 * edge_error
        if not loss.isfinite():
            raise ValueError("Character-guidance objective must remain finite")
        loss.backward()
        optimizer.step()
        if (step + 1) % 20 == 0:
            print(f"Character guidance updates {step + 1}/{STEPS} {float(loss.detach()):.5f}", flush=True)
    return model.eval()


@torch.no_grad()
def score(model, guide, rows, labels):
    results = []
    for take in rows:
        stock, condition = take.stock[None], take.native[None]
        mel = model(stock, condition)
        cut = stock.shape[-1] // 2
        assert model(stock, condition, 0.) is stock
        torch.testing.assert_close(model(stock[..., :cut], condition[..., :cut]), mel[..., :cut],
                                   atol=5e-6, rtol=1e-5)
        frames = labels[take.key].nonzero().flatten()
        truth = labels[take.key][frames]
        counts = {}
        for arm, signal in (("stock", stock), ("dual", model.base(stock)), ("guided", mel)):
            estimated = ridge_logits(features(signal[0], frames), guide).argmax(-1)
            counts[arm] = int((estimated == truth).sum())
        results.append({"id": take.key, "frames": len(truth), "correct": counts})
    return results


def run(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise ValueError("Local-guidance fitting is scoped to CPU")
    torch.set_num_threads(4)
    seed, source = input_rows(args.root, args.extended, args.ears)
    takes = [take for take in source if take.role == "whisper"]
    targets = character_labels(args, takes)
    previous = read_manifest(args.prior / "fit/fit.json", args.prior / "fit-evidence.sha256")
    args.out.mkdir(mode=0o700)
    folds = {}
    for actor, reference in sorted(previous["folds"].items()):
        held = [take for take in takes if take.actor == actor]
        reserved = {take.script for take in held}
        fitting = [take for take in takes if take.actor != actor and take.script not in reserved]
        if ({take.key for take in fitting} != set(reference["training"])
                or {take.key for take in held} != {row["id"] for row in reference["held"]}):
            raise ValueError(f"Frozen character-guidance split changed for {actor}")
        guide, supervision = calibrate(fitting, targets)
        base = load_aligned(args.prior / "fit", reference, device="cpu")
        model = fit(fitting, guide, supervision, base, seed)
        held_result = score(model, guide, held, targets)
        checkpoint = args.out / f"{actor}-guided.safetensors"
        save_file({key: value.cpu().contiguous() for key, value in model.state_dict().items()}, checkpoint,
                  metadata={"scope": "original native E2 character-guided mel diagnostic"})
        folds[actor] = {"held": held_result, "training": reference["training"],
                        "checkpoint": {"file": checkpoint.name, "sha256": digest(checkpoint)}}
        print(f"Character guidance folds {len(folds)}/6", flush=True)
    held = [row for fold in folds.values() for row in fold["held"]]
    write_json(args.out / "fit.json", {"scope": "Lexical guidance from frozen same-clock source readouts",
                                     "takes": len(takes), "frames": sum(row["frames"] for row in held),
                                     "correct": {arm: sum(row["correct"][arm] for row in held)
                                                 for arm in ("stock", "dual", "guided")},
                                     "folds": folds, "steps_per_fold": STEPS})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "extended", "prior", "short-clock", "long-clock", "source", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--ears", nargs=2, type=Path, required=True)
    run(parser.parse_args())
