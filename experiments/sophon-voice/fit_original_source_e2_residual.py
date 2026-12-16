"""Fit a causal E2 correction with original native pitch and excitation."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from random import Random
from statistics import median

from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json
from fit_e2_packet_residual import phase_features
from fit_paired_whisper_mel import CONTEXT, MelResidual, verified_file


MEL_CHANNELS = 80


def correct_mel(model, mel, strength, start=0):
    if strength == 0.:
        return mel
    change = model.residual(phase_features(mel, start))[:, :MEL_CHANNELS]
    return mel + strength * change


def with_original_excitation(native_batch, model, strength):
    """Replace decoder features after the native predictor computes the original source."""
    if strength == 0.:
        return native_batch

    def render(hift, windows):
        batches = {}
        for voice, start, final in windows:
            first = max(0, start - CONTEXT + 1)
            mel = voice.mel_cum
            replacement = correct_mel(model, mel[..., first:], strength, first)[..., start - first:]
            batches.setdefault((mel.shape[-1] - start, bool(final)), []).append(replacement)
        replacements = iter(batches.values())
        decode = hift.decode
        previous = vars(hift).get("decode")

        def decode_corrected(x, s, finalize=True):
            selected = next(replacements)
            changed = torch.cat(selected, dim=0)[..., :x.shape[-1]]
            if changed.shape != x.shape:
                raise ValueError("The correction must preserve the original HiFT input geometry")
            return decode(x=changed, s=s, finalize=finalize)

        hift.decode = decode_corrected
        try:
            output = native_batch(hift, windows)
            if next(replacements, None) is not None:
                raise ValueError("Original HiFT did not consume all corrected feature groups")
            return output
        finally:
            if previous is None:
                del hift.decode
            else:
                hift.decode = previous

    return render


def fit(args):
    torch.set_num_threads(2)
    torch.manual_seed(20261216)
    observation = read_pinned(args.target / "summary.json", args.target_sha256)
    rows = observation["rows"]
    if len(rows) != len({row["id"] for row in rows}) or not rows:
        raise ValueError("Use the complete unique optimizer cohort")
    by_cue = defaultdict(list)
    random = Random(20261216)
    for row in rows:
        by_cue[row["cue"]].append(row)
    valid_ids = set()
    for cue in sorted(by_cue):
        pool = sorted(by_cue[cue], key=lambda row: row["id"])
        random.shuffle(pool)
        if len(pool) > 2:
            valid_ids.update(row["id"] for row in pool[:max(1, len(pool) // 5)])
    args.out.mkdir(mode=0o700)
    write_json(args.out / "split.json", {"targets_sha256": args.target_sha256,
               "fit_ids": sorted(row["id"] for row in rows if row["id"] not in valid_ids),
               "validation_ids": sorted(valid_ids), "seed": 20261216})
    train, validation = [], []
    for row in rows:
        data = load_file(verified_file(args.target, row["file"], row["sha256"]))
        stock, teacher = (data[name] for name in ("stock", "projected"))
        if stock.shape != (MEL_CHANNELS, row["frames"]) or stock.shape != teacher.shape:
            raise ValueError("The archived E2 feature pairs must share their frame clock")
        pair = (phase_features(stock[None])[0], teacher - stock)
        (validation if row["id"] in valid_ids else train).append(pair)

    bank = torch.cat([features for features, _ in train], dim=-1)
    differences = torch.cat([delta for _, delta in train], dim=-1)
    bound = torch.quantile(differences.abs(), .995, dim=-1).clamp_min(.01)
    scales = torch.quantile(differences.abs(), .75, dim=-1).clamp_min(.01)
    model = MelResidual(bank.mean(-1)[None, :, None], bank.std(-1).clamp_min(.1)[None, :, None],
                        F.pad(bound, (0, 2))[None, :, None], torch.zeros(1, bank.shape[0], 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4)
    best = float("inf")
    chosen = None
    metrics = []

    def loss(features, target):
        expected = model.residual(features[None])[0, :MEL_CHANNELS]
        return F.smooth_l1_loss(expected / scales[:, None], target / scales[:, None], beta=.5)

    with torch.no_grad():
        zero_loss = median(float(loss(features, target)) for features, target in validation)
    for update in range(1, args.updates + 1):
        selected = random.sample(train, min(8, len(train)))
        objective = torch.stack([loss(features, target) for features, target in selected]).mean()
        if not torch.isfinite(objective):
            raise ValueError("The causal correction objective must remain finite")
        optimizer.zero_grad(set_to_none=True)
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        if update % 30 == 0 or update == args.updates:
            with torch.no_grad():
                value = median(float(loss(features, target)) for features, target in validation)
            if value < best:
                best = value
                chosen = update
                save_file(model.state_dict(), args.out / "residual.safetensors")
            metrics.append({"update": update, "optimizer_loss": float(objective.detach()), "validation_loss": value})
            print(f"distill {update}/{args.updates} validation loss {value:.6f}", flush=True)
    path = args.out / "residual.safetensors"
    write_json(args.out / "fit.json", {"scope": "Causal E2 feature distillation with a script-disjoint optimizer validation split",
               "targets_sha256": args.target_sha256, "split_sha256": digest(args.out / "split.json"),
               "model": {"file": path.name, "sha256": digest(path), "context_frames": CONTEXT},
               "selected_update": chosen, "updates": args.updates, "zero_validation": zero_loss,
               "selected_validation": best, "training": len(train), "validation": len(validation), "metrics": metrics,
               "strengths": [.5, 1.]})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--target-sha256", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=360)
    fit(parser.parse_args())
