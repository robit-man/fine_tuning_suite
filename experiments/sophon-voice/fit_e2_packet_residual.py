"""Distill a bounded causal E2 residual with independently timed cue and word anchors."""

from argparse import ArgumentParser
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file
import torch
from torch.nn import functional as F

from audit_opening_breath import digest, read_pinned, write_json
from compare_native_expression import verified_word_clocks, word_catalog
from fit_paired_whisper_mel import MelResidual, verified_file
from render_e2_packet_lookahead import low_band_residual
from score_e2_packet_lookahead import HOP, SAMPLE_RATE, bounds, cue_bounds, packet_modulation


BANDS = 8
FRAME_RATE = SAMPLE_RATE / HOP


@dataclass
class Example:
    info: dict
    mel: torch.Tensor
    residual: torch.Tensor
    learn: torch.Tensor
    preserve: torch.Tensor


def phase_features(mel, start=0):
    clock = torch.arange(start, start + mel.shape[-1], device=mel.device, dtype=mel.dtype)
    phase = (clock.remainder(16) + .5) * (torch.pi / 8)
    features = torch.stack((torch.sin(phase), torch.cos(phase))).expand(mel.shape[0], -1, -1)
    return torch.cat((mel, features), dim=1)


def apply_residual(model, mel, strength, start=0):
    if strength == 0.:
        return mel
    change = model.residual(phase_features(mel, start))[:, :BANDS]
    return torch.cat((mel[:, :BANDS] + strength * change, mel[:, BANDS:]), dim=1)


def protecting_frames(anchors, time, margin):
    frames = torch.zeros_like(time, dtype=torch.bool)
    for span in anchors.values():
        a, b = (bounds(span, clock) for clock in ("ctc", "whisper"))
        for x, y in zip(a, b, strict=True):
            frames |= (time >= min(x, y) - margin) & (time <= max(x, y) + margin)
    return frames


def low_mel_db(mel):
    return (torch.logsumexp(2 * mel[:4], dim=0) * (10 / np.log(10))).numpy()


def prepare(root, panel_hash, target_hash, policy):
    panel = read_pinned(root / "panel.json", panel_hash)
    cohort = {row["id"]: row for row in panel if row["split"] == "fit"}
    capture = read_pinned(root / "render/summary.json", digest(root / "render/summary.json"))
    target = read_pinned(root / "context/summary.json", target_hash)
    catalog = word_catalog(root)
    if (not cohort.keys() == set(catalog) == {row["id"] for row in target["rows"]}
            or target["split"] != "fit" or target["panel_sha256"] != panel_hash
            or target["capture_sha256"] != digest(root / "render/summary.json")
            or len(cohort) != capture["replay_exact"]):
        raise ValueError("Use the complete registered development panel with exact original mel targets")
    clocks = verified_word_clocks(root, catalog)
    examples = []
    for row in target["rows"]:
        key = row["id"]
        item = cohort[key]
        if item["partition"] not in ("optimize", "calibration"):
            raise ValueError("Training or calibration must name an explicit development partition")
        if row["waveform_sha256"] != catalog[key]["waveform_sha256"]:
            raise ValueError("The source mel and independent word clocks disagree")
        features = load_file(verified_file(root / "context", row["file"], row["sha256"]))
        stock, preview = features["stock"], features["preview"]
        edits, anchors, _ = clocks[key]
        frames = row["frames"]
        if stock.shape != (80, frames) or preview.shape != stock.shape or catalog[key]["samples"] != frames * HOP:
            raise ValueError("Expected exact paired mel and PCM clocks")
        time = (torch.arange(frames) + .5) / FRAME_RATE
        preserve = protecting_frames(anchors, time, policy["word_margin_s"])
        window = cue_bounds(item, anchors, frames / FRAME_RATE)
        learn = torch.zeros(frames, dtype=torch.bool)
        target_mel = low_band_residual(stock[None], preview[None], BANDS)[0]
        phase_change = None
        if window is not None:
            level_a = packet_modulation(low_mel_db(stock), *window)
            level_b = packet_modulation(low_mel_db(target_mel), *window)
            if level_a is not None and level_b is not None:
                phase_change = level_b - level_a
                if phase_change <= -policy["teacher_improvement_db"]:
                    learn = (time >= window[0]) & (time < window[1]) & ~preserve
        residual = (target_mel[:BANDS] - stock[:BANDS]).clamp(-policy["bound"], policy["bound"])
        examples.append(Example({
            "id": key, "partition": item["partition"], "cue": item["cue"], "cue_window_s": window,
            "stock_edits": list(edits), "word_anchors": len(anchors), "word_guard_frames": int(preserve.sum()),
            "cue_teacher_delta_db": phase_change, "target_frames": int(learn.sum()),
        }, stock, residual, learn, preserve))
    return examples


def fit(examples, policy, penalty, label):
    torch.manual_seed(policy["seed"])
    features = [phase_features(row.mel[None])[0] for row in examples]
    bank = torch.cat(features, dim=-1)
    channels = bank.shape[0]
    bounds = torch.zeros(1, channels, 1)
    bounds[:, :BANDS] = policy["bound"]
    model = MelResidual(bank.mean(-1)[None, :, None], bank.std(-1).clamp_min(.1)[None, :, None],
                        bounds, torch.zeros_like(bounds))
    optimizer = torch.optim.AdamW(model.parameters(), lr=policy["lr"])
    for step in range(1, policy["updates"] + 1):
        indices = torch.randperm(len(examples))[:policy["batch_size"]].tolist()
        # Always include an admitted teachable cue in addition to preservation examples.
        positive = [index for index, row in enumerate(examples) if row.learn.any()]
        indices[0] = positive[(step - 1) % len(positive)]
        width = max(features[i].shape[-1] for i in indices)
        batch = torch.stack([F.pad(features[i], (0, width - features[i].shape[-1])) for i in indices])
        estimated = model.residual(batch)[:, :BANDS]
        imitation, retention, continuity = [], [], []
        for slot, i in enumerate(indices):
            example = examples[i]
            residual = estimated[slot, :, :features[i].shape[-1]]
            if example.learn.any():
                prediction, teacher = residual[:, example.learn], example.residual[:, example.learn]
                imitation.append(F.smooth_l1_loss(prediction, teacher, beta=.15)
                                 + policy["energy_weight"] * prediction.mean(dim=-1).abs().mean())
            not_learn = ~example.learn
            weights = torch.where(example.preserve, penalty, policy["outside_weight"])
            retention.append((residual[:, not_learn].abs() * weights[not_learn]).mean())
            continuity.append(residual.diff(dim=-1).abs().mean())
        loss = (torch.stack(imitation).mean() + torch.stack(retention).mean()
                + policy["smooth_weight"] * torch.stack(continuity).mean())
        if not torch.isfinite(loss):
            raise ValueError("Non-finite packet residual loss")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 10 == 0:
            print(f"{label} update {step}/{policy['updates']} loss {loss.item():.6f}", flush=True)
    return model.eval()


def load_residual(path):
    weights = load_file(path)
    model = MelResidual(*(weights[name] for name in ("center", "spread", "bound", "prior")))
    model.load_state_dict(weights)
    return model.eval()


def run(args):
    policy = read_pinned(args.policy, args.policy_sha256)
    torch.set_num_threads(2)
    rows = prepare(args.root, args.panel_sha256, args.target_sha256, policy)
    optimize = [row for row in rows if row.info["partition"] == "optimize"]
    calibration = [row for row in rows if row.info["partition"] == "calibration"]
    support = {row.info["cue"] for row in optimize if row.info["target_frames"]}
    args.out.mkdir(mode=0o700)
    write_json(args.out / "anchor-audit.json", {
        "scope": "Stock cue windows and word edges from both pinned speech recognizers",
        "optimize_count": len(optimize), "calibration_count": len(calibration),
        "teacher_cue_types": sorted(support), "rows": [row.info for row in rows],
    })
    if len(support) < policy["min_teacher_cue_types"] or not calibration:
        raise ValueError("Development teacher coverage is below the frozen fit requirement")
    trained = {}
    for label, penalty in policy["word_penalties"].items():
        model = fit(optimize, policy, penalty, label)
        path = args.out / f"{label}.safetensors"
        save_file(model.state_dict(), path)
        trained[label] = {"file": path.name, "sha256": digest(path), "word_penalty": penalty}
    write_json(args.out / "fit.json", {
        "scope": "Small causal mel corrections distilled from paired E2 features on fitting speech",
        "policy_sha256": args.policy_sha256, "panel_sha256": args.panel_sha256, "target_sha256": args.target_sha256,
        "anchor_audit_sha256": digest(args.out / "anchor-audit.json"), "calibration_ids": [row.info["id"] for row in calibration],
        "strengths": policy["strengths"], "models": trained,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "policy", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("policy-sha256", "panel-sha256", "target-sha256"):
        parser.add_argument(f"--{name}", required=True)
    run(parser.parse_args())
