"""Fit a native E2 velocity projection update from staggered solves."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_e2_packet_origins import PACKET
from compare_native_expression import verified_word_clocks, word_catalog
from fit_e2_packet_residual import protecting_frames
from fit_paired_whisper_mel import verified_file
from score_e2_packet_lookahead import cue_bounds


BANDS = 8


def edge_distance(frames, origin):
    phase = (torch.arange(frames) - origin).remainder(PACKET) + .5
    return torch.minimum(phase, PACKET - phase)


def observations(trace, item, anchors, policy):
    mel = trace["mel_0"]
    frames = mel.shape[-1]
    indices = torch.arange(frames)
    time = (indices + .5) * .02
    cue = cue_bounds(item, anchors, frames * .02)
    valid = (indices >= PACKET) & (indices < frames - PACKET)
    lexical = protecting_frames(anchors, time, policy["word_margin_s"])
    active = torch.zeros_like(valid)
    if cue is not None:
        active = (time >= cue[0]) & (time < cue[1]) & valid & ~lexical
    output = []
    for origin, alternate in ((0, 8), (8, 0)):
        first, second = edge_distance(frames, origin), edge_distance(frames, alternate)
        edge = (first <= policy["edge_width"]) & (second >= policy["interior_margin"]) & valid
        directed = edge & active
        signals = trace[f"hidden_{origin}"]
        velocity = trace[f"velocity_{origin}"][..., :BANDS]
        teacher = trace[f"velocity_{alternate}"][..., :BANDS]
        if not signals.shape[:2] == velocity.shape[:2] == teacher.shape[:2] or signals.shape[1] != frames:
            raise ValueError("The same E2 frames and denoising steps must occur at each origin")
        delta = (teacher - velocity).clamp(-policy["teacher_cap"], policy["teacher_cap"])
        target = delta * directed[None, :, None]
        # All frames participate. Unmodified interiors and word edges anchor
        # the projection without conditioning its inference on transcript labels.
        weight = torch.full((frames,), policy["outside_weight"])
        weight[lexical] = policy["word_weight"]
        weight[directed] = 1.
        output.append((signals.flatten(0, 1), target.flatten(0, 1), weight.repeat(signals.shape[0])))
    available = edge_distance(frames, 0) <= policy["edge_width"]
    contrast = (trace["mel_0"][:BANDS] - trace["mel_8"][:BANDS]).abs()
    return output, {
        "cue": item["cue"], "word_anchors": len(anchors), "cue_window_s": cue,
        "supervised_frames": int((valid & active).sum()),
        "paired_low_abs_mean": float(contrast[:, valid & available].mean()) if (valid & available).any() else None,
    }


def fold_regression(inputs, target, weights, ridge):
    normalized_weights = weights.double() / weights.sum()
    mean = (inputs * normalized_weights[:, None]).sum(dim=0)
    deviation = ((inputs - mean).square() * normalized_weights[:, None]).sum(dim=0).sqrt().clamp_min(.1)
    normalized = (inputs - mean) / deviation
    design = torch.cat((normalized, torch.ones_like(normalized[:, :1])), dim=1)
    weighted = design * normalized_weights[:, None]
    gram = design.T @ weighted
    regularization = torch.full((len(gram),), ridge, dtype=gram.dtype)
    regularization[-1] = ridge / 10
    params = torch.linalg.solve(gram + regularization.diag(), weighted.T @ target.double())
    weight = (params[:-1] / deviation[:, None]).T.float().contiguous()
    bias = (params[-1] - mean @ (params[:-1] / deviation[:, None])).float().contiguous()
    return weight, bias


def run(args):
    torch.set_num_threads(3)
    policy = read_pinned(args.policy, args.policy_sha256)
    trace = read_pinned(args.trace / "summary.json", args.trace_sha256)
    panel = read_pinned(args.root / "panel.json", trace["panel_sha256"])
    catalog = word_catalog(args.root)
    clocks = verified_word_clocks(args.root, catalog)
    optimize = {row["id"]: row for row in panel if row["split"] == "fit" and row["partition"] == "optimize"}
    calibration = [row["id"] for row in panel if row["split"] == "fit" and row["partition"] == "calibration"]
    if trace["origins"] != [0, 8] or set(optimize) != {row["id"] for row in trace["rows"]}:
        raise ValueError("Train on the registered optimizer partition at both fixed packet origins")
    data, rows = [], []
    for index, entry in enumerate(trace["rows"], 1):
        name = entry["id"]
        if catalog[name]["waveform_sha256"] != entry["waveform_sha256"]:
            raise ValueError("The two word clocks must bind the exact original waveform for each trace")
        tensors = load_file(verified_file(args.trace, entry["file"], entry["sha256"]))
        samples, evidence = observations(tensors, optimize[name], clocks[name][1], policy)
        data.extend(samples)
        rows.append({"id": name, **evidence})
        print(f"admitted {index}/{len(optimize)}", flush=True)
    counts = Counter(row["cue"] for row in rows if row["supervised_frames"])
    if len(counts) < policy["min_cue_types"]:
        raise ValueError("The projection needs paired evidence across multiple independently aligned cue types")
    x, y, w = (torch.cat(parts, dim=0) for parts in zip(*data, strict=True))
    weight, bias = fold_regression(x, y, w, policy["ridge"])
    response = x @ weight.T + bias
    p99 = float(response.abs().flatten().quantile(.99))
    gain = min(1., policy["projection_p99"] / max(p99, 1e-9))
    weight.mul_(gain)
    bias.mul_(gain)
    after = x @ weight.T + bias
    positive = y.abs().sum(-1) > 0.
    args.out.mkdir(mode=0o700)
    model = args.out / "projection.safetensors"
    save_file({"weight_delta": weight, "bias_delta": bias}, model)
    write_json(args.out / "fit.json", {
        "scope": "Native E2 output projection regression on fixed absolute-noise staggered packet traces",
        "policy_sha256": args.policy_sha256, "trace_sha256": args.trace_sha256, "target_sha256": trace["target_sha256"],
        "panel_sha256": trace["panel_sha256"], "calibration_ids": calibration, "strengths": policy["strengths"],
        "model": {"file": model.name, "sha256": digest(model), "mel_bands": BANDS, "gain_cap": gain},
        "training_scripts": len(rows), "admitted_cues": dict(counts), "rows": rows,
        "projection_rows": len(x), "directed_rows": int(positive.sum()),
        "directed_mae_before_after": [float(y[positive].abs().mean()), float((after-y)[positive].abs().mean())],
        "median_paired_abs_low_mel_difference": float(np.median([
            row["paired_low_abs_mean"] for row in rows if row["paired_low_abs_mean"] is not None
        ])),
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "trace", "policy", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("trace-sha256", "policy-sha256"):
        parser.add_argument(f"--{name}", required=True)
    run(parser.parse_args())
