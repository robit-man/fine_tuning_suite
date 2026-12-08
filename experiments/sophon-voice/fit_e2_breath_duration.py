"""Fit pre-word E2 timing against human proxy events and replay the frozen HiFT."""

import argparse
from itertools import groupby
import json
import os
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch
from torch.nn.functional import interpolate

from hift_reference_oracle import HOP, SAMPLE_RATE, sha256, verify
from training_suite.training.sophon_voice.latent_targets import _wav


FRAMES_PER_SECOND = SAMPLE_RATE / HOP
TRANSITION_GUARD_S = .16
MAX_REMOVAL_FRAMES = 12
EDGE_FRAMES = 2
FIXED_SCALE = .8


def editable_frames(first_word):
    return max(0, round((first_word - TRANSITION_GUARD_S) * FRAMES_PER_SECOND)) if first_word else 0


def compress_prefix(mel, limit, scale):
    if not 0 <= limit <= mel.shape[-1] or not .60 <= scale <= 1:
        raise ValueError("the timing correction exceeds its protected window or scale")
    if limit < 8 or scale == 1:
        return mel
    # Keep the opening boundary and the two frames immediately before the untouched suffix exact.
    interior = mel[..., EDGE_FRAMES:limit - EDGE_FRAMES]
    removed = min(MAX_REMOVAL_FRAMES, round(interior.shape[-1] * (1 - scale)))
    if not removed:
        return mel
    prefix = interpolate(interior.float(), size=interior.shape[-1] - removed,
                         mode="linear", align_corners=True).to(mel.dtype)
    return torch.cat((mel[..., :EDGE_FRAMES], prefix, mel[..., limit - EDGE_FRAMES:]), dim=-1)


def second_block_scale(frames, scale):
    """Consolidate a two-block timing edit within the same per-block limits."""
    interior = frames - 2 * EDGE_FRAMES
    removed = min(MAX_REMOVAL_FRAMES, round(interior * (1 - scale)))
    permitted = min(MAX_REMOVAL_FRAMES, round(interior * .4))
    return max(.60, 1. - min(2 * removed, permitted) / interior)


def longest_run(mask):
    return max((sum(1 for _ in run) for active, run in groupby(mask.tolist()) if active), default=0)


def native_activity(mel, limit):
    energy = torch.logsumexp(2 * mel[0, :, :limit].float(), dim=0)
    return longest_run(energy >= torch.quantile(energy, .9) - 4)


def read_pinned_json(path, digest):
    verify(path, digest)
    return json.loads(path.read_bytes())


def read_mel(directory, row, device="cpu"):
    entry = row["e2_mel"]
    path = directory / entry["file"]
    verify(path, entry["sha256"])
    return load_file(path, device=device)["mel"]


def quantiles(values):
    if not values:
        raise ValueError("duration scoring requires retained events")
    return np.quantile(values, [.25, .5, .75])


def quantile_error(first, second):
    return float(np.abs(quantiles(first) - quantiles(second)).mean())


def score_windows(windows, scale):
    values = []
    for mel, prefix in windows:
        adjusted = compress_prefix(mel, prefix, scale)
        removed = mel.shape[-1] - adjusted.shape[-1]
        values.append(native_activity(adjusted, prefix - removed))
    return values


def fit(args):
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("the one-parameter timing fit requires explicit CPU scope")
    target = read_pinned_json(args.targets / "manifest.json", args.targets_sha256)
    verify(args.rehearsal / "summary.json", target["rehearsal_sha256"])
    human_path = args.targets / "human-mels.safetensors"
    verify(human_path, target["human_mel_sha256"])
    labels = load_file(human_path)
    human = {split: [] for split in ("train", "calibration", "test")}
    for row in target["human"]:
        human[row["split"]].append(longest_run(labels[f"{row['key']}-labels"] == 0))
    windows = [(read_mel(args.rehearsal, row), editable_frames(row["first_lexical_s"]))
               for row in target["rehearsal"] if editable_frames(row["first_lexical_s"]) >= 8]
    if len(windows) < 5:
        raise ValueError("the timing fit requires five native rehearsal events")
    # Search the physical duration choices directly. Calibration selects tolerance around the
    # training optimum. The human test speaker and native playback panel are absent here.
    grid = [(step / 100, score_windows(windows, step / 100)) for step in range(60, 101, 2)]
    scores = [{"scale": scale, "train": quantile_error(values, human["train"]),
               "calibration": quantile_error(values, human["calibration"])}
              for scale, values in grid]
    minimum = min(row["train"] for row in scores)
    selected = min((row for row in scores if row["train"] <= minimum + 1),
                   key=lambda row: (row["calibration"], -row["scale"]))
    result = {"scope": "One-parameter duration fit from unpaired, contiguous human acoustic proxy frames",
              "targets_sha256": args.targets_sha256, "mel_source_sha256": target["mel_source_sha256"],
              "native_rehearsal": len(windows), "human_counts": {name: len(v) for name, v in human.items()},
              "human_duration_frames": human, "grid": scores, "selected_scale": selected["scale"]}
    args.out.mkdir(mode=0o700)
    (args.out / "fit.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


def render(args):
    from fit_breath_voicing import setup

    vocoder, _ = setup(args)
    fit_info = read_pinned_json(args.fit, args.fit_sha256)
    if fit_info["mel_source_sha256"] != args.mel_source_sha256:
        raise ValueError("the fit and render require the same mel feature definition")
    capture = read_pinned_json(args.capture / "summary.json", args.capture_sha256)
    verify(args.panel, capture["panel_sha256"])
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    rows = []
    scales = {"stock": 1., "fixed": FIXED_SCALE, "fitted": fit_info["selected_scale"]}
    activity = {arm: [] for arm in scales}
    for i, row in enumerate(capture["rows"]):
        mel = read_mel(args.capture, row, "cuda")
        prefix = editable_frames(row["first_lexical_s"])
        arms = {}
        for arm, scale in scales.items():
            adjusted = compress_prefix(mel, prefix, scale)
            removed = mel.shape[-1] - adjusted.shape[-1]
            if not torch.equal(adjusted[..., prefix - removed:], mel[..., prefix:]):
                raise ValueError("timing correction changed the protected transition or speech")
            torch.manual_seed(args.seed + i)
            audio, _ = vocoder.inference(adjusted, finalize=True)
            if audio.shape != (1, adjusted.shape[-1] * HOP) or not torch.isfinite(audio).all():
                raise ValueError("HiFT output did not match the corrected mel clock")
            values = audio[0].float().cpu().numpy() * .5
            peak = np.abs(values) > .6
            values[peak] = np.sign(values[peak]) * (.6 + .4 * np.tanh((np.abs(values[peak]) - .6) / .4))
            wav = args.out / f"{row['id']}-{arm}.wav"
            _wav(wav, (np.clip(values, -1, 1) * 32767).astype("<i2").tobytes())
            arms[arm] = {"wav_sha256": sha256(wav), "samples": len(values),
                         "removed_frames": removed}
            if prefix:
                measured = native_activity(adjusted, prefix - removed)
                arms[arm]["activity_frames"] = measured
                activity[arm].append(measured)
        if prefix == 0 and len({v["wav_sha256"] for v in arms.values()}) != 1:
            raise ValueError("unrelated controls must replay byte-identically")
        rows.append({"id": row["id"], "first_lexical_s": row["first_lexical_s"],
                     "editable_frames": prefix, "arms": arms})
        print(row["id"], flush=True)
    human = fit_info["human_duration_frames"]["test"]
    errors = {arm: quantile_error(values, human) for arm, values in activity.items()}
    result = {"scope": "Offline HiFT replay with timing restricted to the archived pre-word mel prefix",
              "capture_sha256": args.capture_sha256, "panel_sha256": capture["panel_sha256"],
              "fit_sha256": args.fit_sha256, "scales": scales,
              "test_speaker_quantile_error_frames": errors, "rows": rows}
    (args.out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True, dest="command")
    pilot = sub.add_parser("fit")
    for name in ("targets", "rehearsal", "out"):
        pilot.add_argument(f"--{name}", required=True, type=Path)
    pilot.add_argument("--targets-sha256", required=True)
    replay = sub.add_parser("render")
    for name in ("audit", "upstream", "model", "fit", "capture", "panel", "out"):
        replay.add_argument(f"--{name}", required=True, type=Path)
    for name in ("audit-sha256", "fit-sha256", "capture-sha256", "mel-source-sha256", "gpu"):
        replay.add_argument(f"--{name}", required=True)
    replay.add_argument("--memory-mib", type=int, required=True)
    replay.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    (fit if args.command == "fit" else render)(args)
