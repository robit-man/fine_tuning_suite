"""Learn a high-band E2 boundary correction from paired acoustic clocks."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json


FIRST_BAND = 60
BOUND = 1.25


def boundary_rows(mel, width):
    return np.arange(width - 1, mel.shape[1] - 1, width)


def predictors(mel, indices):
    previous, current, following = (mel[FIRST_BAND:, indices + offset].T for offset in (-1, 0, 1))
    excess = current - .5 * (previous + following)
    return np.stack((excess, np.broadcast_to(excess.mean(axis=1, keepdims=True), excess.shape),
                     (current + 7.) / 4., following - previous), axis=-1)


def target(mel, paired, indices):
    delta = (paired - mel)[FIRST_BAND:, indices].T
    # Favor paired frames that retain the same lower-band phonetic structure.
    lower_difference = abs((paired - mel)[:FIRST_BAND, indices]).mean(axis=0)
    return delta, np.exp(-lower_difference)


def guard(delta):
    return np.clip(delta, -BOUND, 0.)


def learn(data):
    x = np.concatenate([a.reshape(-1, a.shape[-1]) for a, _, _ in data])
    y = np.concatenate([guard(b).reshape(-1) for _, b, _ in data])
    weights = np.concatenate([np.repeat(w, b.shape[1]) for _, b, w in data])
    root = np.sqrt(weights)
    design = x * root[:, None]
    return np.linalg.solve(design.T @ design + np.eye(design.shape[1]) * 4., design.T @ (y * root))


def read_mels(root, receipt):
    inventories = {}
    for row in receipt["rows"]:
        path = root / row["mel"]
        if path.name != row["mel"] or digest(path) != row["mel_sha256"]:
            raise ValueError("The paired E2 mel evidence changed")
        mel = np.load(path, allow_pickle=False)
        if mel.shape != (80, row["samples"] // 480) or not np.isfinite(mel).all():
            raise ValueError("Expected finite native mels on the same utterance clock")
        utterance = inventories.setdefault(row["id"], {})
        if row["width"] in utterance:
            raise ValueError("Duplicate E2 mel width for one utterance")
        utterance[row["width"]] = mel
    return inventories


def score(expected, change):
    difference = change - expected
    return {"boundary_mae": float(abs(difference).mean()),
            "sample_mean_delta": float(change.mean()),
            "mean_excess_relative_to_teacher": float(np.maximum(difference, 0.).mean())}


def run(args):
    panel = read_pinned(args.panel, args.panel_sha256)
    receipt = read_pinned(args.renders, args.renders_sha256)
    if receipt["source_sha256"] != args.panel_sha256:
        raise ValueError("The paired E2 capture must use the frozen input panel")
    mels = read_mels(args.renders.parent, receipt)
    fitted, held = [], []
    if len(panel["rows"]) != len({r["script_sha256"] for r in panel["rows"]}):
        raise ValueError("Require distinct scripts in the fitting and development panel")
    for row in panel["rows"]:
        by_width = mels[row["id"]]
        for width, other in ((16, 20), (20, 16)):
            mel, paired = by_width[width], by_width[other]
            if mel.shape != paired.shape:
                raise ValueError("The two native E2 paths must preserve the same mel clock")
            indices = boundary_rows(mel, width)
            indices = indices[(indices + 1) % other != 0]
            if not indices.size:
                continue
            x = predictors(mel, indices)
            delta, weights = target(mel, paired, indices)
            if row["split"] == "train":
                fitted.append((x, delta, weights))
            else:
                held.append((row["id"], width, x, delta))
    if not fitted or not held:
        raise ValueError("Both fitting and unseen-script development mels are required")
    parameters = learn(fitted)
    rows = []
    for key, width, x, expected in held:
        arms = {"stock": score(expected, np.zeros_like(expected)),
                "interpolation": score(expected, guard(-x[..., 0])),
                "learned": score(expected, guard(x @ parameters))}
        rows.append({"id": key, "width": width, "frames": len(x), "arms": arms})
    report = {"scope": "Default-voice paired clock supervision on E2 mel features. Waveform evaluation is separate.",
              "panel_sha256": args.panel_sha256, "render_sha256": args.renders_sha256,
              "weights": parameters.tolist(), "first_band": FIRST_BAND, "maximum_attenuation": BOUND,
              "train_frames": sum(len(x) for x, _, _ in fitted), "development_frames": sum(row["frames"] for row in rows),
              "rows": rows}
    write_json(args.out, report)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("panel", "renders", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("panel", "renders"):
        cli.add_argument(f"--{name}-sha256", required=True)
    run(cli.parse_args())
