"""Locate low-frequency energy on consensus word gaps and compare incoming native features."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, words, write_json
from audit_opening_frames import similarities
from fit_emitted_pause_boundary import HOP, clock_labels

FRAME = 480


def regions(labels, sites):
    if len(labels) != len(sites) or len(labels) % 2:
        raise ValueError("Incomplete clock pair")
    pairs = sites.reshape(-1, 2)
    gap = (labels.reshape(-1, 2) == "gap").all(1) & (pairs[:, 0] == pairs[:, 1]) & (pairs[:, 0] >= 0)
    speech = (labels.reshape(-1, 2) == "speech").any(1)
    center = np.zeros_like(gap)
    center[1:-1] = (
        gap[:-2] & gap[1:-1] & gap[2:] & (pairs[:-2, 0] == pairs[1:-1, 0]) & (pairs[1:-1, 0] == pairs[2:, 0])
    )
    return gap, center, speech


def energy(wave):
    # 40 ms Hann windows centered at each 20 ms acoustic frame. No filtering of rendered PCM.
    x = wave[: len(wave) // FRAME * FRAME].astype(np.float64)
    x = np.lib.stride_tricks.sliding_window_view(np.pad(x, 240, mode="reflect"), 960)[::FRAME]
    window = np.hanning(960)
    spectrum = np.fft.rfft(x * window)
    power = np.abs(spectrum) ** 2 / (960 * window.dot(window))
    power[:, 1:-1] *= 2

    def db(values):
        return 10 * np.log10(np.maximum(1e-15, values))

    return {
        "rms": db(power.sum(1)),
        "low": db(power[:, 1:6].sum(1)),
        "speech_band": db(power[:, 6:161].sum(1)),
        "high": db(power[:, 161:].sum(1)),
        "peak_hz": (power[:, 1:].argmax(1) + 1) * 25,
    }


def summarize(frames):
    if not frames:
        return {"frames": 0}
    arrays = {k: np.concatenate([x[k] for x in frames]) for k in frames[0]}
    if not len(arrays["low"]):
        return {"frames": 0}
    stats = {"frames": len(arrays["low"]), "low_dominant": int((arrays["peak_hz"] <= 125).sum())}
    for key, x in arrays.items():
        stats[key] = np.percentile(x, [10, 50, 90]).tolist()
    return stats


def human(plan):
    folder = Path(plan["human_path"])
    reg = read_pinned(folder / "plan.json", plan["human_plan"])
    whisper = read_pinned(folder / "capture/summary.json", plan["human_scores"])
    if whisper["plan_sha256"] != plan["human_plan"] or whisper["ctc_sha256"] != reg["inputs"]["ctc"]:
        raise ValueError("Human clock mismatch")
    ctc = read_pinned(folder.parent / "human-clock/recognition/summary.json", whisper["ctc_sha256"])
    align = {r["parent"]: r for r in ctc["rows"]}
    items = []
    gaps = missing = 0
    for row, other in zip(reg["rows"], whisper["rows"], strict=True):
        key = row["parent"]
        checksum = row["playback"]["sha256"]
        if key != other["parent"] or checksum != other["sha256"] or checksum != align[key]["hash"]:
            raise ValueError("Changed reference")
        if other["status"] != "scored":
            missing += 1
            continue
        wave = pcm16(Path(row["path"]), checksum)
        ends = np.arange(1, len(wave) // FRAME * 2 + 1) * HOP
        labels, sites, _ = clock_labels(ends, words(row["annotation"]), align[key], other)
        _, center, _ = regions(labels, sites)
        if center.any():
            gaps += len(np.unique(sites[::2][center]))
            items.append({k: v[center] for k, v in energy(wave).items()})
    return {
        "recordings": len(reg["rows"]),
        "missing": missing,
        "contributors": len(items),
        "sites": gaps,
        "core": summarize(items),
    }


def read_clip(folder, row):
    key = row["id"]
    path = folder / (key + ".npz")
    if Path(key).name != key or digest(path) != row["sha256"]:
        raise ValueError("Different decoded features")
    with np.load(path) as f:
        clip = dict(f)
    wave = pcm16(Path(row["file"]), row["waveform_sha256"])
    if len(wave) != row["frames"] * FRAME or len(clip["pitch"]) != row["frames"]:
        raise ValueError("Different PCM clock")
    return clip, wave


def summarize_split(folder, rows):
    groups = {k: [] for k in ("core", "unvoiced_core", "gap", "speech", "start", "tail")}
    all_sites = core_sites = unvoiced_sites = 0
    first = []
    for row in rows:
        clip, wave = read_clip(folder, row)
        gap, core, speech = regions(clip["labels"], clip["sites"])
        sites = clip["sites"][::2]
        pitch = clip["pitch"]
        cold = core & (pitch <= 10)
        all_sites += len(np.unique(clip["sites"][clip["sites"] >= 0]))
        core_sites += len(np.unique(sites[core]))
        unvoiced_sites += len(np.unique(sites[cold]))
        bands = energy(wave)
        bands.update(pitch=pitch, low_mel=clip["mel"][:3].mean(0), upper_mel=clip["mel"][6:].mean(0))
        t = np.arange(len(core))
        # Last recognized speech plus 250 ms. Never train this tail as gap silence.
        tail = t > np.flatnonzero(speech)[-1] + 13
        for name, mask in zip(groups, (core, cold, gap, speech, t < 2, tail), strict=True):
            groups[name].append({k: x[mask] for k, x in bands.items()})
        first.append(
            {**{k: clip[k][:, :16].astype(np.float64) for k in ("mel", "features")}, "pcm": wave[: 16 * FRAME]}
        )
    variation = {}
    for name in first[0]:
        x = np.stack([r[name] for r in first])
        stride = 960 if name == "pcm" else 2
        values = []
        for offset in range(0, 8 * stride, stride):
            block = x[..., offset : offset + stride].reshape(len(x), -1)
            if name != "pcm":
                block = block - block.mean(axis=1, keepdims=True)
            values.append(similarities(rows, block, pcm=name == "pcm"))
        variation[name] = values
    return {
        "recordings": len(rows),
        "sites": all_sites,
        "core_sites": core_sites,
        "unvoiced_sites": unvoiced_sites,
        "first_40ms_windows": variation,
        **{k: summarize(v) for k, v in groups.items()},
    }


def run(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    folder = Path(plan["capture"])
    source = read_pinned(folder / "summary.json", plan["summary"])
    if source["plan_sha256"] != plan["source_plan"] or source["exact"] != 128:
        raise ValueError("Native replay incomplete")
    data = {"human": human(plan)}
    print("1/3 verified human reference", flush=True)
    for i, split in enumerate(("train", "validation"), 2):
        rows = [r for r in source["records"] if r["split"] == split]
        if len(rows) != {"train": 64, "validation": 32}[split]:
            raise ValueError("Unexpected split")
        data[split] = summarize_split(folder, rows)
        print(f"{i}/3 {split} verified", flush=True)
    write_json(
        args.out,
        {
            "plan_sha256": args.plan_sha256,
            "code_sha256": digest(Path(__file__)),
            "quantiles": [10, 50, 90],
            "groups": data,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
