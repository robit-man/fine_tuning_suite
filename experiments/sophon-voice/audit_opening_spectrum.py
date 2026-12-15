"""Decompose cross-word opening correlation into additive contributions on exact PCM."""

from argparse import ArgumentParser
from itertools import combinations, pairwise
from pathlib import Path

import numpy as np
from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, words, write_json
from audit_opening_frames import similarities
from probe_startup_response import quiet_waveforms

EDGES = (0, 250, 1000, 2000, 4000, 8000, 12001)


def spectrum(rows, x):
    if x.shape != (len(rows), 960) or not np.isfinite(x).all():
        raise ValueError("Expected complete 40 ms windows")
    x = x - x.mean(1, keepdims=True)
    norm = np.linalg.norm(x, axis=1)
    ok = norm > 1e-5 * np.sqrt(x.shape[1])
    pairs = [(i, j) for i, j in combinations(np.flatnonzero(ok), 2) if rows[i]["first"] != rows[j]["first"]]
    if not pairs:
        raise ValueError("No supported different-word pairs")
    a, b = map(np.asarray, zip(*pairs, strict=True))
    frequencies = np.fft.rfftfreq(960, 1 / 24000)
    # Rectangular DFT on the exact scored interval. Weight the Nyquist bin once.
    coeff = np.fft.rfft(x, norm="ortho")
    coeff[:, 1:-1] *= np.sqrt(2)
    cross = (coeff[a] * coeff[b].conj()).real
    contributions = (cross / (norm[a] * norm[b])[:, None]).mean(0)
    corr = ((x[a] * x[b]).sum(1) / (norm[a] * norm[b])).mean()
    if not np.isclose(contributions.sum(), corr, atol=1e-10):
        raise ValueError("Incomplete spectral decomposition")
    result = []
    for lo, hi in pairwise(EDGES):
        band = (frequencies >= lo) & (frequencies < hi)
        power = (np.abs(coeff[:, band]) ** 2).sum(1) / 960
        result.append(
            {
                "from_hz": lo,
                "mean_correlation_contribution": float(contributions[band].sum()),
                "median_ac_dbfs": float(10 * np.log10(max(1e-18, np.median(power)))),
                "mean_cross_power": float(cross[:, band].sum(1).mean() / 960),
            }
        )
    return {
        "mean": float(corr),
        **similarities(rows, x, pcm=True),
        "bands": result,
        "peak_positive_bin_hz": round(frequencies[np.argmax(contributions)]),
        "mean_cross_power": float(cross.sum(1).mean() / 960),
    }


def rise_timing(waves):
    """Compare peak rises on a common clock. This does not locate the word itself."""
    if waves.ndim != 2 or waves.shape[1] != 2880 or not np.isfinite(waves).all():
        raise ValueError("Expected complete 120 ms windows")
    energy = (waves.reshape(len(waves), 24, 120) ** 2).mean(axis=2)
    levels = 10 * np.log10(np.maximum(1e-12, energy))
    changes = np.diff(levels, axis=1)[:, 6:22]
    return {
        "largest_rise_ms": (changes.argmax(axis=1) * 5 + 35).tolist(),
        "median_rise_db": float(np.median(changes.max(axis=1))),
        "median_5ms_db": np.median(levels, axis=0).tolist(),
    }


def run(args):
    p = args.root
    score = read_pinned(p / "decision.json", args.decision_sha256)
    plan = read_pinned(p / "plan.json", score["plan_sha256"])
    panel = read_pinned(p / "replay/renders.json", score["render_sha256"])
    fit = read_pinned(p / "fit/fit.json", panel["fit_sha256"])
    rows = {r["id"]: r for r in panel["rows"]}
    ids = score["arms"]["stock"]["profile"]["ids"]
    data = {}
    for arm in ("stock", "level", "joint"):
        clips = []
        for key in ids:
            row = rows[key]
            take = row["arms"][arm]
            wave = pcm16(p / "replay" / take["file"], take["sha256"])
            clips.append({"first": words(row["text"])[0], "id": key, "wave": wave})
        data[arm] = clips
    codes = read_pinned(p / "codes.json", plan["targets"])
    quiet = quiet_waveforms(Path(plan["corpus"]), plan["takes"], codes)
    data["synthetic"] = [
        {"id": r["id"], "first": r["text"][0], "wave": quiet[r["id"]]} for r in codes["rows"] if r["eligible"]
    ]
    parent = Path(plan["train"]["path"]).parent
    reg = read_pinned(parent / "registered-word-targets.json", plan["cadence"])
    human = read_pinned(parent / "human-clock/recognition/summary.json", reg["input_sha256"]["human"])
    refs = {r["native_reference"]: r for r in reg["qualified"] if r["anchors"][0]["word_index"] == 0}
    recordings = {r["parent"]: r for r in human["rows"]}
    for split, keys in fit["reference_ids"].items():
        clips = []
        for key in keys:
            ref = refs[key]
            r = recordings[ref["neutral"]]
            if r["speaker"] != plan["split"][split]:
                raise ValueError("Wrong human speaker")
            wave = pcm16(parent / "human-clock" / r["file"], r["hash"])
            clips.append({"id": key, "first": ref["anchors"][0]["word"], "wave": wave})
        data["human_" + split] = clips
    results = {}
    for i, (group, clips) in enumerate(data.items(), start=1):
        series = [spectrum(clips, np.stack([r["wave"][t : t + 960] for r in clips])) for t in (0, 960, 1920)]
        if group in score["arms"] and not np.isclose(series[0]["median"], score["arms"][group]["correlation"]):
            raise ValueError("Different comparison set")
        results[group] = {
            "ids": [r["id"] for r in clips],
            "windows": series,
            "timing": rise_timing(np.stack([r["wave"][:2880] for r in clips])),
        }
        print(f"{i}/{len(data)} {group}", flush=True)
    write_json(
        args.out,
        {
            "decision_sha256": args.decision_sha256,
            "code_sha256": digest(Path(__file__)),
            "starts_ms": [0, 40, 80],
            "groups": results,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("root", "out"):
        cli.add_argument("--" + name, required=True, type=Path)
    cli.add_argument("--decision-sha256", required=True)
    run(cli.parse_args())
