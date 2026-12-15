"""Decompose the fixed active-speech guard without changing its spectrum or decision."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from audit_chunk_seams import pcm16
from audit_opening_breath import digest, write_json
from audit_pause_context import FRAME, energy, read_clip, regions
from audit_pause_transitions import load_arm
from fit_pause_context import evidence

BINS = {
    "25-125": (1, 6),
    "150-225": (6, 10),
    "250-1000": (10, 41),
    "1025-4000": (41, 161),
    "4025-12000": (161, 481),
}
GUARD = ("150-225", "250-1000", "1025-4000")


def db(x):
    return 10 * np.log10(np.maximum(1e-15, x))


def bands(wave):
    x = wave[: len(wave) // FRAME * FRAME].astype(np.float64)
    blocks = np.lib.stride_tricks.sliding_window_view(np.pad(x, FRAME // 2, mode="reflect"), 2 * FRAME)[::FRAME]
    window = np.hanning(2 * FRAME)
    power = np.abs(np.fft.rfft(blocks * window)) ** 2 / (len(window) * window.dot(window))
    power[:, 1:-1] *= 2
    parts = {k: power[:, a:b].sum(1) for k, (a, b) in BINS.items()}
    parts["guard"] = sum(parts[k] for k in GUARD)
    parts["full"] = power.sum(1)
    original = energy(wave)
    for k, name in (("guard", "speech_band"), ("full", "rms"), ("25-125", "low"), ("4025-12000", "high")):
        np.testing.assert_allclose(db(parts[k]), original[name], atol=1e-9, rtol=0)
    return parts


def describe(before, after, i):
    loss = before["guard"][i] - after["guard"][i]
    return {
        "stock_dbfs": {k: float(db(v[i])) for k, v in before.items()},
        "loss_db": {k: float(db(v[i]) - db(after[k][i])) for k, v in before.items()},
        # Negative shares indicate a band that gained energy while the total fell.
        "fraction_of_lost_power": {k: float((before[k][i] - after[k][i]) / loss) for k in GUARD}
        if loss > 0
        else None,
    }


def evaluate(root, pin):
    plan, rows, decision = load_arm(root, pin)
    results = {}
    for name in ("low", "wide"):
        all_drops = []
        events = []
        for record, row in zip(evidence(plan, "validation"), rows, strict=True):
            key = record["id"]
            take = row["arms"][name]
            if (
                row["id"] != key
                or row["stock_sha256"] != record["waveform_sha256"]
                or take["file"] != f"{key}-{name}.wav"
            ):
                raise ValueError("Mismatched render")
            clip, raw = read_clip(Path(plan["capture"]), record)
            new = pcm16(root / "validation" / take["file"], take["sha256"])
            if len(new) != len(raw):
                raise ValueError("Changed sample clock")
            _, _, speech = regions(clip["labels"], clip["sites"])
            before, after = bands(raw), bands(new)
            active = speech & (energy(raw)["speech_band"] >= -50)
            drops = {k: db(v) - db(after[k]) for k, v in before.items()}
            all_drops.append({k: v[active] for k, v in drops.items()})
            for i in np.flatnonzero(active & (drops["guard"] > 2)):
                events.append(
                    {
                        "id": key,
                        "frame": int(i),
                        "time_s": (int(i) + 0.5) * 0.02,
                        "selected": int(i) in row["selected"],
                        **describe(before, after, i),
                    }
                )
        merged = {k: np.concatenate([v[k] for v in all_drops]) for k in all_drops[0]}
        expected = decision["arms"][name]
        guard = merged["guard"]
        if (
            len(guard) != expected["active_speech"]
            or (guard > 6).sum() != expected["active_losses_above_6"]
            or abs(float(guard.max()) - expected["worst_active_loss_db"]) > 1e-9
        ):
            raise ValueError("Failed to reproduce active speech decision")
        results[name] = {
            "active": len(guard),
            "absolute_change_p99_db": {k: float(np.percentile(abs(v), 99)) for k, v in merged.items()},
            "loss_events_over_2db": sorted(events, key=lambda v: -v["loss_db"]["guard"]),
        }
    return results


def run(args):
    write_json(
        args.root / "bands.json",
        {
            "code_sha256": digest(Path(__file__)),
            "scope": "Validation only. Inclusive 25 Hz bin centers in the original 40 ms Hann window. Spectral overlap prevents phonetic or causal attribution.",
            "decisions": {"isolated": args.isolated_sha256, "joined": args.joined_sha256},
            "isolated": evaluate(args.root, args.isolated_sha256),
            "joined": evaluate(args.root / "joined", args.joined_sha256),
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--isolated-sha256", required=True)
    cli.add_argument("--joined-sha256", required=True)
    run(cli.parse_args())
