"""Compare the same pickup and pause clocks across separate training interventions."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, write_json
from audit_pause_context import energy, read_clip
from fit_pause_context import evidence, reference

ARMS = ("stock", "half", "full", "pause")


def level(wave):
    return float(10 * np.log10(max(1e-15, np.mean(wave[:960] ** 2))))


def sites(labels, levels, spans):
    target, ids = labels["target"], labels["sites"]
    peaks = []
    for site in np.unique(ids[target]):
        if site < 0:
            raise ValueError("Unregistered gap")
        ix = np.flatnonzero(target & (ids == site))
        index = ix[levels["stock"][ix].argmax()]
        seconds = float((index + 0.5) * 0.02)
        left = [w["word"] for w in spans if w["end_s"] <= seconds]
        right = [w["word"] for w in spans if w["start_s"] >= seconds]
        peaks.append(
            {
                "site": int(site),
                "frames": ix.tolist(),
                "peak_s": seconds,
                "preceding_ctc": left[-1] if left else None,
                "following_ctc": right[0] if right else None,
                "peak_dbfs": {k: float(v[ix].max()) for k, v in levels.items()},
                "at_stock_peak": {k: float(v[index]) for k, v in levels.items()},
            }
        )
    return peaks


def summarize(rows):
    all_sites = [s for r in rows for s in r["sites"]]
    result = {}
    for k in ARMS:
        opening = [r["opening"][k] for r in rows]
        opening_change = np.array(
            [r["opening"]["stock"] - r["opening"][k] for r in rows]
        )
        peak = np.array(
            [s["peak_dbfs"]["stock"] - s["peak_dbfs"][k] for s in all_sites]
        )
        values = np.array([v for r in rows for v in r["levels"][k]])
        original = np.array([v for r in rows for v in r["levels"]["stock"]])
        if not len(values) or not len(peak):
            raise ValueError("Missing eligible positions")
        result[k] = {
            "opening_median": float(np.median(opening)),
            "max_opening_change": float(np.max(abs(opening_change))),
            "openings_reduced_6db": int((opening_change >= 6).sum()),
            "frames": len(values),
            "sites": len(peak),
            "peak_reduced_3db": int((peak >= 3).sum()),
            "peak_increased_3db": int((peak <= -3).sum()),
            "peak_median_drop": float(np.median(peak)),
            "power_drop": float(
                10
                * np.log10(np.sum(10 ** (original / 10)) / np.sum(10 ** (values / 10)))
            ),
        }
    return result


def run(args):
    settings = read_pinned(args.plan, args.plan_sha256)
    root = args.plan.parent
    plan = read_pinned(root / "replay-plan.json", settings["replay"])
    earlier = Path(settings["pause"])
    groups = {}
    for split, pins in settings["sets"].items():
        rows = []
        old = read_pinned(earlier / (split + "-decision.json"), pins["decision"])
        pause = read_pinned(earlier / split / "renders.json", old["render_sha256"])
        current = read_pinned(root / split / "renders.json", pins["renders"])
        ctc = read_pinned(root / split / "native-stock/ctc/summary.json", pins["ctc"])
        for r, other, clock, item in zip(
            current["rows"],
            pause["rows"],
            ctc["rows"],
            evidence(plan, split),
            strict=True,
        ):
            key = r["id"]
            if (
                len({key, other["id"], clock["parent"], item["id"]}) != 1
                or len(
                    {
                        r["stock_sha256"],
                        other["stock_sha256"],
                        clock["hash"],
                        item["waveform_sha256"],
                    }
                )
                != 1
                or current["plan_sha256"] != settings["replay"]
                or Path(key).name != key
            ):
                raise ValueError("Mismatched baseline")
            clip, wave = read_clip(Path(plan["capture"]), item)
            ref = reference(clip, wave)
            waves = {"stock": wave}
            for k in ARMS[1:]:
                src, arm, folder = (
                    (other, "low", earlier) if k == "pause" else (r, k, root)
                )
                info = src["arms"][arm]
                if info["file"] != f"{key}-{arm}.wav":
                    raise ValueError("Unverified comparison")
                x = pcm16(folder / split / info["file"], info["sha256"])
                if len(x) != len(wave):
                    raise ValueError("Changed sample clock")
                waves[k] = x
            opening = {k: level(v) for k, v in waves.items()}
            levels = {k: energy(v)["low"] for k, v in waves.items()}
            targets = sites(ref, levels, clock["word_spans"])
            rows.append(
                {
                    "id": key,
                    "opening": opening,
                    "sites": targets,
                    "levels": {k: v[ref["target"]].tolist() for k, v in levels.items()},
                }
            )
        summary = summarize(rows)
        if (
            summary["stock"]["sites"] != old["arms"]["low"]["target_sites"]
            or summary["pause"]["peak_reduced_3db"]
            != old["arms"]["low"]["quieter_peaks"]
            or not np.isclose(
                summary["pause"]["power_drop"], old["arms"]["low"]["power_drop_db"]
            )
        ):
            raise ValueError("Prior pause study did not reproduce")
        print(split, summary, flush=True)
        groups[split] = {"summary": summary, "rows": rows}
    write_json(
        args.out,
        {
            "code_sha256": digest(Path(__file__)),
            "plan_sha256": args.plan_sha256,
            "scope": settings["scope"],
            "groups": groups,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
