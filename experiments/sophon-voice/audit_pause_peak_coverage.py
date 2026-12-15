"""Account for every eligible low-frequency peak on the frozen detector clock."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path

import numpy as np
from audit_opening_breath import read_pinned, write_json
from audit_pause_context import energy, read_clip
from fit_pause_context import evidence, reference


def account(ref, low, selected):
    positions = np.flatnonzero(ref["target"])
    chosen = set(selected)
    records = []
    for site in np.unique(ref["sites"][positions]):
        indices = positions[ref["sites"][positions] == site]
        peak = int(indices[np.argmax(low[indices])])
        matched = sorted(chosen.intersection(indices.tolist()))
        power = 10 ** ((low[indices] - low[peak]) / 10)
        if not matched:
            relation = "missed_site"
        elif peak in matched:
            relation = "covered"
        elif peak > matched[-1]:
            relation = "after"
        elif peak < matched[0]:
            relation = "before"
        else:
            relation = "between"
        records.append(
            dict(
                site=int(site),
                peak_frame=peak,
                relation=relation,
                selected=matched,
                peak_dbfs=float(low[peak]),
                eligible=indices.tolist(),
                peak_minus_last_selected_ms=20 * (peak - matched[-1])
                if matched
                else None,
                selected_power_fraction=float(
                    power[np.isin(indices, matched)].sum() / power.sum()
                ),
            )
        )
    return records


def audit(root, pin, split):
    score = read_pinned(root / f"{split}-decision.json", pin)
    plan = read_pinned(root / "pause-plan.json", score["plan_sha256"])
    renders = read_pinned(root / split / "renders.json", score["render_sha256"])
    if (
        score["split"] != split
        or renders["split"] != split
        or score["fit_sha256"] != renders["fit_sha256"]
    ):
        raise ValueError("Unexpected detector replay")
    rows = []
    for info, decision, take in zip(
        evidence(plan, split), score["results"], renders["rows"], strict=True
    ):
        if (
            not info["id"] == decision["id"] == take["id"]
            or info["waveform_sha256"] != take["stock_sha256"]
            or take["selected"] != decision["selected"]
        ):
            raise ValueError("Changed source or selection")
        clip, wave = read_clip(Path(plan["capture"]), info)
        records = account(
            reference(clip, wave), energy(wave)["low"], decision["selected"]
        )
        if (
            sorted(j for r in records for j in r["selected"])
            != decision["target_positions"]
        ):
            raise ValueError("Changed eligible positions")
        rows.extend(dict(id=info["id"], **r) for r in records)
    if not rows or len(rows) != score["detection"]["sites"]:
        raise ValueError("Missing sites")
    return dict(
        split=split,
        score_sha256=pin,
        counts=Counter(r["relation"] for r in rows),
        mean_site_power_fraction=float(
            np.mean([r["selected_power_fraction"] for r in rows])
        ),
        clock="20 ms frames. First maximum per unvoiced low-dominant gap core. Relative to selected eligible frames at the same site.",
        rows=rows,
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--split", choices=("validation", "held"), required=True)
    cli.add_argument("--decision-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    write_json(args.out, audit(args.root, args.decision_sha256, args.split))
