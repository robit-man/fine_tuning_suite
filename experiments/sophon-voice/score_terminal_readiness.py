"""Check the complete 3-arm response, including residual energy and unaligned holds."""

from argparse import ArgumentParser
from itertools import groupby
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from score_punctuation_advance import ARMS


def longest_hold(row):
    cursor = row["text_alignment"]["pre_step_cursors"]
    if not cursor or len(cursor) != row["latent_shape"][0] or cursor != sorted(cursor):
        raise ValueError("Incomplete or nonmonotonic emitted cursor trace")
    return max(len(list(group)) for _, group in groupby(cursor))


def compare(rows, plan):
    plain = [r for r in rows if not r["terminal_cue"]]
    if not plain or not any(r["terminal_cue"] for r in rows):
        raise ValueError("Require plain endings and intentional final cues")
    assessment = {}
    for arm in ("stock", "candidate"):
        timed = [r for r in plain if r[arm]["active_s"] is not None]
        assessment[arm] = {
            "measurable": len(timed),
            "active_s": sum(r[arm]["active_s"] for r in timed),
            "long": [r["id"] for r in timed if r[arm]["active_s"] > plan["max_unmarked_activity_s"]],
            "stalls": [r["id"] for r in plain if r[arm]["max_dwell"] >= plan["stall_frames"]],
        }
    shared = [r for r in plain if all(r[a]["active_s"] is not None for a in ("stock", "candidate"))]
    for a, values in assessment.items():
        values["paired_active_s"] = sum(r[a]["active_s"] for r in shared)
        for k in ("stalls", "long"):
            values[k + "_count"] = len(values[k])
    lost = [r["id"] for r in plain if r["stock"]["active_s"] is not None and r["candidate"]["active_s"] is None]
    increases = [
        r["id"]
        for r in shared
        if r["candidate"]["active_s"] - r["stock"]["active_s"] >= plan["max_added_activity_s"] - 1e-9
    ]
    mismatched = [r["id"] for r in rows if not r["exact_original"]]
    checks = {
        "reproduce_originals": not mismatched,
        "no_lost_endpoints": not lost,
        "no_long_unmarked_tails": not assessment["candidate"]["long"],
        "no_new_activity": not increases,
        "no_unmarked_stalls": not assessment["candidate"]["stalls"],
    }
    return dict(
        assessment,
        plain=len(plain),
        paired=len(shared),
        lost=lost,
        increased=increases,
        mismatched_controls=mismatched,
        gates=checks,
    )


def run(args):
    root = args.root
    out = root / "score"
    plan = read_pinned(root / "decision-plan.json", args.plan_sha256)
    table = read_pinned(out / "qualification.json", args.score_sha256)
    pairs = read_pinned(out / "paired-input.json", table["source_sha256"]["pairs"])
    if pairs["panel_sha256"] != plan["panel_sha256"] or pairs["fit_sha256"] != plan["fit_sha256"]:
        raise ValueError("Mismatched panel or fitted controller")
    panel = read_pinned(root / "held-panel.json", plan["panel_sha256"])
    fit = read_pinned(root / "fit.json", plan["fit_sha256"])
    originals = []
    for folder, pins in zip(args.control, plan["controls"], strict=True):
        source = read_pinned(folder / "source.json", pins["source"])
        if source["voice_sha256"] != fit["voice_sha256"] or source["arm"] != "stock":
            raise ValueError("Require the original voice for both controls")
        originals.extend(read_pinned(folder / "summary.json", pins["summary"])["rows"])
    captures = {}
    for arm in ARMS:
        pins = pairs["captures"][arm]
        source = read_pinned(root / arm / "source.json", pins["source_sha256"])
        if (
            source["voice_sha256"] != fit["voice_sha256"]
            or source["arm"] != arm
            or source["punctuation_fit_sha256"] != plan["fit_sha256"]
            or source["panel_sha256"] != plan["panel_sha256"]
        ):
            raise ValueError("Changed controller or original capture")
        captures[arm] = read_pinned(root / arm / "summary.json", pins["summary_sha256"])["rows"]
    rows = []
    for i, (expected, control, case) in enumerate(zip(panel, originals, table["cases"], strict=True)):
        key = case["id"]
        if expected != [key, control["language"], control["tagged_text"]] or key != control["id"]:
            raise ValueError("Different script or order")
        row = {"id": key, "terminal_cue": case["terminal_cue"]}
        for arm in ARMS:
            record = captures[arm][i]
            take = case["arms"][arm]
            if (
                record["id"] != key
                or take["sha256"] != record["waveform_sha256"]
                or take["sha256"] != digest(out / take["file"])
                or not record["native_replay_exact"]
            ):
                raise ValueError("Changed waveform for paired score")
            row[arm] = {
                "active_s": take["post_word"]["active_s"] if take["post_word"] else None,
                "max_dwell": longest_hold(record),
                "duration": take["duration_s"],
                "applied": take["active_frames"],
            }
        row["exact_original"] = all(
            control[k] == captures["stock"][i][k] for k in ("latent_sha256", "waveform_sha256")
        )
        rows.append(row)
    result = compare(rows, plan)
    result["gates"].update(table["diagnostic_gates"])
    if set(result["gates"]) != set(plan["gates"]):
        raise ValueError("Different diagnostic gates")
    result.update(
        pass_count=sum(result["gates"].values()),
        gate_count=len(plan["gates"]),
        passes=all(result["gates"].values()),
        rows=rows,
        plan_sha256=args.plan_sha256,
        score_sha256=args.score_sha256,
    )
    write_json(out / "endings.json", result)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--control", type=Path, action="append", required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--score-sha256", required=True)
    run(parser.parse_args())
