"""Measure audio after aligned final words even when the first word is unaligned."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from admit_whisper_word_pairs import supported_words
from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, words, write_json
from audit_terminal_lead import prefix
from score_terminal_readiness import longest_hold

ARMS = ("stock", "candidate")


def first_change(original, candidate, row):
    """Time the first changed or missing sample against both final word clocks."""
    common = prefix(original, candidate)
    if common == len(original) == len(candidate):
        return None
    ends = [row[k]["activity"] for k in ARMS]
    clearance = None
    if all(end is not None for end in ends):
        clearance = common - round(max(end["last_end_s"] for end in ends) * 24000)
    return {"identical_samples": common, "clearance_samples": clearance}


def activity(samples, text, intervals):
    last = intervals.get(len(words(text)) - 1)
    if last is None:
        return None
    end = max(last["ctc"]["end_s"], last["whisper"][1])
    start = min(len(samples), round((end + 0.25) * 24000))
    tail = samples[start:]
    complete = tail[: len(tail) // 480 * 480].reshape(-1, 480)
    if not np.isfinite(tail).all() or end < 0 or end > len(samples) / 24000 + 0.02:
        raise ValueError("Invalid final timing or waveform")
    db = 10 * np.log10(
        np.maximum(np.mean(complete.astype(np.float64) ** 2, axis=1), 1e-12)
    )
    active = np.flatnonzero(db > -50)
    return {
        "first_supported": 0 in intervals,
        "last_end_s": end,
        "start_sample": start,
        "complete_frames": len(complete),
        "active_frames": active.tolist(),
        "active_s": len(active) * 0.02,
        "peak_dbfs": float(db.max()) if len(db) else None,
    }


def summarize(rows):
    plain = [r for r in rows if not r["terminal_cue"]]
    paired = [r for r in plain if all(r[k]["activity"] is not None for k in ARMS)]
    if not paired or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Missing paired endings or repeated ids")

    def arm(key):
        supported = [r for r in plain if r[key]["activity"] is not None]
        added = [r for r in supported if not r[key]["activity"]["first_supported"]]

        def total(group):
            return round(sum(r[key]["activity"]["active_s"] for r in group), 3)

        return {
            "supported": len(supported),
            "added": len(added),
            "added_active_s": total(added),
            "paired_active_s": total(paired),
            "long": [
                r["id"] for r in supported if r[key]["activity"]["active_s"] > 0.5
            ],
            "missing": [r["id"] for r in plain if r[key]["activity"] is None],
        }

    return {
        "cases": len(rows),
        "unmarked_endings": len(plain),
        "paired": len(paired),
        **{k: arm(k) for k in ARMS},
    }


def index(records, key):
    lookup = {r[key]: r for r in records}
    if len(lookup) != len(records):
        raise ValueError("Duplicate waveform in word-clock inventory")
    return lookup


def run(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    root = Path(plan["prefix"])
    source = root / "score"
    qualification = read_pinned(source / "qualification.json", plan["qualification"])
    pins = qualification["source_sha256"]
    inputs = read_pinned(source / "paired-input.json", pins["pairs"])
    ctc = read_pinned(source / "ctc/summary.json", pins["ctc"])
    whisper = read_pinned(source / "whisper.json", pins["whisper"])
    if (
        ctc["device"] != "cpu"
        or whisper["device"] != "cpu"
        or whisper["temperature_fallback"]
    ):
        raise ValueError("Changed word clocks")
    a = index(ctc["rows"], "hash")
    b = index(whisper["rows"], "input_sha256")
    if a.keys() != b.keys():
        raise ValueError("Mismatched recognition samples")
    logs = {
        k: index(
            read_pinned(
                root / k / "summary.json", inputs["captures"][k]["summary_sha256"]
            )["rows"],
            "id",
        )
        for k in ARMS
    }
    rows = []
    for case in qualification["cases"]:
        row = {k: case[k] for k in ("id", "terminal_cue", "text")}
        waves = {}
        for key in ARMS:
            record = logs[key].pop(row["id"])
            take = case["arms"][key]
            pin = take["sha256"]
            if (
                pin != record["waveform_sha256"]
                or not record["native_replay_exact"]
                or a[pin]["file"] != take["file"]
                or b[pin]["reference"] != row["text"]
            ):
                raise ValueError("Changed transcript or acoustic record")
            x = pcm16(source / take["file"], pin)
            waves[key] = x
            intervals = supported_words(row["text"], a[pin], b[pin])
            measured = activity(x, row["text"], intervals)
            if (take["post_word"] is not None) != (
                measured is not None and measured["first_supported"]
            ):
                raise ValueError("Inconsistent prior coverage")
            row[key] = {
                "sha256": pin,
                "duration_s": len(x) / 24000,
                "max_dwell": longest_hold(record),
                "activity": measured,
            }
        row["first_change"] = first_change(waves["stock"], waves["candidate"], row)
        rows.append(row)
    if any(logs.values()) or not rows:
        raise ValueError("Incomplete captures")
    write_json(
        args.out,
        {
            "code_sha256": digest(Path(__file__)),
            "plan_sha256": args.plan_sha256,
            "scope": plan["scope"],
            "summary": summarize(rows),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
