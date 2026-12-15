"""Build paired high-band targets on the original frame clock, retaining uncertainty and speech guards."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from pathlib import Path

import audit_attack_phones as evidence
import capture_attack_mels
import numpy as np
from audit_burst_clock import MEASURES
from audit_opening_breath import digest, read_pinned, write_json
from audit_pause_context import energy
from capture_attack_phones import waveform


def references(groups):
    items = defaultdict(list)
    for source, group in groups.items():
        for row in group["observations"]:
            ref, native = row[source], row["native"]
            if not row["index"] or native["issues"] or ref["issues"]:
                continue
            delta = [native["measurements"]["0"][k] - ref["measurements"]["0"][k] for k in MEASURES]
            items[native["sha256"], row["index"]].append(
                (row["word"], row["initial"], native["first"]["sample_24k"], delta)
            )
    output = {}
    for key, rows in items.items():
        if len({r[:3] for r in rows}) != 1:
            raise ValueError("Repeated waveform has inconsistent anchors")
        output[key] = {
            "word": rows[0][0],
            "class": rows[0][1],
            "sample": rows[0][2],
            "paired_readings": len(rows),
            "excess_db": np.median([r[3] for r in rows], axis=0).tolist(),
        }
    return output


def guards(length, aligned, minimum, width):
    guard = np.zeros(length, dtype=bool)
    uncertain = np.zeros(length, dtype=bool)
    if aligned["status"] != "aligned":
        uncertain[:] = True
    for w in aligned["words"]:
        for j, phone in enumerate(w["phones"]):
            t = phone["sample_24k"] // 480
            if not 0 <= t < length:
                raise ValueError("Out-of-bounds phone")
            if not j and phone["posterior"] < minimum:
                uncertain[t] = True
            if phone["category"] in ("affricate", "fricative") and phone["posterior"] >= minimum:
                guard[max(0, t - width) : t + width + 1] = True
    return guard, uncertain


def targets(n, observations, masks, minimum):
    labels = np.zeros(n, dtype=bool)
    used = set()
    result = []
    for index, event in observations:
        frame = event["sample"] // 480
        if not 0 <= frame < n or index in used or not index:
            raise ValueError("Unexpected internal position")
        used.add(index)
        issues = []
        if event["class"] != "vowel":
            issues.append("consonant")
        if min(event["excess_db"]) < minimum:
            issues.append("insufficient_excess")
        issues.extend(k for k, v in masks.items() if v[frame])
        if not issues:
            labels[frame] = True
        result.append({**event, "index": index, "frame": frame, "excluded": issues})
    return labels, result


def load(root, plan):
    if (
        plan["kind"] != "attack_targets_v1"
        or plan["posterior"] != 0.5
        or plan["quiet_dbfs"] != -50
        or plan["minimum_excess_db"] != 3
        or plan["protection_frames"] != 1
    ):
        raise ValueError("Different supervision plan")
    native = read_pinned(root / "native/summary.json", plan["native"])
    if native["code_sha256"] != digest(Path(capture_attack_mels.__file__)):
        raise ValueError("Unverified native capture")
    registration = read_pinned(root / "native-plan.json", native["plan_sha256"])
    result = read_pinned(root / "audit.json", registration["phone_audit"])
    if not result["supports_followup"] or result["code_sha256"] != digest(Path(evidence.__file__)):
        raise ValueError("Missing acoustic evidence")
    _, lookup = evidence.inventory(root, result["aligned_sha256"])
    items = {s["sha256"]: (a, s) for (role, _), (a, s) in lookup.items() if role.startswith("native_")}
    if set(items) != {r["sha256"] for r in native["rows"]} or len(items) != len(native["rows"]):
        raise ValueError("Changed training membership")
    return items, native["rows"], references(result["groups"])


def run(args):
    plan = read_pinned(args.root / "target-plan.json", args.plan_sha256)
    items, rows, labels = load(args.root, plan)
    output = []
    counts = Counter()
    seen = 0
    for i, row in enumerate(rows, 1):
        key, n = row["sha256"], row["frames"]
        aligned, source = items[key]
        if row["family"] != source["family"] or n * 480 != source["samples"]:
            raise ValueError("Changed text or length")
        audio = waveform(source)
        guard, uncertain = guards(n, aligned, plan["posterior"], plan["protection_frames"])
        masks = {
            "frication": guard,
            "uncertain": uncertain,
            "quiet": energy(audio)["speech_band"] < plan["quiet_dbfs"],
        }
        examples = [(j, v) for (sha, j), v in labels.items() if sha == key]
        target, events = targets(n, examples, masks, plan["minimum_excess_db"])
        seen += len(events)
        masks["positive"] = target
        masks["paired"] = np.zeros(n, dtype=bool)
        masks["consonant"] = np.zeros(n, dtype=bool)
        masks["vowel"] = np.zeros(n, dtype=bool)
        for event in events:
            masks["paired"][event["frame"]] = True
            masks["vowel" if event["class"] == "vowel" else "consonant"][event["frame"]] = True
        counts.update({k: int(v.sum()) for k, v in masks.items()})
        output.append({**row, "events": events, "masks": {k: np.flatnonzero(v).tolist() for k, v in masks.items()}})
        if i % 10 == 0 or i == len(rows):
            print(f"{i}/{len(rows)}", flush=True)
    if seen != len(labels):
        raise ValueError("Missing training position")
    totals = {}
    for kind in ("vowel", "consonant", "positive"):
        included = [r for r in output if r["masks"][kind]]
        events = [e for row in included for e in row["events"] if e["frame"] in row["masks"][kind]]
        totals[kind] = {
            "families": len({r["family"] for r in included}),
            "recordings": len(included),
            "median_db": np.median([e["excess_db"] for e in events], axis=0).tolist() if events else None,
            "excluded": dict(Counter(reason for e in events for reason in e["excluded"])),
        }
    write_json(
        args.out,
        {
            "code_sha256": digest(Path(__file__)),
            "plan_sha256": args.plan_sha256,
            "metrics": MEASURES,
            "counts": dict(counts),
            "totals": totals,
            "positions": seen,
            "rows": output,
            "scope": plan["scope"],
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
