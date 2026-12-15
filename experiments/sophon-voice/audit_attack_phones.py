"""Check first-phone high-band energy on source-matched training recordings."""

from argparse import ArgumentParser
from collections import Counter
from functools import lru_cache
from pathlib import Path

import align_attack_phones as align
import audit_burst_contrasts as contrasts
import capture_attack_phones as capture
import numpy as np
from audit_burst_clock import MEASURES
from audit_opening_breath import digest, read_pinned, write_json

OFFSETS = (-40, -20, 0, 20, 40)


def power(audio, sample, width):
    if sample < width // 2 or sample + width // 2 > len(audio):
        return None
    frame = audio[sample - width // 2 : sample + width // 2]
    window = np.hanning(width)
    scale = 2.0 / (width * window.dot(window))
    bins = np.abs(np.fft.rfft(frame * window)) ** 2 * scale
    a, b, c = (f * width // 24000 for f in (250, 4000, 10000))
    return float(bins[a:b].sum()), float(bins[b : c + 1].sum())


def measure(audio, sample):
    context = power(audio, sample, 4800)
    if context is None or context[0] <= 1e-15:
        return None
    out = {}
    for ms in OFFSETS:
        frame = power(audio, sample + ms * 24, 480)
        if frame is None or min(frame) <= 1e-15:
            out[ms] = None
            continue
        speech, high = frame
        out[ms] = {
            "high_over_context": float(10 * np.log10(high / context[0])),
            "high_over_frame": float(10 * np.log10(high / speech)),
            "speech_dbfs": float(10 * np.log10(speech)),
            "high_dbfs": float(10 * np.log10(high)),
        }
    return out


def summarize(rows, source, before, offset):
    relevant = []
    for row in rows:
        if any(row[k]["issues"] or not row[k]["measurements"][offset] for k in (source, "native")):
            continue
        relevant.append(
            {**row, source: row[source]["measurements"][offset], "native": row["native"]["measurements"][offset]}
        )
    mixed = {x["pair"] for x in relevant if x["index"] and x["initial"] == "vowel"} & {
        x["pair"] for x in relevant if x["index"] and x["initial"] not in ("vowel", "unknown")
    }
    result = (
        contrasts.compare(relevant, source, MEASURES)
        if mixed
        else {"majority": False, "families": 0, "both_higher": 0, "medians": {}, "usable": 0}
    )
    result.update(
        original_families=before,
        supported=len(relevant),
        missing_positions=len(rows) - len(relevant),
        passes=result["majority"] and result["families"] * 2 >= before,
    )
    return result


def inventory(root, aligned_sha256):
    aligned = read_pinned(root / "aligned.json", aligned_sha256)
    plan, spec = align.evidence(root, aligned["capture_sha256"])
    if (
        digest(Path(align.__file__)) != aligned["code_sha256"]
        or digest(Path(align.ctc.__file__)) != aligned["alignment_code_sha256"]
        or plan["minimum_posterior"] != 0.5
        or plan["primary"] != "20ms window centered at first phone peak"
    ):
        raise ValueError("Unregistered phone alignment")
    rows = {}
    for a, s in zip(aligned["rows"], spec["rows"], strict=True):
        key = s["role"], s["key"]
        if key in rows or any(a[k] != s[k] for k in ("role", "key", "sha256")):
            raise ValueError("Different audio membership")
        rows[key] = a, s
    return plan, rows


def analyze(records, source, lookup, pairs, threshold):
    @lru_cache(maxsize=12)
    def audio(role, key):
        return capture.waveform(lookup[role, key][1])

    result = []
    for n, r in enumerate(records, 1):
        i = r["index"]
        row = {k: r[k] for k in ("pair", "family", "word", "initial", "index")}
        if source == "provider":
            keys = {"provider": pairs[r["pair"]]["provider"]["id"], "native": r["pair"]}
        else:
            keys = {"human": r["pair"], "native": r["family"]}
        for side, key in keys.items():
            role = side if side == source else "native_" + source
            aligned, info = lookup[role, key]
            if info["family"] != r["family"]:
                raise ValueError("Pair family changed")
            event = {"key": key, "sha256": info["sha256"], "issues": [], "measurements": None}
            row[side] = event
            if aligned["status"] != "aligned":
                event["issues"].append(aligned["status"])
                continue
            label = aligned["words"][i]
            if label["word"] != r["word"] or label["index"] != i:
                raise ValueError("Inconsistent word index")
            first = label["phones"][0]
            event["first"] = first
            event["previous"] = aligned["words"][i - 1]["phones"][-1] if i else None
            if first["posterior"] < threshold:
                event["issues"].append("low_posterior")
            if r["initial"] == "unknown" or r["initial"] != first["category"]:
                event["issues"].append("uncertain_class")
            event["measurements"] = measure(audio(role, key), first["sample_24k"])
            if event["measurements"] is None:
                event["issues"].append("context")
            elif event["measurements"][0] is None:
                event["issues"].append("unmeasurable")
        result.append(row)
        if n % 50 == 0 or n == len(records):
            print(f"{source} {n}/{len(records)}", flush=True)
    return result


def run(args):
    plan, lookup = inventory(args.root, args.aligned_sha256)
    levels, _, _, _, pairs, _ = capture.sources(plan)
    base = Path(plan["burst"]) / "repro"
    parent = read_pinned(base / "clock.json", plan["clock_sha256"])
    previous = read_pinned(base / "controls.json", parent["controls_sha256"])
    groups = {}
    for source, data in levels.items():
        rows = analyze(data["observations"], source, lookup, pairs, plan["minimum_posterior"])
        before = previous["groups"][source]["families"]
        groups[source] = {
            "observations": rows,
            "issues": {
                role: dict(Counter(i for row in rows for i in row[role]["issues"])) for role in ("native", source)
            },
            "summary": {ms: summarize(rows, source, before, ms) for ms in OFFSETS},
        }
    write_json(
        args.out,
        {
            "scope": "Training only. Center 20 ms window on the first phone peak. Independent local reference in a full 200 ms window. Offsets and prior phones are diagnostic. Peak emissions can differ from physical transitions.",
            "aligned_sha256": args.aligned_sha256,
            "code_sha256": digest(Path(__file__)),
            "compare_sha256": digest(Path(contrasts.__file__)),
            "metrics": MEASURES,
            "groups": groups,
            "supports_followup": all(g["summary"][0]["passes"] for g in groups.values()),
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--aligned-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
