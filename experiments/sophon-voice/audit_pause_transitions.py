"""Measure changed word attacks on one set of stock anchors and verify continuous speech guards."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from admit_whisper_word_pairs import supported_words
from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, words, write_json
from audit_pause_context import FRAME, energy, read_clip, regions
from audit_word_onset_texture import local_band_power, measure
from fit_pause_context import evidence
from label_transition_context import index_by


def speech_losses(raw, new, speech, windows):
    baseline = energy(raw)["speech_band"]
    delta = baseline - energy(new)["speech_band"]
    events = []
    for _, _, a, b, _ in windows:
        if b - a != 16:
            continue
        indices = np.arange(a, b)
        keep = speech[a:b] & (baseline[a:b] >= -50) & (delta[a:b] > 2)
        if not keep.any():
            continue

        def isolated(wav, a=a, b=b):
            return energy(wav[a * FRAME : b * FRAME])["speech_band"]

        reflected = isolated(raw) - isolated(new)
        for i in indices[keep]:
            events.append(
                {
                    "frame": int(i),
                    "edge_distance": int(min(i - a, b - 1 - i)),
                    "original_dbfs": float(baseline[i]),
                    "loss_db": float(delta[i]),
                    "reflected_loss_db": float(reflected[i - a]),
                }
            )
    return events


def weighted_windows(audio, anchors):
    bands = local_band_power(audio)
    return {i: measure(audio, v["ctc"]["start_s"], v["ctc"]["end_s"], *bands) for i, v in anchors.items()}


def compare_anchors(waves, labels):
    measured = {k: weighted_windows(v, labels) for k, v in waves.items()}
    result = []
    for i, item in labels.items():
        a, b = [round(item["ctc"][k] * 24000) for k in ("start_s", "end_s")]
        lo = max(0, a - 720)
        hi = min(len(waves["stock"]), a + 1800, b)
        if hi <= lo or any(m[i] is None for m in measured.values()):
            continue
        result.append(
            {
                "index": i,
                "onset_s": item["ctc"]["start_s"],
                "scores": {name: m[i] for name, m in measured.items()},
                "changed": {
                    name: int(np.count_nonzero(w[lo:hi] != waves["stock"][lo:hi]))
                    for name, w in waves.items()
                    if name != "stock"
                },
            }
        )
    return result


def summarize(items, arm):
    windows = [v for r in items for v in r["anchors"]]
    if not windows:
        raise ValueError("No supported onsets")
    changes = {}
    for metric in ("high_band_peak_db", "high_band_delta_db", "pcm_step"):
        diffs = np.array([w["scores"][arm][metric] - w["scores"]["stock"][metric] for w in windows])
        changes[metric] = {
            "p01": float(np.percentile(diffs, 1)),
            "p99": float(np.percentile(diffs, 99)),
            "minimum": float(diffs.min()),
            "maximum": float(diffs.max()),
            "increased_3db": int((diffs >= 3).sum()) if metric.endswith("_db") else None,
        }
    return {
        "changed": sum(v["changed"][arm] > 0 for v in windows),
        "onsets": len(windows),
        "labeled": sum(r["supported"] for r in items),
        "words": sum(r["words"] for r in items),
        "losses_over_2db": sum(len(r["loss"][arm]) for r in items),
        "changes": changes,
    }


def load_arm(root, pin):
    decision = read_pinned(root / "validation-decision.json", pin)
    renders = read_pinned(root / "validation/renders.json", decision["render_sha256"])
    plan = read_pinned(root / "pause-plan.json", decision["plan_sha256"])
    if (
        renders["split"] != "validation"
        or renders["plan_sha256"] != decision["plan_sha256"]
        or renders["fit_sha256"] != decision["fit_sha256"]
        or plan["primary"] != "low"
        or len(renders["rows"]) != 32
    ):
        raise ValueError("Unverified comparison")
    return plan, renders["rows"], decision


def run(args):
    roots = {"isolated": args.root, "joined": args.root / "joined"}
    summary = read_pinned(args.root / "validation-summary.json", args.summary_sha256)
    pins = {"isolated": summary["decision_sha256"], "joined": args.joined_sha256}
    arms = {k: load_arm(path, pins[k]) for k, path in roots.items()}
    plan = arms["isolated"][0]
    other = arms["joined"][0]
    if (
        plan.get("joined")
        or not other.get("joined")
        or any(
            plan[k] != other[k] for k in ("detector_fit", "source_plan", "summary", "capture", "arms", "channels")
        )
    ):
        raise ValueError("Use the same detector, audio and acoustic arms")
    stock = args.root / "validation/native-stock"
    score = read_pinned(stock / "content-score.json", summary["word_pins"]["stock"])
    ctc = index_by(read_pinned(stock / "ctc/summary.json", score["ctc_sha256"])["rows"], "parent")
    whisper = index_by(read_pinned(stock / "whisper.json", score["whisper_sha256"])["rows"], "id")
    items = []
    for i, (record, case) in enumerate(zip(evidence(plan, "validation"), score["cases"], strict=True)):
        key = record["id"]
        clip, raw = read_clip(Path(plan["capture"]), record)
        _, _, speech = regions(clip["labels"], clip["sites"])
        checksum = record["waveform_sha256"]
        if (
            key != case["id"]
            or checksum != case["waveform_sha256"]
            or ctc[key]["hash"] != checksum
            or whisper[key]["input_sha256"] != checksum
        ):
            raise ValueError("Word clocks differ from original")
        labels = supported_words(case["text"], ctc[key], whisper[key])
        waves = {"stock": raw}
        loss = {}
        for name, root in roots.items():
            row = arms[name][1][i]
            take = row["arms"]["low"]
            if (
                key != row["id"]
                or row["stock_sha256"] != checksum
                or take["file"] != key + "-low.wav"
                or row["selected"] != arms["isolated"][1][i]["selected"]
            ):
                raise ValueError("Mismatched script, stock or selection")
            waves[name] = pcm16(root / "validation" / take["file"], take["sha256"])
            if len(waves[name]) != len(raw):
                raise ValueError("Changed length")
            loss[name] = speech_losses(raw, waves[name], speech, clip["windows"])
        items.append(
            {
                "id": key,
                "words": len(words(case["text"])),
                "supported": len(labels),
                "anchors": compare_anchors(waves, labels),
                "loss": loss,
            }
        )
        print(f"{i + 1}/32 {key}", flush=True)
    write_json(
        args.root / "transitions.json",
        {
            "code_sha256": digest(Path(__file__)),
            "decisions": pins,
            "clocks_sha256": args.summary_sha256,
            "results": {k: summarize(items, k) for k in arms},
            "scope": "Stock word clocks held fixed. Loss events over 2 dB in complete 16-frame emissions are diagnostic. The full-waveform guard is authoritative.",
            "items": items,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--summary-sha256", required=True)
    cli.add_argument("--joined-sha256", required=True)
    run(cli.parse_args())
