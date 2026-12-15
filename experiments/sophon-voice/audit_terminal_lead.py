"""Measure how early an advance decision can change a completed native waveform."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from audit_chunk_seams import pcm16
from audit_opening_breath import digest, read_pinned, write_json
from label_transition_context import index_by
from prepare_talker_codec_alignment import emitted_codes


def prefix(a, b):
    n = min(len(a), len(b))
    differences = np.flatnonzero(a[:n] != b[:n])
    return int(differences[0]) if len(differences) else n


def compare(a, b, step, end):
    if step < 0 or end <= 0 or max(len(a), len(b)) < end * 24000:
        raise ValueError("Invalid decoder or word clock")
    tick = emitted_codes(step) * 960
    common = prefix(a, b)
    return {
        "step": step,
        "tick_sample": tick,
        "identical_samples": common,
        "lead_samples": tick - common,
        "clearance_samples": common - round(end * 24000),
    }


def run(args):
    p = read_pinned(args.plan, args.plan_sha256)
    root = args.plan.parent
    pairs = Path(p["pairs"])
    training = read_pinned(pairs / "pairs.json", p["pairs_sha256"])
    clocks = read_pinned(pairs / "results.json", p["clocks_sha256"])
    if clocks["pairs_sha256"] != p["pairs_sha256"]:
        raise ValueError("Mixed word inventories")
    fit = read_pinned(root / "fit.json", p["fit_sha256"])
    examples = index_by([r for r in training["rows"] if r["split"] == "train"], "id")
    times = index_by([r for r in clocks["rows"] if r["split"] == "train"], "id")
    decisions = index_by(fit["train"]["rows"], "id")
    if examples.keys() != decisions.keys() or times.keys() != examples.keys():
        raise ValueError("Training population changed")
    chosen = [k for k, r in decisions.items() if r["exit_ready_s"] is not None]
    panel = read_pinned(root / "held-panel.json", p["panel_sha256"])
    if panel != [[k, "en", examples[k]["text"]] for k in chosen]:
        raise ValueError("Expected all and only the predicted training interventions")
    captures = {}
    for arm, pins in p["captures"].items():
        summary = read_pinned(root / arm / "summary.json", pins["summary"])
        source = read_pinned(root / arm / "source.json", pins["source"])
        if (
            source["panel_sha256"] != p["panel_sha256"]
            or source["voice_sha256"] != fit["voice_sha256"]
            or source["arm"] != arm
            or source["punctuation_fit_sha256"] != p["fit_sha256"]
            or not summary["completed"] == summary["replay_exact"] == len(panel)
        ):
            raise ValueError("Changed original voice or intervention")
        captures[arm] = index_by(summary["rows"], "id")
    rows = []
    for k in chosen:
        ref = examples[k]
        original = pcm16(
            pairs / "audio" / (k + "-native.wav"), ref["native"]["ctc"]["hash"]
        )
        waves = {}
        for arm, items in captures.items():
            r = items[k]
            if (
                r["tagged_text"] != ref["text"]
                or not r["native_replay_exact"]
                or r["waveform_sha256"] != r["replay_sha256"]
            ):
                raise ValueError("Changed recording")
            waves[arm] = pcm16(root / arm / (k + ".wav"), r["waveform_sha256"])
        stock = waves["stock"]
        if not np.array_equal(waves["zero"], stock):
            raise ValueError("Zero strength changed speech")
        actions = captures["candidate"][k]["punctuation_advance_frames"]
        if not actions or not np.isclose(
            emitted_codes(actions[0]) * 0.04,
            decisions[k]["exit_ready_s"],
            atol=1e-8,
            rtol=0,
        ):
            raise ValueError("Different predicted and observed decision frame")
        end = decisions[k]["word_end_s"]
        if times[k]["native"] is not None:
            end = max(end, times[k]["native"]["last_end_s"])
        candidate = waves["candidate"]
        record = compare(stock, candidate, actions[0], end)
        if np.array_equal(stock, candidate):
            record.update(lead_samples=None, clearance_samples=None)
        match = prefix(original, stock)
        rows.append(
            {
                **record,
                "id": k,
                "last_end_s": end,
                "archive_exact": np.array_equal(stock, original),
                "archive_identical_samples": match,
                "archive_through_word": match >= round(end * 24000),
                "original_s": len(stock) / 24000,
                "candidate_s": len(candidate) / 24000,
            }
        )
    if not rows or not all(r["archive_through_word"] for r in rows):
        raise ValueError("Archived final clock does not cover original speech")
    leads = [r["lead_samples"] for r in rows if r["lead_samples"] is not None]
    write_json(
        args.out,
        {
            "plan_sha256": args.plan_sha256,
            "code_sha256": digest(Path(__file__)),
            "scope": "All observed training interventions on full original-level recordings. Identical samples count from the start through the sample preceding the first change.",
            "training_cases": len(decisions),
            "triggered": len(chosen),
            "archive_matches": sum(r["archive_exact"] for r in rows),
            "changed": len(leads),
            "max_lead_samples": max(leads, default=None),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, required=True)
    cli.add_argument("--plan-sha256", required=True)
    cli.add_argument("--out", type=Path, required=True)
    run(cli.parse_args())
