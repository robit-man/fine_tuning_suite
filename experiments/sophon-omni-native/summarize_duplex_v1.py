"""Validate frozen CANDOR captures and summarize pinned v1 VAD intervals."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import wave
from collections import Counter
from pathlib import Path

from score_duplex_v3_audio import atomic_json, digest

SUBSETS = {"candor_pause_handling": 216, "candor_turn_taking": 119}
SILERO_REVISION = "7e30209a3e901f9842f81b225f3e93d8199902b1"


def lengths(intervals: list) -> dict:
    values = []
    for start, end in intervals:
        if not 0 <= start <= end or not math.isfinite(end):
            raise ValueError("nonfinite or nonmonotonic timing interval")
        values.append((end - start) * 1000)
    if not values:
        return {"count": 0, "mean_ms": None, "p50_ms": None, "p95_ms": None}
    upper = statistics.quantiles(values, n=100, method="inclusive")[94] if len(values) > 1 else values[0]
    return {"count": len(values), "mean_ms": round(statistics.mean(values), 3),
            "p50_ms": round(statistics.median(values), 3), "p95_ms": round(upper, 3)}


def summarize(args: argparse.Namespace) -> dict:
    metadata = json.loads((args.capture / "runtime.json").read_text())
    runtime = metadata["runtime_id"]
    output = {
        "schema": "robit.full-duplex-bench-candor-timing.v1", "dataset_revision": metadata["dataset_revision"],
        "runtime_id": runtime, "scorer_revision": metadata["scorer_revision"], "silero_revision": SILERO_REVISION,
        "timing_clock": "VAD on aligned input and client-receipt/simulated PCM playback tracks", "subsets": {},
    }
    failures = []
    for subset, expected in SUBSETS.items():
        root = args.capture / subset
        cases = {folder.name for folder in root.iterdir() if folder.is_dir() and folder.name.isdecimal()}
        if cases != {str(index) for index in range(1, expected + 1)}:
            raise ValueError(f"missing or extra {subset} captures")
        counts = Counter()
        overlaps, responses = [], []
        for case in sorted(cases, key=int):
            folder = root / case
            trace = json.loads((folder / "replay.json").read_text())
            wav = folder / "output.wav"
            source = args.dataset / subset / case / "input.wav"
            if (trace["runtime_id"] != runtime or trace["trailing_seconds"] != 5 or trace["sample_rate"] != 24_000
                    or digest(source) != trace["input_sha256"] or digest(folder / "input.wav") != trace["input_sha256"]
                    or digest(wav) != trace["output_sha256"]):
                raise ValueError(f"capture identity differs for {subset}/{case}")
            with wave.open(str(wav), "rb") as audio:
                if audio.getparams()[:3] != (1, 2, 24_000):
                    raise ValueError(f"capture format differs for {subset}/{case}")
                counts["nonempty"] += bool(audio.getnframes())
            for event in trace["events"]:
                kind = event["type"]
                counts[kind] += 1
                if (kind in {"error", "input.rejected", "response.speech_error"}
                        or (kind == "response.done" and event.get("status") == "error")):
                    failures.append({"subset": subset, "case": int(case), "event": event})
            if not args.validate_only:
                timing = json.loads((folder / "latency_intervals.json").read_text())
                overlap, response = timing["latency_stop_list"], timing["latency_resp_list"]
                counts["has_overlap"] += bool(overlap)
                counts["has_response"] += bool(response)
                overlaps.extend(overlap)
                responses.extend(response)
        result = {"clips": expected, "clips_with_nonempty_output_wav": counts["nonempty"],
                  "audio_chunks": counts["audio_chunk"], "response_cancelled_events": counts["response.cancelled"]}
        if not args.validate_only:
            result.update(clips_with_overlap=counts["has_overlap"], clips_with_response_gap=counts["has_response"],
                          overlap_intervals=lengths(overlaps), response_gap_intervals=lengths(responses))
        output["subsets"][subset] = result
    output["captures_without_reported_errors"] = not failures
    output["reported_errors"] = failures
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "dataset", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("refusing to replace an existing v1 report")
    atomic_json(args.out, summarize(args))


if __name__ == "__main__":
    main()
