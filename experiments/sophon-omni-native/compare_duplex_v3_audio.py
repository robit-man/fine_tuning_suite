"""Compare paired v3 speech timings using the same frozen recordings and recognizer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from score_duplex_v3_audio import atomic_json, describe, digest


def read_arm(scores: Path, captures: Path, manifest_sha: str, recordings: dict) -> tuple[dict, dict]:
    summary = json.loads((scores / "summary.json").read_text())
    if (summary["schema"] != "robit.full-duplex-bench-v3-local-audio-diagnostics.v1"
            or summary["manifest_sha256"] != manifest_sha):
        raise ValueError(f"score does not use the frozen v3 release: {scores}")

    rows = {}
    for path in sorted(scores.glob("*.json")):
        if path.name == "summary.json":
            continue
        name = path.stem
        if name not in recordings:
            raise ValueError(f"score is outside the frozen v3 release: {path}")
        row = json.loads(path.read_text())
        trace_path = captures / name / "replay.json"
        trace = json.loads(trace_path.read_text())
        identity = trace["identity"]
        profile = {key: identity[key] for key in summary["runtime"]}
        provenance = {
            "replay_sha256": digest(trace_path),
            "audio_sha256": digest(trace_path.with_name("output.wav")),
            "asr": summary["asr"],
        }
        if (identity["recording_id"] != name or identity["manifest_sha256"] != manifest_sha
                or identity["input_sha256"] != recordings[name]["input_sha256"] or profile != summary["runtime"]
                or row["recording_id"] != name or row["inputs"] != provenance
                or trace["output_sha256"] != provenance["audio_sha256"]):
            raise ValueError(f"score provenance changed for {path}")
        rows[name] = row["timing"]
    if len(rows) != summary["rows"]:
        raise ValueError(f"score directory differs from its completed summary: {scores}")
    return summary, rows


def paired_metric(before: dict, after: dict, metric: str) -> dict:
    pairs = [(timing[metric], after[name][metric]) for name, timing in before.items()
             if timing[metric] is not None and after[name][metric] is not None]
    return {
        "reference": describe([old for old, _ in pairs]),
        "candidate": describe([new for _, new in pairs]),
        "paired_median_change_s": median([new - old for old, new in pairs]) if pairs else None,
        "unpaired_reference_values": sum(row[metric] is not None for row in before.values()) - len(pairs),
        "unpaired_candidate_values": sum(row[metric] is not None for row in after.values()) - len(pairs),
    }


def compare(args: argparse.Namespace) -> dict:
    manifest_sha = digest(args.manifest)
    if manifest_sha != args.manifest_sha256:
        raise ValueError("frozen v3 manifest does not match its pinned hash")
    frozen = json.loads(args.manifest.read_text())["recordings"]
    recordings = {row["recording_id"]: row for row in frozen}
    if len(recordings) != len(frozen):
        raise ValueError("duplicate recording IDs in the frozen v3 manifest")
    reference, before = read_arm(args.reference_scores, args.reference_capture, manifest_sha, recordings)
    candidate, after = read_arm(args.candidate_scores, args.candidate_capture, manifest_sha, recordings)
    if reference["asr"] != candidate["asr"]:
        raise ValueError("paired timing requires identical ASR assets, engines, and decoding options")
    if any(reference["runtime"][key] != candidate["runtime"][key] for key in ("instructions", "trailing_seconds")):
        raise ValueError("paired timing requires the same instructions and post-recording capture window")
    paired = sorted(before.keys() & after.keys())
    if not paired or (len(paired) != len(recordings) and not args.allow_partial):
        raise ValueError("paired timing requires all frozen recordings unless partial coverage is requested")
    aligned_before = {name: before[name] for name in paired}
    aligned_after = {name: after[name] for name in paired}
    return {
        "schema": "robit.full-duplex-bench-v3-paired-audio-diagnostics.v1",
        "manifest_sha256": manifest_sha, "asr": reference["asr"],
        "reference_summary_sha256": digest(args.reference_scores / "summary.json"),
        "candidate_summary_sha256": digest(args.candidate_scores / "summary.json"),
        "recordings": len(paired), "frozen": len(recordings), "recording_ids": paired,
        "timing": {
            metric: paired_metric(aligned_before, aligned_after, metric)
            for metric in ("first_word_minus_server_stop_s", "first_tool_minus_server_stop_s")
        },
        "scope": "Recognized words on simulated client playback. Each interval starts at that arm's first server VAD stop.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "reference-scores", "reference-capture", "candidate-scores", "candidate-capture", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("comparison output already exists")
    atomic_json(args.out, compare(args))


if __name__ == "__main__":
    main()
