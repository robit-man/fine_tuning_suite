"""Compare live Prism replays and verify which captures committed identical audio."""

import argparse
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
from statistics import median


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def committed_by_case(run, cases):
    with (run / "model.log").open() as log:
        commits = [json.loads(line) for line in log if line.startswith('{"type": "trace.input.committed",')]
    sessions = iter([list(rows) for _, rows in groupby(commits, key=lambda row: row["session"])])
    by_case = {}
    for case in cases:
        generations = case["committed_generations"]
        rows = next(sessions, []) if generations else []
        if generations != [row["generation"] for row in rows]:
            raise ValueError("server and isolated live client disagree about committed generations")
        by_case[case["id"]] = [{key: row[key] for key in ("frames", "pcm_sha256")} for row in rows]
    if next(sessions, None) is not None:
        raise ValueError("server trace includes more sessions than the isolated panel")
    return by_case


def outcome(run, case):
    events_path = run / "live" / case["id"] / "events.jsonl"
    with events_path.open() as events:
        statuses = [row["status"] for row in map(json.loads, events) if row["type"] == "tool.result"]
    return {key: case.get(key) for key in ("played", "status", "reply", "committed_to_first_pcm_ms")} | {
        "tool_result_statuses": statuses, "event_sha256": digest(events_path),
    }


def compare(reference, candidate):
    paths = [run / "live/summary.json" for run in (reference, candidate)]
    left, right = [json.loads(path.read_text()) for path in paths]
    for field in ("speech_expression", "scenario_manifest_sha256", "sink", "playback_timeout_s"):
        if left[field] != right[field]:
            raise ValueError(f"live panel comparability requires the same {field}")
    pair = zip(left["cases"], right["cases"], strict=True)
    reference_audio = committed_by_case(reference, left["cases"])
    candidate_audio = committed_by_case(candidate, right["cases"])
    cases = []
    matched_ms = []
    for a, b in pair:
        if any(a[key] != b[key] for key in ("id", "prompt", "input_sha256")):
            raise ValueError("live panels need the same cases and input WAVs")
        name = a["id"]
        first = reference_audio[name]
        second = candidate_audio[name]
        same_pcm = bool(first) and first == second
        if same_pcm and all("committed_to_first_pcm_ms" in row for row in (a, b)):
            matched_ms.append(b["committed_to_first_pcm_ms"] - a["committed_to_first_pcm_ms"])
        cases.append({"id": name, "wav_sha256": a["input_sha256"], "identical_committed_pcm": same_pcm,
                      "reference": outcome(reference, a) | {"commits": first},
                      "candidate": outcome(candidate, b) | {"commits": second}})
    if not cases:
        raise ValueError("the replay contains no paired cases")
    return {"scope": "same WAVs through isolated virtual capture and workstation playback",
            "summaries_sha256": [digest(path) for path in paths],
            "reference_played": sum(row["reference"]["played"] for row in cases),
            "candidate_played": sum(row["candidate"]["played"] for row in cases),
            "cases_with_identical_committed_pcm": sum(row["identical_committed_pcm"] for row in cases),
            "timing_boundary": "commit to first client PCM on cases with identical committed audio",
            "timed_cases": len(matched_ms), "median_delta_ms": median(matched_ms) if matched_ms else None,
            "cases": cases}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("reference", "candidate", "out"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    args = parser.parse_args()
    result = compare(args.reference, args.candidate)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
