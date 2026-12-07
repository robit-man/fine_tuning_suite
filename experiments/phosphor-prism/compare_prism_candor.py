"""Freeze and compare same-recording CANDOR replay receipts on either native commit policy."""

import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
from statistics import median
import wave


SUBSETS = {"candor_pause_handling": (216, "pause.json"), "candor_turn_taking": (119, "turn_taking.json")}
SCOPE = "pinned CANDOR inputs and aligned client PCM, scored with the same upstream VAD"
SERVER_INTERVALS = {
    "draft_queue_ms": ("staged", "encode_start"),
    "audio_encoder_ms": ("encode_start", "encode_end"),
    "model_to_validated_reply_ms": ("model_start", "reply_ready"),
    "commit_to_visible_reply_ms": ("committed", "first_reply"),
    "visible_reply_to_pcm_ms": ("first_reply", "first_nonzero_pcm"),
    "commit_to_server_pcm_ms": ("committed", "first_nonzero_pcm"),
}


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


def elapsed(start, end):
    if isinstance(start, int) and isinstance(end, int) and start <= end:
        return (end - start) / 1e6
    return None


def load(path):
    return json.loads(path.read_text())


def write(path, value):
    with path.open("x") as handle:
        json.dump(value, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def capture(folder, input_sha):
    trace = load(folder / "replay.json")
    output = folder / "output.wav"
    if (trace["input_sha256"] != input_sha or digest(folder / "input.wav") != input_sha
            or digest(output) != trace["output_sha256"] or trace["trailing_seconds"] != 5
            or trace["sample_rate"] != 24_000):
        raise ValueError(f"CANDOR replay differs from its declared input or timing contract: {folder}")
    with wave.open(str(output), "rb") as audio:
        if audio.getparams()[:3] != (1, 2, 24_000):
            raise ValueError(f"invalid CANDOR replay output audio: {folder}")
    return trace


def freeze(args):
    runtime = load(args.stock / "runtime.json")
    if args.dataset.name != f"candor-full-duplex-bench-{runtime['dataset_revision']}":
        raise ValueError("use the exact CANDOR revision from the stock capture")
    rows = []
    for subset, (count, annotation) in SUBSETS.items():
        # This order does not use labels, stock responses or model output.
        ordered = sorted(range(1, count + 1), key=lambda i: sha256(f"prism-candor-v1:{subset}:{i}".encode()).digest())
        chosen = ordered[:args.per_subset] if args.per_subset is not None else ordered
        for i in sorted(chosen):
            folder = Path(subset) / str(i)
            source = args.dataset / folder
            stock = args.stock / folder
            inp = digest(source / "input.wav")
            trace = capture(stock, inp)
            if trace["runtime_id"] != runtime["runtime_id"]:
                raise ValueError(f"different stock runtime in {folder}")
            rows.append({"subset": subset, "case": i, "input_sha256": inp,
                         "annotation_sha256": digest(source / annotation),
                         "stock_trace_sha256": digest(stock / "replay.json"),
                         "stock_timing_sha256": digest(stock / "latency_intervals.json")})
    write(args.out, {"dataset_revision": runtime["dataset_revision"], "stock_runtime_sha256": digest(args.stock / "runtime.json"),
                     "scope": SCOPE, "cases": rows})


def timing(folder, trace):
    intervals = load(folder / "latency_intervals.json")
    overlap = intervals["latency_stop_list"]
    gaps = intervals["latency_resp_list"]
    errors = [event["type"] for event in trace["events"] if event["type"] in
              {"error", "input.rejected", "response.speech_error"}
              or event["type"] == "response.done" and event.get("status") == "error"]
    return {"audio_chunks": sum(event["type"] == "audio_chunk" for event in trace["events"]),
            "cancelled": sum(event["type"] == "response.cancelled" for event in trace["events"]),
            "errors": errors, "overlap_intervals": len(overlap), "response_intervals": len(gaps),
            "first_response_gap_ms": (gaps[0][1] - gaps[0][0]) * 1_000 if gaps else None}


def partition(args):
    """Separate outstanding frozen cases using verified complete replay artifacts."""
    full = load(args.manifest)
    expected = {(subset, i) for subset, (count, _) in SUBSETS.items() for i in range(1, count + 1)}
    source = {(row["subset"], row["case"]): row for row in full["cases"]}
    if len(source) != len(full["cases"]) or source.keys() != expected:
        raise ValueError("partitioning requires the complete, distinct frozen CANDOR cohort")
    completed = set()
    native_contract = None
    pins = []
    for path in args.completed:
        report = load(path)
        if native_contract is None:
            native_contract = report["native"]
        if report["native"] != native_contract:
            raise ValueError("completed replays use different native contracts")
        pins.append({"path": str(path.resolve()), "sha256": digest(path)})
        for row in report["cases"]:
            key = row["subset"], row["case"]
            if (key in completed or key not in source or row.get("native_trace_sha256") is None
                    or any(row.get(field) != value for field, value in source[key].items())):
                raise ValueError(f"completed receipt is duplicated or differs from the frozen case: {key}")
            completed.add(key)

    remaining = defaultdict(list)
    for subset, case in sorted(expected - completed, key=lambda key: sha256(source[key]["input_sha256"].encode()).digest()):
        remaining[subset].append(source[subset, case])
    groups = (("candor_pause_handling", args.pause_per_shard), ("candor_turn_taking", args.turn_per_shard))
    identity = {key: value for key, value in full.items() if key != "cases"}
    identity["full_cohort_sha256"] = digest(args.manifest)
    args.out.mkdir(mode=0o700)
    shards = []
    for i in range(max((len(remaining[subset]) + width - 1) // width for subset, width in groups)):
        rows = [row for subset, width in groups for row in remaining[subset][i * width:(i + 1) * width]]
        cases = sorted(rows, key=lambda row: (row["subset"], row["case"]))
        path = args.out / f"shard-{i + 1:02}.json"
        write(path, {**identity, "cases": cases})
        shards.append({"file": path.name, "sha256": digest(path),
                       "cases": dict(Counter(row["subset"] for row in cases))})
    write(args.out / "summary.json", {
        **identity, "native": native_contract, "completed_receipts": pins,
        "completed_cases": len(completed), "outstanding_cases": len(expected - completed), "shards": shards,
    })


def load_server_timing(path):
    sessions = defaultdict(lambda: defaultdict(dict))
    digests = defaultdict(dict)
    with path.open() as log:
        for line in log:
            if line.startswith('{"type": "trace.input.committed",'):
                event = json.loads(line)
                known = digests[event["session"]]
                if event["generation"] in known or type(event["frames"]) is not int or event["frames"] <= 0:
                    raise ValueError("duplicate or invalid native server PCM identity")
                known[event["generation"]] = {"frames": event["frames"], "pcm_sha256": event["pcm_sha256"]}
                continue
            if not line.startswith('{"type": "trace.turn.timing",'):
                continue
            event = json.loads(line)
            phases = sessions[event["session"]][event["generation"]]
            phase = event["phase"]
            if phase in phases or type(event["monotonic_ns"]) is not int:
                raise ValueError("duplicate or invalid native server timing phase")
            phases[phase] = event["monotonic_ns"]
    if not sessions:
        raise ValueError("the server log contains no native timing sessions")
    return sessions, digests


def intervals_for_capture(candidate, committed, trace, seen):
    sessions, digests = trace
    trace_ids = [event["session"] for event in candidate["events"] if event["type"] == "client.trace_session"]
    if len(trace_ids) != 1 or trace_ids[0] in seen or (committed and trace_ids[0] not in sessions):
        raise ValueError("missing or reused native server timing session")
    session = trace_ids[0]
    seen.add(session)
    rows = []
    for generation in sorted(committed):
        phases = sessions[session].get(generation, {})
        if "committed" not in phases:
            raise ValueError(f"native timing trace lacks a client-confirmed commit: {session}/{generation}")
        row = {"generation": generation}
        if generation in digests.get(session, {}):
            row["audio"] = digests[session][generation]
        for field, (start, stop) in SERVER_INTERVALS.items():
            if start in phases and stop in phases:
                delta = phases[stop] - phases[start]
                if delta < 0:
                    raise ValueError(f"native timing phase order is invalid: {field}")
                row[field] = delta / 1_000_000
        rows.append(row)
    return {"session": session, "committed_turns": rows}


def compare(args):
    if digest(args.manifest) != args.manifest_sha256:
        raise ValueError("the frozen CANDOR cohort changed")
    manifest = load(args.manifest)
    if args.dataset.name != f"candor-full-duplex-bench-{manifest['dataset_revision']}":
        raise ValueError("use the same CANDOR snapshot as the frozen cohort")
    if digest(args.stock / "runtime.json") != manifest["stock_runtime_sha256"]:
        raise ValueError("the original stock runtime receipt changed")
    rows = []
    native_id = None
    server_timing = load_server_timing(args.server_timing) if args.server_timing else None
    seen = set()
    for row in manifest["cases"]:
        subset = row["subset"]
        folder = Path(subset) / str(row["case"])
        stock, native = args.stock / folder, args.native / folder
        source = args.dataset / folder
        if (digest(source / "input.wav") != row["input_sha256"]
                or digest(source / SUBSETS[subset][1]) != row["annotation_sha256"]
                or digest(stock / "replay.json") != row["stock_trace_sha256"]
                or digest(stock / "latency_intervals.json") != row["stock_timing_sha256"]):
            raise ValueError(f"a freeze-time CANDOR input or stock result changed: {folder}")
        reference = capture(stock, row["input_sha256"])
        candidate = capture(native, row["input_sha256"])
        identity = {key: candidate[key] for key in ("runtime_id", "native_vad_sha256", "native_commit_silence_ms")}
        if native_id is not None and native_id != identity:
            raise ValueError("the candidate CANDOR runtime or boundary policy changed across cases")
        native_id = identity
        committed = {event["generation"] for event in candidate["events"] if event["type"] == "input.committed"}
        finished = {event["generation"] for event in candidate["events"] if event["type"] == "response.done"}
        rows.append({**row, "stock": timing(stock, reference), "native": timing(native, candidate),
                     "native_trace_sha256": digest(native / "replay.json"),
                     "native_timing_sha256": digest(native / "latency_intervals.json"),
                     "native_committed_without_completion": sorted(committed - finished)})
        if server_timing is not None:
            rows[-1]["server_timing"] = intervals_for_capture(candidate, committed, server_timing, seen)
    totals = {}
    for subset in SUBSETS:
        paired = [row for row in rows if row["subset"] == subset]
        delta = [row["native"]["first_response_gap_ms"] - row["stock"]["first_response_gap_ms"] for row in paired
                 if None not in (row["native"]["first_response_gap_ms"], row["stock"]["first_response_gap_ms"])]
        totals[subset] = {"cases": len(paired), "matched_gap_cases": len(delta),
                          "median_first_response_gap_delta_ms": median(delta) if delta else None,
                          "native_trials_pending_at_cutoff": sum(bool(row["native_committed_without_completion"])
                                                                 for row in paired)}
        if server_timing is not None:
            observed = [turn for row in paired for turn in row["server_timing"]["committed_turns"]]
            phases = {}
            for field in SERVER_INTERVALS:
                values = [turn[field] for turn in observed if field in turn]
                phases[field] = {"n": len(values), "p50_ms": median(values) if values else None}
            totals[subset]["server_timing"] = {"turns": len(observed), "intervals": phases}
        for lane in ("stock", "native"):
            outcomes = [row[lane] for row in paired]
            totals[subset][lane] = {"with_pcm": sum(row["audio_chunks"] > 0 for row in outcomes),
                                    "with_overlap": sum(row["overlap_intervals"] > 0 for row in outcomes),
                                    "with_response_gap": sum(row["response_intervals"] > 0 for row in outcomes),
                                    "cancelled": sum(row["cancelled"] for row in outcomes),
                                    "error_cases": sum(bool(row["errors"]) for row in outcomes)}
    receipt = {"scope": SCOPE, "manifest_sha256": args.manifest_sha256, "native": native_id,
               "subsets": totals, "cases": rows}
    if args.server_timing:
        receipt["server_timing_sha256"] = digest(args.server_timing)
    write(args.out, receipt)


def compare_placement(args):
    offloaded, resident = load(args.offloaded), load(args.resident)
    before, after = load(args.offloaded_profile), load(args.resident_profile)
    offload_layers = before["qwen4"].pop("host_expert_layers")
    resident_layers = after["qwen4"].pop("host_expert_layers")
    if before != after or offload_layers <= 0 or resident_layers != 0:
        raise ValueError("the proposed placement comparison changed more than expert residency")
    for receipt, profile in ((offloaded, args.offloaded_profile), (resident, args.resident_profile)):
        if not receipt["native"]["runtime_id"].endswith(f":{digest(profile)}"):
            raise ValueError("the placement receipt does not name the pinned candidate profile")
    fixed = ("native_vad_sha256", "native_commit_silence_ms")
    if (offloaded["manifest_sha256"] != resident["manifest_sha256"]
            or any(offloaded["native"][key] != resident["native"][key] for key in fixed)):
        raise ValueError("the frozen CANDOR cohort or native boundary policy changed during the placement comparison")

    paired = []
    for left, right in zip(offloaded["cases"], resident["cases"], strict=True):
        if any(left[key] != right[key] for key in ("subset", "case", "input_sha256")):
            raise ValueError("CANDOR placement replay inputs differ")
        matched = []
        a = {turn["generation"]: turn for turn in left["server_timing"]["committed_turns"]}
        b = {turn["generation"]: turn for turn in right["server_timing"]["committed_turns"]}
        for generation in sorted(a.keys() & b.keys()):
            start, stop = a[generation], b[generation]
            if not start.get("audio") or start["audio"] != stop.get("audio"):
                continue
            matches = {key: {"offloaded_ms": start[key], "resident_ms": stop[key],
                             "resident_minus_offloaded_ms": stop[key] - start[key]}
                       for key in SERVER_INTERVALS if key in start and key in stop}
            matched.append({"generation": generation, "audio": start["audio"], "intervals": matches})
        paired.append({"subset": left["subset"], "case": left["case"], "offloaded_commits": len(a),
                       "resident_commits": len(b), "matched_audio_turns": matched})
    turns = [turn for row in paired for turn in row["matched_audio_turns"]]
    intervals = {}
    for key in SERVER_INTERVALS:
        rows = [turn["intervals"][key] for turn in turns if key in turn["intervals"]]
        intervals[key] = {"n": len(rows), **{field: median([row[field] for row in rows]) if rows else None
                                           for field in ("offloaded_ms", "resident_ms", "resident_minus_offloaded_ms")}}
    write(args.out, {"scope": "paired server timing on byte-identical committed PCM and a fixed native boundary policy",
                     "manifest_sha256": offloaded["manifest_sha256"], "profiles": [digest(args.offloaded_profile),
                                                                                  digest(args.resident_profile)],
                     "receipts": [digest(args.offloaded), digest(args.resident)], "cases": paired,
                     "matched_audio_turns": len(turns), "intervals": intervals})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("freeze")
    score = commands.add_parser("compare")
    placement = commands.add_parser("placement")
    shards = commands.add_parser("partition")
    for cmd in (prepare, score):
        for name in ("dataset", "stock", "out"):
            cmd.add_argument(f"--{name}", type=Path, required=True)
    prepare.add_argument("--per-subset", type=int, choices=range(1, 120))
    for name in ("native", "manifest"):
        score.add_argument(f"--{name}", type=Path, required=True)
    score.add_argument("--manifest-sha256", required=True)
    score.add_argument("--server-timing", type=Path, help="Join the native phase log to the client trace session IDs")
    for name in ("offloaded", "resident", "offloaded-profile", "resident-profile", "out"):
        placement.add_argument(f"--{name}", type=Path, required=True)
    shards.add_argument("--manifest", type=Path, required=True)
    shards.add_argument("--completed", type=Path, action="append", required=True)
    shards.add_argument("--out", type=Path, required=True)
    shards.add_argument("--pause-per-shard", type=int, choices=range(1, 217), default=20)
    shards.add_argument("--turn-per-shard", type=int, choices=range(1, 120), default=10)
    args = parser.parse_args()
    {"freeze": freeze, "compare": compare, "placement": compare_placement, "partition": partition}[args.command](args)


if __name__ == "__main__":
    main()
