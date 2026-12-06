"""Freeze and compare same-recording CANDOR replay receipts on either native commit policy."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path
from statistics import median
import wave


SUBSETS = {"candor_pause_handling": (216, "pause.json"), "candor_turn_taking": (119, "turn_taking.json")}
SCOPE = "pinned CANDOR inputs and aligned client PCM, scored with the same upstream VAD"


def digest(path):
    with path.open("rb") as handle:
        return file_digest(handle, "sha256").hexdigest()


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
    totals = {}
    for subset in SUBSETS:
        paired = [row for row in rows if row["subset"] == subset]
        delta = [row["native"]["first_response_gap_ms"] - row["stock"]["first_response_gap_ms"] for row in paired
                 if None not in (row["native"]["first_response_gap_ms"], row["stock"]["first_response_gap_ms"])]
        totals[subset] = {"cases": len(paired), "matched_gap_cases": len(delta),
                          "median_first_response_gap_delta_ms": median(delta) if delta else None,
                          "native_trials_pending_at_cutoff": sum(bool(row["native_committed_without_completion"])
                                                                 for row in paired)}
        for lane in ("stock", "native"):
            outcomes = [row[lane] for row in paired]
            totals[subset][lane] = {"with_pcm": sum(row["audio_chunks"] > 0 for row in outcomes),
                                    "with_overlap": sum(row["overlap_intervals"] > 0 for row in outcomes),
                                    "with_response_gap": sum(row["response_intervals"] > 0 for row in outcomes),
                                    "cancelled": sum(row["cancelled"] for row in outcomes),
                                    "error_cases": sum(bool(row["errors"]) for row in outcomes)}
    write(args.out, {"scope": SCOPE, "manifest_sha256": args.manifest_sha256, "native": native_id,
                     "subsets": totals, "cases": rows})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("freeze")
    score = commands.add_parser("compare")
    for cmd in (prepare, score):
        for name in ("dataset", "stock", "out"):
            cmd.add_argument(f"--{name}", type=Path, required=True)
    prepare.add_argument("--per-subset", type=int, choices=range(1, 120))
    for name in ("native", "manifest"):
        score.add_argument(f"--{name}", type=Path, required=True)
    score.add_argument("--manifest-sha256", required=True)
    args = parser.parse_args()
    (freeze if args.command == "freeze" else compare)(args)


if __name__ == "__main__":
    main()
