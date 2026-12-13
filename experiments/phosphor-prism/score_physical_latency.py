"""Score calibrated workstation latency using a frozen registration and acoustic captures.

The registration contains schema, model, gates_sha256, configuration, and
cases with id and kind. The schema is phosphor.physical-latency.v1. Kinds are
warm_no_tool, interruption, cold, and tool_wait. An artifact reference has
path and sha256 fields.

The capture contains the same schema, registration_sha256,
configuration_sha256, sessions, and attempts. Each session names a recording
and calibration reference. The calibration maps WAV sample zero to
CLOCK_MONOTONIC and records its maximum alignment error in nanoseconds. The
route identifies the physical input, output, and acoustic observer devices.
Use the observer's boot identifier and, where applicable, time namespace as
clock_id in calibration. Record client_clock_id from the process that produced
the client events.
Earlier single-host captures may leave both fields unset.

Each attempt names its case, session, generation, client_events reference,
and optional server_events reference. The server_clock_id identifies the
monotonic domain that generated server events. A client-to-server duration requires matching
client, server and observer clock IDs. Its observation_end_sample bounds
the acoustic_samples landmarks in the sealed WAV. Response landmarks are
caller_speech_end and reply_first_audible. Interruption landmarks are
caller_interruption_onset, prior_speaker_audible_before_interruption, and
prior_speaker_last_audible. Use the prior reply's generation on interruption
attempts. Mark an attempt with observed, deadline, or capture_error as its
outcome. Leave the end landmark absent for a deadline.
"""

import argparse
import json
import wave
from collections import Counter
from pathlib import Path

from score_capability_retention import file_digest, verify_ref
from tool_horizon_recording import write_json

NS_PER_MS = 1_000_000
NS_PER_SECOND = 1_000_000_000
SCHEMA = "phosphor.physical-latency.v1"
KINDS = {"warm_no_tool", "interruption", "cold", "tool_wait"}
EVENTS = {
    "phosphor-ornith-1.5-9b": ("event", "monotonic_us", 1000, "turn_committed",
                              "first_non_silent_pcm", "tool_call", "tool_result"),
    "phosphor-prism-qwen4-35b-a3b": ("type", "monotonic_ns", 1, "input.committed",
                                     "client.first_pcm_received", "response.tool.call", "tool.result"),
}


def read_json(path):
    return json.loads(path.read_text())


def read_sealed(reference, root):
    verify_ref(reference, root)
    return root / reference["path"]


def nonnegative_integer(value, label):
    if type(value) is not int or value < 0:
        raise ValueError(f"{label} must be a nonnegative integer")
    return value


def clock_id(value):
    if value is not None and (not isinstance(value, str) or not value.strip()):
        raise ValueError("a monotonic clock ID must identify a boot and time namespace")
    return value


def load_session(row, root):
    calibration = read_json(read_sealed(row["calibration"], root))
    recording = read_sealed(row["recording"], root)
    route = calibration["route"]
    if (route["kind"] != "physical_acoustic" or calibration["clock"] != "CLOCK_MONOTONIC"
            or calibration["recording_sha256"] != row["recording"]["sha256"]
            or not all(isinstance(route.get(name), str) and route[name].strip()
                       for name in ("input_device", "output_device", "observer_device"))):
        raise ValueError("physical audio, route identity and a shared monotonic clock are required")
    with wave.open(str(recording), "rb") as wav:
        frames, rate = wav.getnframes(), wav.getframerate()
        if not frames or not rate:
            raise ValueError("the acoustic recording is empty")
        wav.setpos(frames - 1)
        if len(wav.readframes(1)) != wav.getnchannels() * wav.getsampwidth():
            raise ValueError("the acoustic recording is truncated")
    return {
        "route": route,
        "clock": calibration["clock"],
        "clock_id": clock_id(calibration.get("clock_id")),
        "zero_ns": nonnegative_integer(calibration["sample_zero_monotonic_ns"], "acoustic sample zero"),
        "max_error_ns": nonnegative_integer(calibration["max_alignment_error_ns"], "clock error"),
        "rate": rate,
        "frames": frames,
        "recording_sha256": calibration["recording_sha256"],
    }


def sample_bounds(index, session):
    nonnegative_integer(index, "acoustic sample")
    if index >= session["frames"]:
        raise ValueError("acoustic landmark is outside the sealed recording")
    offset, remainder = divmod(index * NS_PER_SECOND, session["rate"])
    center = session["zero_ns"] + offset
    error = session["max_error_ns"]
    return center - error, center + error + bool(remainder)


def difference(end, start, *, signed=False):
    lower, upper = end[0] - start[1], end[1] - start[0]
    if signed:
        return lower, upper
    if upper < 0:
        raise ValueError("the observed end precedes its start")
    return max(0, lower), upper


def read_events(path):
    text = path.read_text()
    return json.loads(text) if path.suffix == ".json" else [json.loads(line) for line in text.splitlines() if line]


def client_timing(row, root, model, session_clock_id=None):
    client_clock_id = clock_id(row.get("client_clock_id"))
    if client_clock_id != session_clock_id:
        raise ValueError("client events and acoustic samples must share a monotonic clock ID")
    trace = read_events(read_sealed(row["client_events"], root))
    kind_key, clock_key, scale, commit_name, pcm_name, call_name, result_name = EVENTS[model]
    generation = nonnegative_integer(row["generation"], "client generation")
    marks = {}
    for event in trace:
        if event.get("generation") == generation and event[kind_key] in (commit_name, pcm_name, call_name, result_name):
            stamp = nonnegative_integer(event[clock_key], "client timestamp") * scale
            marks.setdefault(event[kind_key], []).append(stamp)
    commits = marks.get(commit_name, [])
    if len(commits) != 1:
        return None, {}
    commit, = commits
    stages = {}
    if received := marks.get(pcm_name):
        stages["commit_to_first_client_pcm_ns"] = min(received) - commit
    called, returned = marks.get(call_name, []), marks.get(result_name, [])
    if called:
        stages["native_dispatch_events"] = len(called)
    if called and returned:
        stages["first_dispatch_to_last_result_ns"] = max(returned) - min(called)
    if "server_events" in row:
        server = read_events(read_sealed(row["server_events"], root))
        pcm = [nonnegative_integer(event["monotonic_ns"], "server timestamp") for event in server
               if event.get("generation") == generation and event.get("type") == "trace.turn.timing"
               and event.get("phase") == "first_nonzero_pcm"]
        if pcm:
            server_clock_id = clock_id(row.get("server_clock_id"))
            if client_clock_id and server_clock_id == client_clock_id:
                stages["commit_to_first_server_pcm_ns"] = min(pcm) - commit
            else:
                stages["server_pcm_clock"] = ("separate" if server_clock_id and client_clock_id else "unverified")
    return commit, stages


def observe(kind, row, session, root, model):
    if row["outcome"] == "capture_error":
        read_sealed(row["client_events"], root)
        return {"outcome": "capture_error", "latency_ns": (0, None)}
    if row["outcome"] not in {"observed", "deadline"}:
        raise ValueError("unknown physical capture outcome")
    commit, stages = client_timing(row, root, model, session.get("clock_id"))
    if commit is None or (kind == "warm_no_tool" and stages.get("native_dispatch_events")):
        outcome = "missing_unique_commit" if commit is None else "unexpected_tool_dispatch"
        return {"outcome": outcome, "latency_ns": (0, None), **stages}
    stages["commit_ns"] = commit

    samples = row["acoustic_samples"]
    stop = nonnegative_integer(row["observation_end_sample"], "observation end")
    deadline = sample_bounds(stop, session)
    if any(type(sample) is not int or not 0 <= sample <= stop for sample in samples.values()):
        raise ValueError("an acoustic landmark is outside the observation window")
    if kind == "interruption":
        onset = samples["caller_interruption_onset"]
        if not samples["prior_speaker_audible_before_interruption"] < onset:
            raise ValueError("interruption must have an independently observed preceding reply")
        start = sample_bounds(onset, session)
        if commit > start[1]:
            raise ValueError("the prior generation committed after the interruption")
        end_key = "prior_speaker_last_audible"
    else:
        start = (commit, commit)
        end_key = "reply_first_audible"
    if row["outcome"] == "deadline":
        if end_key in samples:
            raise ValueError("a missed acoustic endpoint cannot also be annotated")
        return {"outcome": "deadline", "latency_ns": (max(0, deadline[0] - start[1] + 1), None), **stages}

    if kind == "interruption" and samples[end_key] < onset:
        raise ValueError("prior speaker audio ended before the caller interrupted")
    sound = sample_bounds(samples[end_key], session)
    if kind != "interruption":
        user_end = sample_bounds(samples["caller_speech_end"], session)
        stages["user_end_to_first_audible_ns"] = difference(sound, user_end, signed=True)
    return {"outcome": "observed", "latency_ns": difference(sound, start), **stages}


def nearest_rank(values, percentile):
    ordered = sorted(values, key=lambda value: (value is None, value))
    return ordered[(len(ordered) * percentile + 99) // 100 - 1]


def percentile_bounds(bounds, percentile):
    if not bounds:
        return [None, None]
    ends = [nearest_rank([row[index] for row in bounds], percentile) for index in (0, 1)]
    return [end / NS_PER_MS if end is not None else None for end in ends]


def measure(rows, percentile, threshold_ms, minimum):
    lower, upper = percentile_bounds([row["latency_ns"] for row in rows], percentile)
    actual = sum(row["outcome"] != "unrecorded" for row in rows)
    enough_attempts = actual >= minimum and actual == len(rows)
    status = "pending"
    if enough_attempts:
        if lower > threshold_ms:
            status = "failed"
        elif upper is not None and upper <= threshold_ms:
            status = "passed"
    return {"status": status, "attempts": actual, "registered": len(rows), "required_attempts": minimum,
            "threshold_ms": threshold_ms, "latency_bounds_ms": [lower, upper]}


def diagnostics(rows):
    fields = ("latency_ns", "user_end_to_first_audible_ns", "commit_to_first_server_pcm_ns",
              "commit_to_first_client_pcm_ns", "first_dispatch_to_last_result_ns")
    cohorts = {}
    for kind in sorted(KINDS):
        cohort = [row for row in rows if row["kind"] == kind]
        summaries = {}
        for field in fields:
            values = [row[field] for row in cohort if field in row]
            bounds = [value if isinstance(value, tuple) else (value, value) for value in values]
            summaries[field.removesuffix("_ns")] = {
                "recorded": len(values), "p50_ms": percentile_bounds(bounds, 50), "p95_ms": percentile_bounds(bounds, 95),
            }
        cohorts[kind] = {"outcomes": Counter(row["outcome"] for row in cohort), "timing": summaries}
    return cohorts


def score(registration_path, capture_path, gates_path):
    registration, capture, gates = (read_json(path) for path in (registration_path, capture_path, gates_path))
    model = registration["model"]
    if (registration["schema"] != SCHEMA or capture["schema"] != SCHEMA or model not in gates["models"]
            or registration["gates_sha256"] != file_digest(gates_path)
            or capture["registration_sha256"] != file_digest(registration_path)
            or capture["configuration_sha256"] != verify_ref(registration["configuration"], registration_path.parent)):
        raise ValueError("physical captures do not match the registered gate, configuration and model")
    cases = {row["id"]: row["kind"] for row in registration["cases"]}
    captured = {row["case"]: row for row in capture["attempts"]}
    if (len(cases) != len(registration["cases"]) or len(captured) != len(capture["attempts"])
            or not captured.keys() <= cases.keys() or not set(cases.values()) <= KINDS):
        raise ValueError("duplicate or unregistered physical attempt")
    sessions = {name: load_session(row, capture_path.parent) for name, row in capture["sessions"].items()}
    rows = []
    for case, kind in cases.items():
        raw = captured.get(case)
        evidence = (observe(kind, raw, sessions[raw["session"]], capture_path.parent, model) if raw else
                    {"outcome": "unrecorded", "latency_ns": (0, None)})
        rows.append({"case": case, "kind": kind, "session": raw["session"] if raw else None, **evidence})
    recording_keys = [(sessions[row["session"]]["recording_sha256"], row["kind"], row["commit_ns"])
                      for row in rows if "commit_ns" in row]
    if len(set(recording_keys)) != len(recording_keys):
        raise ValueError("multiple attempts reuse one committed response")
    warm = [row for row in rows if row["kind"] == "warm_no_tool"]
    interruptions = [row for row in rows if row["kind"] == "interruption"]
    limits = gates["gates"]["physical_latency"]
    measures = {
        "warm_commit_to_first_audible_p50": measure(
            warm, 50, limits["commit_to_first_audible_ms_p50_max"], limits["warm_no_tool_attempts_min"]),
        "warm_commit_to_first_audible_p95": measure(
            warm, 95, limits["commit_to_first_audible_ms_p95_max"], limits["warm_no_tool_attempts_min"]),
        "interruption_to_last_prior_audible_p95": measure(
            interruptions, 95, limits["user_interruption_onset_to_last_audible_previous_generation_ms_p95_max"],
            limits["interruption_attempts_min"]),
    }
    statuses = {metric["status"] for metric in measures.values()}
    gate = "failed" if "failed" in statuses else "passed" if statuses == {"passed"} else "pending"
    return {"model": model, "configuration_sha256": capture["configuration_sha256"],
            "registration_sha256": capture["registration_sha256"], "capture_sha256": file_digest(capture_path),
            "gate": gate, "sessions": sessions, "metrics": measures, "diagnostics": diagnostics(rows),
            "outcomes": Counter(row["outcome"] for row in rows), "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("registration", "capture", "gates", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.out, score(args.registration, args.capture, args.gates))


if __name__ == "__main__":
    main()
