"""Join registered audio, accepted native generations and speaker-monitor evidence.

This scorer reports measured overlap. Independent review is required for
meaningfulness and eligibility, and physical playback uses its own scorer.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median
import wave

import numpy as np

from replay_egg_duplex_barge import AUDIBLE_PEAK


def first(items, key, value):
    return next((row for row in items if row.get(key) == value), None)


def stock_events(row):
    """Follow the first played block back to the request that generated it."""
    events = row.get("model_events", [])
    first_output = next((e for e in row["events"] if e.get("non_silent")), None)
    if not first_output:
        return {}
    matches = [e for e in events if e["event"] == "output_pcm" and
               e["pcm_sha256"] == first_output["pcm_sha256"] and
               e["monotonic_ns"] <= first_output.get("observed_ns", float("inf"))]
    if not matches or len({e["request"] for e in matches}) != 1:
        return {}
    match = matches[0]
    rid = match["request"]
    own = [e for e in events if e["request"] == rid]
    plan = first(own, "event", "request")
    accepted = first(own, "event", "release")
    dropped = first(own, "event", "drop")
    if not plan or dropped or (plan["speculative"] and not accepted and not plan["released"]):
        return {"generation": rid, "invalid": "unaccepted stock request"}
    # A fresh response can be planned after the buffer commits. Use only a
    # commit on the same session, never the prior speaker's unrelated turn.
    commits = [e for e in events if e["event"] == "commit" and e["session_buffer"] == plan["session_buffer"]]
    commit = first(commits, "request", rid)
    if not commit and not plan["speculative"]:
        commit = next((e for e in reversed(commits) if e["monotonic_ns"] <= plan["monotonic_ns"]), None)
    private = next((e for e in own if e["event"] == "private_pcm" and
                    e["pcm_sha256"] == match["pcm_sha256"]), None)
    token = first(own, "event", "first_text")
    return {"generation": rid, "commit_ns": commit["monotonic_ns"] if commit else None,
            "request_ns": plan["monotonic_ns"], "speculative": plan["speculative"],
            "released_ns": accepted["monotonic_ns"] if accepted else None,
            "first_received_ns": first_output.get("observed_ns"),
            "first_text_ns": token["monotonic_ns"] if token else None,
            "private_pcm_ns": private["monotonic_ns"] if private else None,
            "private_pcm_linked": private is not None, "first_pcm_ns": match["monotonic_ns"],
            "token_clock": "stock first text projection", "pcm_clock": "stock first non-silent output block",
            "assessments": [e for e in events if e["event"] == "assessment"]}


def native_events(row, events, *, prism):
    if not row["commits"]:
        return {}
    if prism:
        first_pcm = first(events, "event", "client.first_pcm_received")
        if not first_pcm:
            return {}
        generation = first_pcm["generation"]
        commit = first(row["commits"], "generation", generation)
        if not commit:
            return {}
        phases = [e for e in row["native_timing"] if e["generation"] == generation]
        decode = next((e for e in row["decodes"] if e["generation"] == generation and e["round"] == 0), {})
        pcm = first(phases, "phase", "first_nonzero_pcm")
        public = first(phases, "phase", "first_public_text")
        return {"generation": generation, "commit_ns": commit["observed_ns"],
                "request_ns": decode.get("prefill_started_ns"), "first_received_ns": first_pcm["observed_ns"],
                "first_text_ns": public["monotonic_ns"] if public else None,
                "first_token_ns": decode.get("first_token_ns"), "first_pcm_ns": pcm["monotonic_ns"] if pcm else None,
                "token_clock": "first public content, with the first decoder token recorded separately",
                "pcm_clock": "first emitted nonzero server PCM",
                "assessments": row["floor_decisions"]}
    first_pcm = first(events, "event", "first_non_silent_pcm")
    if not first_pcm or str(first_pcm["generation"]) not in row["commits"]:
        return {}
    generation = first_pcm["generation"]
    commits = row["commits"][str(generation)]
    requests = [r for r in row["requests"] if r["generation"] == generation
                and r["observed_ns"] <= first_pcm["observed_ns"]]
    native = next((r for r in requests if r.get("stage") == "speculative_native_turn"), {})
    if not native:
        native = next((r for r in requests if r.get("stage") == "public_speech"), {})
    if not native and len(requests) == 1:
        native = requests[0]
    delivered = [e for e in events if e.get("generation") == generation]
    generated = first(delivered, "event", "first_generated_pcm")
    prepared = first(delivered, "event", "voice_reply_prepared")
    held = first(delivered, "event", "speculative_speech_pcm")
    linked = False
    # A preview transferred across generations needs explicit approval and
    # the same PCM bytes. Hash equality alone cannot authorize a stale draft.
    if generated and generated.get("pcm_sha256"):
        matched = first(delivered, "event", "preview_matched")
        eligible = [e for e in events if e["event"] in ("preview_pcm", "speculative_speech_pcm")
                    and e.get("pcm_sha256") == generated["pcm_sha256"]
                    and e["observed_ns"] <= generated["observed_ns"]
                    and (e["generation"] == generation or
                         (e["event"] == "preview_pcm" and matched and e["observed_ns"] <= matched["observed_ns"]))]
        if len(eligible) == 1:
            held, linked = eligible[0], True
    return {"generation": generation, "commit_ns": commits, "first_text_ns": native.get("first_content_ns"),
            "request_ns": native.get("observed_ns"), "first_received_ns": first_pcm["observed_ns"],
            "first_pcm_ns": generated.get("monotonic_ns", generated["observed_ns"]) if generated else None,
            "reply_prepared_ns": prepared["observed_ns"] if prepared else None,
            "private_pcm_ns": held.get("monotonic_ns", held["observed_ns"]) if held else None,
            "private_pcm_linked": linked, "private_generation": held["generation"] if held else None,
            "token_clock": "first streamed content" if native.get("first_content_ns") else "unobserved",
            "pcm_clock": "first client generated PCM", "assessments": row["floor_decisions"],
            "model_requests": [{"stage": r["stage"], "start_ns": r["observed_ns"], "end_ns": r.get("end_ns"),
                                "first_content_ns": r.get("first_content_ns")} for r in requests]}


def evidence(row, events, blocks, arm):
    if arm.startswith("stock"):
        clock = stock_events(row)
        end = row.get("last_voiced_ns")
    elif "native_timing" in row:
        clock = native_events(row, events, prism=True)
        end = row.get("last_voice_ns")
    else:
        clock = native_events(row, events, prism=False)
        end = row["capture"]["speech_end_ns"]
    start = row.get("started_ns") or row.get("first_voice_ns") or row.get("capture", {}).get("first_packet_ns")
    first_audible = next((b["read_ns"] for b in blocks if b["peak"] >= AUDIBLE_PEAK and start
                          and b["read_ns"] >= start), None)
    if first_audible is None:
        return {"status": "silent", "last_voiced_ns": end}
    if not end or not clock.get("commit_ns") or clock.get("invalid"):
        return {"status": "unattributed", "last_voiced_ns": end, "speaker_ns": first_audible, **clock}
    if first_audible < clock["commit_ns"]:
        return {"status": "precommit_audio", "last_voiced_ns": end, "speaker_ns": first_audible, **clock}
    if clock["commit_ns"] < end or first_audible < end:
        return {"status": "premature_turn", "last_voiced_ns": end, "speaker_ns": first_audible,
                "end_to_audible_ms": (first_audible - end) / 1e6, **clock}
    if row.get("precommit_tool_calls"):
        return {"status": "precommit_dispatch", "last_voiced_ns": end, **clock}
    if row.get("error"):
        return {"status": "error", "last_voiced_ns": end, **clock}
    if not arm.startswith("stock"):
        terminal = row.get("terminal", [])
        relevant = [v for v in terminal + events if v.get("generation") == clock["generation"]]
        if any(v["event"] == "turn_failed" or (v["event"] == "response.done" and v.get("status") == "error")
               for v in relevant):
            return {"status": "turn_failed", "last_voiced_ns": end, "speaker_ns": first_audible,
                    "end_to_audible_ms": (first_audible - end) / 1e6, **clock}
        cancelled = any(v["event"] in {"barge_in", "response.cancel"} for v in relevant)
        if cancelled and "followup" not in row["case"]:
            return {"status": "cancelled", "last_voiced_ns": end, **clock}
    if "followup" in row["case"]:
        injected = row.get("injection_ns") or (row.get("overlap") or {}).get("injected_ns")
        if not injected or not any(injected - 150_000_000 <= b["read_ns"] < injected
                                   and b["peak"] >= AUDIBLE_PEAK for b in blocks):
            return {"status": "missed_interruption", "last_voiced_ns": end, "speaker_ns": first_audible, **clock}
    if not clock.get("first_pcm_ns"):
        return {"status": "incomplete_clock", "last_voiced_ns": end, "speaker_ns": first_audible,
                "end_to_audible_ms": (first_audible - end) / 1e6, **clock}
    overlap = bool(clock.get("private_pcm_linked") and clock["private_pcm_ns"] <= end
                   and clock.get("first_text_ns") and clock["first_text_ns"] <= end)
    if arm.startswith("stock"):
        clock["discarded_requests"] = [e["request"] for e in row["model_events"] if e["event"] == "drop"]
    offsets = {key.removesuffix("_ns") + "_after_end_ms": (value - end) / 1e6
               for key, value in clock.items() if key.endswith("_ns") and value is not None}
    return {"status": "measured", "last_voiced_ns": end, "speaker_ns": first_audible,
            "offsets": offsets,
            "end_to_audible_ms": (first_audible - end) / 1e6,
            "commit_to_audible_ms": (first_audible - clock["commit_ns"]) / 1e6,
            "end_to_content_ms": (clock["first_text_ns"] - end) / 1e6 if clock.get("first_text_ns") else None,
            "content_clock_complete": bool(clock.get("first_text_ns")),
            "end_to_commit_ms": (clock["commit_ns"] - end) / 1e6,
            "pcm_to_monitor_ms": (first_audible - clock["first_pcm_ns"]) / 1e6 if clock.get("first_pcm_ns") else None,
            "early_pcm_trace": overlap, "accepted_overlap": "review_pending" if overlap else "unproven", **clock}


def score(panel, root, arm, continuations=()):
    records = []
    for case in panel:
        directories = [source / case["id"] for source in (root, *continuations)]
        attempts = [path for path in directories if (path / "summary.json").is_file()]
        if len(attempts) > 1:
            raise ValueError("multiple outcomes for the same registration")
        directory = attempts[0] if attempts else directories[0]
        path = directory / "summary.json"
        record = {"id": case["id"], "cohort": case["cohort"], "kind": case.get("kind", "conversation"),
                  "capture_root": str(directory.parent)}
        if not path.is_file():
            record["status"] = "missing"
        else:
            row = json.loads(path.read_text())
            if row["case"] != case:
                raise ValueError("case identity changed")
            if row.get("error") or not (directory / "speaker.wav").exists():
                record.update(status="error", error=row.get("error") or "no monitor capture")
            else:
                events = json.loads((directory / "events.json").read_text()) if (directory / "events.json").exists() else []
                blocks = row.get("monitor_blocks") or json.loads((directory / "speaker-blocks.json").read_text())
                with wave.open(str(directory / "speaker.wav")) as stream:
                    if (stream.getnchannels(), stream.getsampwidth()) != (1, 2):
                        raise ValueError("unexpected speaker format")
                    for block in blocks:
                        raw = stream.readframes(block["pcm_bytes"] // 2)
                        if len(raw) != block["pcm_bytes"]:
                            raise ValueError("monitor block extends past the recording")
                        peak = int(np.abs(np.frombuffer(raw, dtype="<i2").astype(np.int32)).max())
                        if peak != block["peak"]:
                            raise ValueError("speaker monitor peak mismatch")
                    if stream.readframes(1):
                        raise ValueError("unregistered speaker samples")
                record.update(evidence(row, events, blocks, arm))
                if arm.startswith("stock"):
                    initial = case.get("initial", case)
                    waveform = root.parent / initial["pcm"]
                    if hashlib.sha256(waveform.read_bytes()).hexdigest() != initial["sha256"]:
                        raise ValueError("unregistered input PCM")
                    expected_frames = (waveform.stat().st_size + 639) // 640
                    record["input_frames"] = len(row["packets_ns"])
                    record["required_initial_frames"] = expected_frames
                    if record["input_frames"] < expected_frames or not row.get("paired_input_finished", True):
                        record.update(status="truncated_input", accepted_overlap="unproven", early_pcm_trace=False)
                record["speaker_sha256"] = hashlib.sha256((directory / "speaker.wav").read_bytes()).hexdigest()
                record["summary_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
                record["input_sha256"] = case.get("initial", case)["sha256"]
                record["observed_commits"] = (sum(e["event"] == "commit" for e in row["model_events"])
                                              if arm.startswith("stock") else len(row["commits"]))
                if "followup" in case:
                    record["followup_sha256"] = case["followup"]["sha256"]
        records.append(record)
    populations = {}
    for cohort in ("held_human", "development_control"):
        selected = [r for r in records if r["cohort"] == cohort]
        timings = [r["end_to_audible_ms"] for r in selected if r["status"] == "measured"]
        populations[cohort] = {"registered": len(selected), "status": dict(Counter(r["status"] for r in selected)),
                               "measured": len(timings), "under_3000_ms": sum(t < 3000 for t in timings),
                               "median_ms": median(timings) if timings else None}
    measured = [r for r in records if r["status"] == "measured"]
    metrics = {}
    for event in ("request_ns", "first_text_ns", "private_pcm_ns", "commit_ns", "first_pcm_ns",
                  "first_received_ns", "reply_prepared_ns", "speaker_ns"):
        values = [(r[event] - r["last_voiced_ns"]) / 1e6 for r in measured if r.get(event) is not None]
        metrics[event] = {"observed": len(values), "by_last_voice": sum(t <= 0 for t in values),
                          "by_commit": sum(r[event] <= r["commit_ns"] for r in measured if r.get(event) is not None),
                          "median_after_end_ms": median(values) if values else None}
    return {"arm": arm, "populations": populations, "records": records, "timing": metrics,
            "scope": "workstation speaker-monitor architecture timing only, without a reply quality grade"}


def compare(results):
    """Join only identical registrations. Keep all misses in both denominators."""
    if not results or len({r["panel_sha256"] for r in results}) != 1:
        raise ValueError("different or missing registered panels")
    arms = [r["arm"] for r in results]
    if len(set(arms)) != len(arms):
        raise ValueError("duplicate model arm")
    ids = [r["id"] for r in results[0]["records"]]
    if any([r["id"] for r in result["records"]] != ids for result in results):
        raise ValueError("different registered cases or ordering")
    table = []
    for index, key in enumerate(ids):
        matched = {r["arm"]: r["records"][index] for r in results}
        sample = results[0]["records"][index]
        if len({v.get("input_sha256") for v in matched.values() if v.get("input_sha256")}) > 1:
            raise ValueError("mismatched caller waveform")
        table.append({"id": key, "cohort": sample["cohort"], "kind": sample["kind"],
                      "arms": {arm: {k: row.get(k) for k in ("status", "end_to_content_ms", "end_to_commit_ms",
                                "commit_to_audible_ms", "pcm_to_monitor_ms", "end_to_audible_ms",
                                "offsets", "accepted_overlap")} for arm, row in matched.items()}})
    return {"panel_sha256": results[0]["panel_sha256"], "arms": arms, "cases": len(ids),
            "populations": {r["arm"]: r["populations"] for r in results},
            "timing": {r["arm"]: r.get("timing") for r in results}, "rows": table}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--continuation", type=Path, action="append", default=[])
    parser.add_argument("--arm")
    parser.add_argument("--compare", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.compare:
        result = compare([json.loads(path.read_text()) for path in args.compare])
    else:
        if not (args.panel and args.root and args.arm):
            parser.error("provide --compare or --panel, --root and --arm")
        panel = json.loads(args.panel.read_text())
        if len(panel) != len({case["id"] for case in panel}):
            raise ValueError("duplicate case IDs")
        result = score(panel, args.root, args.arm, args.continuation)
        result["panel_sha256"] = hashlib.sha256(args.panel.read_bytes()).hexdigest()
    with args.out.open("x") as output:
        json.dump(result, output, indent=2)
    print(json.dumps(result["populations"]))


if __name__ == "__main__":
    main()
