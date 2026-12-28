"""Replay a frozen second utterance against the first audible speaker output."""

from __future__ import annotations

import hashlib
import time

from replay_egg_duplex_barge import AUDIBLE_PEAK


def recording(root, fixture):
    raw = (root / fixture["pcm"]).read_bytes()
    if not raw or len(raw) % 2 or hashlib.sha256(raw).hexdigest() != fixture["sha256"]:
        raise ValueError("frozen replay waveform changed")
    return raw


def play_pair(case, base, service, start, monitor, play, *, prism):
    """Keep the first reply's generation and actual monitor clock across both inputs."""
    first_kind = "client.first_pcm_received" if prism else "first_non_silent_pcm"
    terminal = {"response.cancel", "client.playback_drained"} if prism else {"barge_in", "turn_complete", "turn_failed"}
    # The previous response can still be draining when a new recording
    # starts. Only a failure on this case's committed turn can end its wait.
    commit_kind = "input.committed" if prism else "turn_committed"

    def trigger(rows):
        committed = set()
        for row in rows[start:]:
            event = row["event"]
            if event in (first_kind, "microphone_reconnecting"):
                return row
            if event == commit_kind:
                committed.add(row["generation"])
            elif event in ("turn_failed", "response.done") and row.get("generation") in committed:
                if row.get("status") != "cancelled":
                    return row
        return None

    first = service.wait(trigger, 180)
    if first["event"] != first_kind:
        raise TimeoutError("initial speaker playback unavailable after " + first["event"])
    old = first["generation"]
    # Service.wait uses None to mean pending. A monitor can legitimately
    # return an empty list until the first audio reaches the speaker.
    audible = service.wait(lambda _: next(iter(monitor.audible(first["observed_ns"], time.monotonic_ns())), None), 5)
    scheduled = audible["read_ns"] + case.get("delay_ms", 250) * 1_000_000
    time.sleep(max(0., (scheduled - time.monotonic_ns()) / 1e9))
    if any(r.get("generation") == old and r["event"] in terminal for r in service.events[start:]):
        raise TimeoutError("initial reply ended before the registered follow-up")
    followup = recording(base, case["followup"])
    injected = time.monotonic_ns()
    capture = play(followup)
    return {"first_generation": old, "scheduled_ns": scheduled, "injected_ns": injected,
            "first_speaker_ns": audible["read_ns"], "followup_sha256": case["followup"]["sha256"],
            "followup_capture": capture, "trigger_error_ms": (injected - scheduled) / 1e6}


def overlap_evidence(pair, rows, blocks, *, prism):
    """Do not attribute already playing audio to the new turn."""
    if pair is None:
        return None
    old = pair["first_generation"]
    submitted = pair["injected_ns"]
    terminal = "client.playback_drained" if prism else "turn_complete"
    cancelled = "response.cancel" if prism else "barge_in"
    commit = "input.committed" if prism else "turn_committed"
    previous = [r for r in rows if r.get("generation") == old]
    commits = [r["generation"] for r in rows if r["event"] == commit]
    audible = [b["read_ns"] for b in blocks if b["peak"] >= AUDIBLE_PEAK]
    return {**pair, "speaker_active_at_injection": any(submitted - 150_000_000 <= t < submitted for t in audible),
            "old_completed": any(r["event"] == terminal for r in previous),
            "old_interrupted": any(r["event"] == cancelled for r in previous),
            "commit_generations": commits,
            "retained_floor": commits == [old] and any(r["event"] == terminal for r in previous)
            and not any(r["event"] == cancelled for r in previous),
            "backchannel_events": [r for r in rows if r["event"] in {"backchannel", "client.backchannel"}],
            "tool_results": [r for r in rows if r["event"] == "tool.result" or r["event"] == "tool_result"]}
