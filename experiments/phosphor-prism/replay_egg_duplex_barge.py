"""Check interruption and resumed speaker playback through the deployed Egg voice service."""

from __future__ import annotations

import argparse
from array import array
import json
from pathlib import Path
import subprocess
import time
from threading import Thread
import wave

from replay_egg_production_voice import TERMINAL, inject, journal, pin_cases, runtime, voice_event


PCM_RATE = 16_000
AUDIBLE_PEAK = 200
MAX_MONITOR_TAIL_MS = 150


class SpeakerMonitor:
    def __init__(self, sink, wav, *, sample_rate=PCM_RATE):
        self.source = f"{sink}.monitor"
        self.wav = wav
        self.sample_rate = sample_rate
        self.block_bytes = sample_rate * 2 // 50
        self.blocks = []

    def __enter__(self):
        self.start_ns = time.monotonic_ns()
        self.process = subprocess.Popen([
            "parec", "--raw", "--format=s16le", f"--rate={self.sample_rate}", "--channels=1",
            "--latency-msec=40", f"--device={self.source}",
        ], stdout=subprocess.PIPE)
        self.reader = Thread(target=self.capture, daemon=True)
        self.reader.start()
        return self

    def __exit__(self, *_):
        self.process.terminate()
        try:
            self.process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            # The isolated monitor may still be blocked in the audio server
            # after the player drains. Close its pipe so the WAV can finalize.
            self.process.kill()
            self.process.wait(timeout=5)
            print(json.dumps({"event": "speaker_monitor_forced_stop", "source": self.source}), flush=True)
        self.reader.join(timeout=3)
        self.process.stdout.close()
        if self.reader.is_alive():
            raise TimeoutError("speaker capture did not finish writing its WAV")

    def capture(self):
        with wave.open(str(self.wav), "wb") as stream:
            stream.setparams((1, 2, self.sample_rate, 0, "NONE", "not compressed"))
            while payload := self.process.stdout.read(self.block_bytes):
                block = payload[:len(payload) // 2 * 2]
                stream.writeframesraw(block)
                peak = max((abs(value) for value in array("h", block)), default=0)
                self.blocks.append({"read_ns": time.monotonic_ns(), "pcm_bytes": len(block), "peak": peak})

    def audible(self, since_ns, before_ns):
        return [row for row in self.blocks
                if since_ns <= row["read_ns"] < before_ns and row["peak"] >= AUDIBLE_PEAK]


class VoiceEvents:
    def __init__(self):
        self.events = []
        self.cursor = journal("-n", "1")[-1]["__CURSOR"]

    def poll(self):
        for row in journal("--after-cursor", self.cursor):
            self.cursor = row["__CURSOR"]
            if event := voice_event(row):
                self.events.append(event)

    def wait(self, predicate, timeout):
        limit = time.monotonic() + timeout
        while time.monotonic() < limit:
            self.poll()
            if match := predicate():
                return match
            time.sleep(.05)
        raise TimeoutError("the production audio service missed a required barge-in milestone")


def one_event(events, name, generation=None):
    return next((event for event in events
                 if event["event"] == name and (generation is None or generation == event.get("generation"))), None)


def classify(events, blocks, *, old, fresh, injection_ns):
    barge = one_event(events, "barge_in", old)
    first = one_event(events, "first_non_silent_pcm", old)
    fresh_pcm = one_event(events, "first_non_silent_pcm", fresh)
    fresh_progress = one_event(events, "progress_voice", fresh)
    completed = one_event(events, "turn_complete", fresh)
    if not first or not barge or not fresh_pcm:
        return {"pass": False, "missing_milestones": True, "prior_generation": old, "reply_generation": fresh}
    barge_ns = barge["monotonic_us"] * 1000
    first_ns = first["monotonic_us"] * 1000
    new_ns = min(event["monotonic_us"] for event in (fresh_pcm, fresh_progress) if event) * 1000
    old_audio = [sample for sample in blocks if first_ns <= sample["read_ns"] < new_ns
                 and sample["peak"] >= AUDIBLE_PEAK]
    restarted_audio = [sample for sample in old_audio if sample["read_ns"] > barge_ns + MAX_MONITOR_TAIL_MS * 1_000_000]
    muted_prior = not restarted_audio and one_event(events, "turn_complete", old) is None
    committed = [row for row in events if row["event"] == "turn_committed"]
    stale_tool = any(row["event"] in {"tool_call", "tool_result"} and row.get("generation") == old
                     and row["monotonic_us"] * 1000 > barge_ns for row in events)
    last_prior_ns = old_audio[-1]["read_ns"] if old_audio else None
    return {
        "pass": bool(not barge["merged"] and muted_prior and completed and not stale_tool and len(committed) == 2
                     and any(sample["read_ns"] < injection_ns for sample in old_audio)),
        "prior_generation": old,
        "reply_generation": fresh,
        "prior_voice_started_before_injection": any(sample["read_ns"] < injection_ns for sample in old_audio),
        "barge_in_detected_after_injection_ms": (barge_ns - injection_ns) / 1e6,
        "last_prior_monitor_read_after_detection_ms": (last_prior_ns - barge_ns) / 1e6 if last_prior_ns else None,
        "last_prior_monitor_read_after_injection_ms": (last_prior_ns - injection_ns) / 1e6 if last_prior_ns else None,
        "post_detection_audible_blocks_past_monitor_tail_limit": len(restarted_audio),
        "monitor_tail_limit_ms": MAX_MONITOR_TAIL_MS,
        "monitor_readback_clock": "local PulseAudio monitor PCM read completion; offset uncalibrated",
        "merged_into_prior_turn": barge["merged"],
        "prior_completed_after_interrupt": one_event(events, "turn_complete", old) is not None,
        "prior_tool_after_interrupt": stale_tool,
        "new_reply_completed": completed is not None,
    }


def run(args):
    _, fixtures = pin_cases(args.panel, args.pcm, 48)
    by_name = {case["case"]: case for case in fixtures}
    initial, followup = by_name[args.initial], by_name[args.followup]
    endpoint, runtime_info = runtime()
    args.out.mkdir(mode=0o700)
    tracker = VoiceEvents()
    fault = None
    old = fresh = injected = None
    with SpeakerMonitor(runtime_info["route"]["sink"], args.out / "speaker.wav") as monitor:
        try:
            tracker.wait(lambda: bool(monitor.blocks), 5)
            inject(endpoint, initial["pcm"])
            started = tracker.wait(lambda: one_event(tracker.events, "first_non_silent_pcm"), args.timeout)
            old = started["generation"]
            first_ns = started["monotonic_us"] * 1000
            tracker.wait(lambda: monitor.audible(first_ns, time.monotonic_ns()), 5)
            if any(event["event"] in TERMINAL and event.get("generation") == old for event in tracker.events):
                raise RuntimeError("the first reply completed before its monitored interruption")
            injected = time.monotonic_ns()
            inject(endpoint, followup["pcm"])
            tracker.wait(lambda: one_event(tracker.events, "barge_in", old), 6)
            committed = tracker.wait(lambda: next((event for event in tracker.events
                if event["event"] == "turn_committed" and event["generation"] > old), None), 6)
            fresh = committed["generation"]
            tracker.wait(lambda: any(event["event"] in TERMINAL and event.get("generation") == fresh
                                     for event in tracker.events), args.timeout)
            time.sleep(.35)
        except (RuntimeError, TimeoutError) as error:
            fault = str(error)
        finally:
            tracker.poll()
    summary = {
        "initial": {"case": args.initial, "pcm_sha256": initial["sha256"]},
        "interrupting": {"case": args.followup, "pcm_sha256": followup["sha256"]},
        "input_scope": "paced 16 kHz PCM through the live production voice fixture socket",
        "output_scope": monitor.source,
        "collection_complete": fault is None,
        "error": fault,
        **(classify(tracker.events, monitor.blocks, old=old, fresh=fresh, injection_ns=injected)
           if injected is not None and fresh is not None else {"pass": False}),
    }
    expected = [followup["expected_tool"]] if followup["expected_tool"] else []
    calls = [name for event in tracker.events if event["event"] == "tool_call"
             and event.get("generation") == fresh for name in event["names"]]
    results = [event for event in tracker.events if event["event"] == "tool_result" and event.get("generation") == fresh]
    summary["expected_followup_tools"] = expected
    summary["followup_tools"] = calls
    summary["followup_successful_receipts"] = [event["name"] for event in results if event["status"] == "ok"]
    summary["followup_tool_status_check"] = (
        fresh is not None and calls == expected and len(results) == len(expected)
        and summary["followup_successful_receipts"] == expected
    )
    for label, value in (("events", tracker.events), ("speaker-blocks", monitor.blocks), ("summary", summary)):
        (args.out / f"{label}.json").write_text(json.dumps(value, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 1 if fault else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "pcm", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--initial", required=True)
    parser.add_argument("--followup", required=True)
    parser.add_argument("--timeout", type=int, default=130)
    raise SystemExit(run(parser.parse_args()))


if __name__ == "__main__":
    main()
