"""Replay a spoken correction during the Egg's private draft window."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

from replay_egg_duplex_barge import SpeakerMonitor
from replay_egg_production_voice import assess, play_case, runtime


def score_revision(events):
    commits = [event for event in events if event["event"] == "turn_committed"]
    drafts = [event for event in events if event["event"] == "draft_started"]
    revised = {event["generation"] for event in events if event["event"] == "draft_revised"}
    committed = {event["generation"]: event["monotonic_us"] for event in commits}
    prior_outputs = [event["event"] for event in events if event["event"] in {
        "tool_call", "tool_result", "first_non_silent_pcm",
    } and (event.get("generation") not in committed
           or event["monotonic_us"] < committed[event["generation"]])]
    draft_generations = {event["generation"] for event in drafts}
    revised_only = bool(revised) and revised <= draft_generations and not revised & committed.keys()
    return {
        "committed_turns": len(commits),
        "revised_generations": sorted(revised),
        "precommit_or_stale_outputs": prior_outputs,
        "revision_fence_passed": len(commits) == 1 and revised_only and not prior_outputs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "pcm", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    fixture = json.loads(args.manifest.read_text())
    pcm = args.pcm.read_bytes()
    if hashlib.sha256(pcm).hexdigest() != fixture["pcm_sha256"]:
        raise ValueError("revision fixture PCM digest changed")
    endpoint, info = runtime()
    args.out.mkdir(mode=0o700)
    speaker = args.out / "speaker.wav"
    with SpeakerMonitor(info["route"]["sink"], speaker) as monitor:
        end = time.monotonic() + 5
        while not monitor.blocks and time.monotonic() < end:
            time.sleep(.05)
        if not monitor.blocks:
            raise RuntimeError("the production ReSpeaker monitor returned no PCM")
        events, overdue = play_case(endpoint, pcm, 80, 65)
        time.sleep(.3)
    outcome = assess({"case": "workshop-revision", "prompt": fixture["transcript"], "expected_tool": None},
                     events, overdue)
    summary = {
        **score_revision(events), "collection_complete": outcome["terminal_event"] is not None,
        "expected_latest_fact": fixture["latest_fact"],
        "transcript": outcome.get("transcript"), "prepared_reply": outcome.get("final_reply"),
        "native_calls": outcome["all_native_calls"], "completed_speaker_reply": outcome["completed_speaker_reply"],
        "speaker_monitor_heard_pcm": any(block["peak"] >= 200 for block in monitor.blocks),
        "speaker_sha256": hashlib.sha256(speaker.read_bytes()).hexdigest(),
        "pcm_sha256": fixture["pcm_sha256"], "semantic_recovery": "requires independent review",
        "scope": "Paced fixture PCM through production capture and the ReSpeaker monitor.",
    }
    for label, value in (("events", events), ("speaker-blocks", monitor.blocks), ("summary", summary)):
        (args.out / f"{label}.json").write_text(json.dumps(value, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    raise SystemExit(0 if summary["collection_complete"] else 1)


if __name__ == "__main__":
    main()
