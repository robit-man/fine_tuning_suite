"""Collect paired held-out expressive replies from the Egg's production service."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import time

from replay_egg_duplex_barge import SpeakerMonitor
from replay_egg_production_voice import assess, drained_terminal, play_case, runtime


CUES = ("[laugh]", "[laughter]", "[breath]", "[cough]", "[gasp]", "[sigh]", "[whisper]", "<strong>")


def run(args):
    manifest = json.loads(args.panel.read_text())
    endpoint, info = runtime()
    args.out.mkdir(mode=0o700)
    observations = []
    with (args.out / "rows.jsonl").open("x", buffering=1) as results:
        for item in manifest["cases"]:
            name = item["case"]
            if Path(name).name != name:
                raise ValueError("expressive case name cannot contain a path")
            pcm = (args.pcm / f"{name}.pcm").read_bytes()
            if hashlib.sha256(pcm).hexdigest() != item["pcm_sha256"]:
                raise ValueError(f"expressive PCM digest changed for {name}")
            speaker = args.out / f"{name}.speaker.wav"
            with SpeakerMonitor(info["route"]["sink"], speaker) as monitor:
                start = time.monotonic()
                while not monitor.blocks and time.monotonic() - start < 5:
                    time.sleep(.05)
                if not monitor.blocks:
                    raise RuntimeError("the production ReSpeaker monitor returned no PCM")
                events, expired = play_case(endpoint, pcm, 80, 80, drain_superseded=True)
                time.sleep(.3)
            event_bytes = (json.dumps(events, ensure_ascii=False, indent=2) + "\n").encode()
            (args.out / f"{name}.events.json").write_bytes(event_bytes)
            result = assess({**item, "expected_tool": None}, events, expired)
            prepared = " ".join(result.get("final_reply", ()))
            speaker_pcm = {
                "path": speaker.name, "sha256": hashlib.sha256(speaker.read_bytes()).hexdigest(),
                "captured_audible_pcm": any(row["peak"] >= 200 for row in monitor.blocks),
            }
            result.update(resolved_for_collection=drained_terminal(events) is not None,
                          prepared_expression_cues=[cue for cue in CUES if cue in prepared],
                          trace_sha256=hashlib.sha256(event_bytes).hexdigest(), speaker=speaker_pcm)
            observations.append(result)
            results.write(json.dumps(result, ensure_ascii=False) + "\n")
            print(json.dumps({k: result[k] for k in ("case", "affect", "diagnosis", "completed_speaker_reply",
                                                      "prepared_expression_cues")}), flush=True)
            if not result["resolved_for_collection"]:
                break
    complete = (len(observations) == len(manifest["cases"])
                and all(row["resolved_for_collection"] for row in observations))
    summary = {
        "arm": args.arm, "planned": len(manifest["cases"]), "attempted": len(observations),
        "collection_complete": complete,
        "completed_speaker_replies": sum(row["completed_speaker_reply"] for row in observations),
        "multiple_commit_turns": sum(row["diagnosis"] == "multiple_commits" for row in observations),
        "unwanted_dispatches": sum(row["unexpected_call"] for row in observations),
        "prepared_cue_cases": sum(bool(row["prepared_expression_cues"]) for row in observations),
        "input_manifest_sha256": hashlib.sha256(args.panel.read_bytes()).hexdigest(),
        "route": info,
        "scope": "Production injected speech and ReSpeaker monitor capture for subsequent independent listening.",
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), flush=True)
    return 0 if complete else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "pcm", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--arm", choices=("reference", "expression-adapter", "dialogue-guidance"), required=True)
    raise SystemExit(run(parser.parse_args()))


if __name__ == "__main__":
    main()
