"""Run the opening-breath guard through the Suite speech client and native websocket."""

import argparse
import asyncio
import json
from pathlib import Path
from time import monotonic

from replay_stream_stop import raw_replay, save_case
from training_suite.sophon_speech import SophonSpeech


def replay(args):
    cases = json.loads(args.panel.read_text())["cases"]
    if args.reverse:
        cases = list(reversed(cases))
    client = SophonSpeech(args.url, timeout_s=25, refresh_on_pcm=True)
    for _ in client.frames("The blue pin is over there.", "en"):
        pass
    with (args.out / f"{args.arm}.jsonl").open("x") as log:
        for case in cases:
            name, language = (case[key] for key in ("id", "language"))
            cancel = case.get("cancel", False)
            if "schedule" in case:
                frames, event = asyncio.run(raw_replay(args.url, language, case["schedule"],
                                                       case.get("wait_for_pcm_index"), cancel))
                path = "native Talker websocket"
            else:
                started = monotonic()
                frames, receptions = [], []
                for pcm in client.frames(case["text"], language):
                    frames.append(pcm)
                    receptions.append({"seconds": monotonic() - started, "samples": len(pcm) // 2})
                event = {
                    "started_at": started, "end_seconds": monotonic() - started,
                    "first_pcm": receptions[0]["seconds"] if receptions else None,
                    "rx": receptions, "submitted_input": case["text"],
                }
                path = "Fine-Tuning Suite speech client to native Talker websocket"
            save_case(args.out, log, name, language, args.arm, path, frames, event, expect_cancel=cancel)
            print(args.arm, name, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--url", required=True)
    parser.add_argument("--arm", choices=("stock", "stop-consensus", "causal", "breath-lead", "breath-local",
                                          "lexical-handoff", "handoff-stop-consensus"), required=True)
    parser.add_argument("--reverse", action="store_true")
    replay(parser.parse_args())
