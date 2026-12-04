"""Cancel a live original Sophon utterance and verify isolated recovery."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import wave
from contextlib import closing
from pathlib import Path

from training_suite.sophon_speech import SAMPLE_RATE, SophonSpeech

INTERRUPTED = (
    "The old station opened just before dawn. A passenger walked past the empty ticket office "
    "and down the long platform. The morning light moved slowly across the bricks and the "
    "gardens on the other side of the railway. A second train would arrive an hour later. "
    "By noon, the wind would pick up and the visitors would gather in the square to listen "
    "to the music and watch the boats crossing the harbor."
)
RECOVERY = "The yellow notebook is on the desk."


def receipt(log: Path, text: str) -> dict | None:
    if log.is_file():
        for line in reversed(log.read_text(encoding="utf-8").splitlines()):
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("rx") == [text]:
                return event
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-url", required=True)
    parser.add_argument("--worker-log", type=Path, required=True, help="The isolated worker's T32_LOG path")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if receipt(args.worker_log, INTERRUPTED) or receipt(args.worker_log, RECOVERY):
        parser.error("use an isolated worker log without earlier matching test sessions")

    worker = SophonSpeech(args.worker_url)
    started = time.monotonic()
    with closing(worker.frames(INTERRUPTED, "en")) as stream:
        initial_pcm = next(frame for frame in stream if any(frame))
        cut_at = time.monotonic()
    cut_return = time.monotonic()
    resumed_at = time.monotonic()
    recovered = bytearray()
    recovered_first_ms = None
    with closing(worker.frames(RECOVERY, "en")) as stream:
        for frame in stream:
            if recovered_first_ms is None and any(frame):
                recovered_first_ms = (time.monotonic() - resumed_at) * 1_000
            recovered.extend(frame)

    interrupted = restored = None
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        interrupted = receipt(args.worker_log, INTERRUPTED)
        restored = receipt(args.worker_log, RECOVERY)
        if interrupted and restored:
            break
        time.sleep(0.05)
    passed = bool(interrupted and interrupted["cancelled"] and restored and not restored["cancelled"] and recovered_first_ms)
    report = {
        "interrupted_first_pcm_ms": (cut_at - started) * 1_000,
        "client_cancel_and_close_ms": (cut_return - cut_at) * 1_000,
        "interrupted_first_pcm_samples": len(initial_pcm) // 2,
        "worker_observed_cancel": interrupted["cancelled"] if interrupted else None,
        "recovered_first_pcm_ms": recovered_first_ms,
        "recovered_pcm_samples": len(recovered) // 2,
        "recovered_pcm_sha256": hashlib.sha256(recovered).hexdigest(),
        "recovered_text": RECOVERY,
        "passed": passed,
    }
    with wave.open(str(args.out.with_suffix(".wav")), "wb") as output:
        output.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
        output.writeframes(recovered)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
