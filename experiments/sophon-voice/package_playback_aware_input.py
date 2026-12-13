"""Bind a fitted echo filter and caller detector to one synchronized hardware route."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json


def build(args):
    capture = read_pinned(args.capture, args.capture_sha256)
    echo = read_pinned(args.echo, args.echo_sha256)
    onset = read_pinned(args.onset, args.onset_sha256)
    training = read_pinned(args.onset_registration, onset["registration_sha256"])
    if (
        echo["registration_sha256"] != args.capture_sha256
        or echo["fit"] != training["fitting_playback"]
        or echo["held"] != training["held_playback"]
        or training["frame_ms"] != 32
        or training["consecutive_frames_to_admit"] != 8
    ):
        raise ValueError("Bind the echo and onset fits to the same playback partition and frame clock")
    weights = args.echo.parent / "echo-filter.npy"
    if digest(weights) != echo["weights_sha256"]:
        raise ValueError("The causal echo filter changed after fitting")
    candidate = onset["candidates"]["reference-spectrum"]
    fitted = dict(candidate["fit"])
    intercept, = fitted["intercept"]
    fitted["intercept"] = intercept
    write_json(args.out, {
        "schema": 1,
        "capture": {
            "alsa_device": args.alsa_device,
            "playback_sink": args.playback_sink,
            **{key: capture[key] for key in ("sample_rate_hz", "channels", "microphone_channel", "reference_channel")},
        },
        "echo_filter": np.load(weights, allow_pickle=False).tolist(),
        "onset": {"threshold": candidate["threshold"], "fit": fitted},
        "continuation": "webrtc-mode-2" if args.supplemental_continuation else None,
        "playback_floor": args.playback_floor,
        "sources": {
            "capture_sha256": args.capture_sha256,
            "echo_sha256": args.echo_sha256,
            "onset_sha256": args.onset_sha256,
        },
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("capture", "echo", "onset", "onset-registration", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("capture-sha256", "echo-sha256", "onset-sha256", "alsa-device", "playback-sink"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--playback-floor", type=float, required=True, help="Measured peak digital idle floor at full scale")
    parser.add_argument("--supplemental-continuation", action="store_true",
                        help="Allow WebRTC to retain a turn after its original onset is accepted")
    build(parser.parse_args())
