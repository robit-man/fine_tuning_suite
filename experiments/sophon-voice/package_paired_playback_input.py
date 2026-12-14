"""Package a playback-screened two-channel detector for the native microphone client."""

from argparse import ArgumentParser
from itertools import product
from pathlib import Path

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from compare_quiet_caller_detectors import pinned
from fit_quiet_caller_onset import LEVELS
from training_suite.sophon_vad import _SOPHON_VAD_SHA256


def build(args):
    result = read_pinned(args.qualification, args.qualification_sha256)
    plan = read_pinned(args.registration, result["registration_sha256"])
    summary = result["summary"]
    controls = [row for row in result["rows"] if row["sample"] is None]
    registered = {take["id"] for take in plan["playback"]}
    callers = {entry["id"] for entry in plan["callers"]}
    expected = set(product(registered, callers, LEVELS)) | {(clip, None, None) for clip in registered}
    actual = [(row["clip"], row["sample"], row["level_db"]) for row in result["rows"]]
    if (result["passed"] is not True or result["threshold"] != plan["threshold"]
            or not callers or not controls or len(actual) != len(expected) or set(actual) != expected
            or summary["controls"] != len(registered) or summary["callers"] != len(expected) - len(registered)
            or any(row["candidate"]["onsets"] or row["candidate"]["commits"] for row in controls)
            or summary["candidate"]["complete"] < summary["stock"]["complete"]):
        raise ValueError("Package a passed physical playback and recorded-caller screen at the frozen threshold")
    fit = pinned(plan["fit"])
    registration = pinned(plan["fit_registration"])
    array = pinned(registration["array_plan"])
    selection = pinned(registration["selection_before_opening"])
    sources = pinned(array["sources"])
    recordings = pinned(sources["recordings"])
    original = pinned(recordings["original"])
    capture = pinned(original["assets"]["echo"])
    if (fit["registration_sha256"] != plan["fit_registration"]["sha256"]
            or fit["channels"] != [capture["microphone_channel"], selection["selected_channel"]]
            or registration["second_filter"]["sha256"] != selection["selected_weights_sha256"]
            or original["assets"]["silero"]["sha256"] != _SOPHON_VAD_SHA256):
        raise ValueError("Use the registered microphone order, echo filters and native Silero model")

    filters = []
    for spec in (sources["linear_filter"], registration["second_filter"]):
        path = Path(spec["path"])
        if digest(path) != spec["sha256"]:
            raise ValueError("The registered echo filter changed")
        filters.append(np.load(path, allow_pickle=False).tolist())
    fitted = dict(fit["calibration"]["two_channel"]["model"])
    fitted["intercept"], = fitted["intercept"]
    route = {"alsa_device": args.alsa_device, "playback_sink": args.playback_sink, "microphone_channels": fit["channels"]}
    route.update({key: capture[key] for key in ("sample_rate_hz", "channels", "reference_channel")})
    profile = {
        "schema": 2,
        "capture": route,
        "echo_filters": filters,
        "onset": {"threshold": plan["threshold"], "fit": fitted},
        "sources": {"fit_sha256": plan["fit"]["sha256"], "qualification_sha256": args.qualification_sha256},
    }
    if args.playback_floor is not None:
        if not 0 <= args.playback_floor < 1:
            raise ValueError("The measured playback floor must be between zero and full scale")
        profile["playback_floor"] = args.playback_floor
    if args.playback_hold_ms:
        if args.playback_hold_ms < 0 or args.playback_floor is None:
            raise ValueError("An idle hold requires a nonnegative duration and measured playback floor")
        profile["playback_hold_ms"] = args.playback_hold_ms
    write_json(args.out, profile)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("registration", "qualification", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("qualification-sha256", "alsa-device", "playback-sink"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--playback-floor", type=float, help="Keep stock speech detection below this measured playback peak")
    parser.add_argument("--playback-hold-ms", type=int, default=0, help="Retain paired detection after playback stops")
    build(parser.parse_args())
