"""Measure native player cancellation against a physical capture on the same clock."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median

import numpy as np
from scipy.signal import resample_poly

from audit_opening_breath import digest, read_pinned, write_json
from score_acoustic_playback_timing import CAPTURE_RATE, NANOSECONDS, best_match, records


def rms_blocks(waveform, width):
    frames = waveform[:len(waveform) // width * width].reshape(-1, width)
    return np.sqrt(np.mean((frames - frames.mean(axis=1, keepdims=True)) ** 2, axis=1))


def measure(take, root, waveform, capture):
    path = root / take["id"]
    journal = path / "anchors.jsonl"
    pcm = path / "capture.pcm"
    events_file = path / "player.jsonl"
    conformance = {file.name: digest(file) for file in (journal, pcm, events_file)}
    rate, channels = capture["rate"], capture["channels"]
    start, *anchors, complete = records(journal)
    frames = np.fromfile(pcm, dtype="<i2").reshape(-1, channels).astype(float)
    events = records(events_file)
    if (start["event"] != "start" or start["rate"] != rate or start["channels"] != channels
            or complete["event"] != "complete" or len(frames) != complete["frames_written"]
            or len(frames) != start["target_frames"] or not anchors):
        raise ValueError(f"Incomplete ALSA capture for {take['id']}")
    positions = np.array([row["frame"] for row in anchors], dtype=np.int64)
    ticks = np.array([row["driver_timestamp_ns"] for row in anchors], dtype=np.int64)
    if np.any(np.diff(positions) <= 0) or np.any(np.diff(ticks) <= 0):
        raise ValueError(f"Invalid ALSA monotonic clock for {take['id']}")
    offsets = ticks - positions * NANOSECONDS // rate
    zero = int(np.median(offsets))
    error = int(np.abs(offsets - zero).max())

    def frame_at(timestamp):
        return (timestamp - zero) * rate / NANOSECONDS

    def time_at(frame):
        return zero + frame * NANOSECONDS // rate

    def only(kind):
        row, = (event for event in events if event["type"] == kind)
        return row["monotonic_ns"]

    opened = only("client.playback_opened")
    expected = waveform[:round(.40 * rate)]
    digital = frames[:, capture["reference_channel"]]
    microphone = frames[:, capture["microphone_channel"]]
    low = round(frame_at(opened) - .1 * rate)
    high = round(frame_at(opened) + .6 * rate)
    digital_at, digital_match = best_match(digital, expected, low, high, absolute=False)
    mic_at, acoustic_match = best_match(microphone, expected, digital_at - rate // 20, digital_at + rate // 5, absolute=True)
    if min(digital_at, mic_at) < rate // 4:
        raise ValueError("The original capture needs a quiet hardware prefix")
    if digital_match < .90 or acoustic_match < .30:
        raise ValueError(f"Original speech did not match the playback and acoustic channels for {take['id']}")
    threshold = max(2, 2 * np.max(np.abs(digital[:rate // 5])))
    digital_nonzero = np.flatnonzero(np.abs(digital) > threshold)
    last_digital = int(digital_nonzero[-1])
    if last_digital >= len(frames) - rate // 2:
        raise ValueError("The hardware capture ended before verifying trailing quiet")
    block = rate // 100
    room = rms_blocks(microphone[:rate // 5], block)
    levels = rms_blocks(microphone, block)
    threshold_raw = max(1.0, float(np.percentile(room, 95)))
    row = {"id": take["id"], "sha256": conformance, "clock_anchor_max_residual_ms": error / 1e6,
           "digital_prefix_correlation": digital_match, "physical_prefix_correlation": acoustic_match,
           "physical_prefix_lag_ms": (mic_at - digital_at) * 1000 / rate,
           "digital_audio_ms": (last_digital - digital_at) * 1000 / rate,
           "room_floor_rms": threshold_raw, "capture_frames": len(frames)}
    if take["cancel_ms"] is None:
        only("client.playback_drained")
        return row, (levels, mic_at, threshold_raw)

    detection = only("client.speech_detected")
    trigger = only("cancel_request")
    stopped = only("client.playback_aborted")
    if not trigger <= detection <= stopped:
        raise ValueError("The induced onset and native cancellation events are out of order")
    trigger_frame = frame_at(detection)
    lag = mic_at - digital_at
    mic_start = max(0, int((trigger_frame - .15 * rate) // block))
    mic_stop = int((last_digital + lag + .45 * rate) // block)
    if mic_stop + 5 > len(levels):
        raise ValueError("Capture ended before the trailing acoustic measurement window")
    thresholds = {}
    for multiplier in (2, 4):
        audible = np.flatnonzero(levels[mic_start:mic_stop] > threshold_raw * multiplier) + mic_start
        if not len(audible) or mic_stop - audible[-1] < 5:
            raise ValueError(f"No verified acoustic tail boundary on {take['id']}")
        end = int(audible[-1])
        thresholds[str(multiplier)] = [(time_at(end * block) - error - detection) / 1e6,
                                      (time_at((end + 1) * block) + error - detection) / 1e6]
    row.update(local_onset_to_player_abort_ms=(stopped - detection) / 1e6,
               local_onset_to_last_digital_ms=(time_at(last_digital) - detection) / 1e6,
               local_onset_to_last_acoustic_block_ms=thresholds,
               clip_position_at_onset_ms=(trigger_frame - mic_at) * 1000 / rate)
    return row, None


def score(args):
    plan = read_pinned(args.registration, args.sha256)
    source = Path(plan["fixture"]["pcm"])
    if digest(source) != plan["fixture"]["pcm_sha256"]:
        raise ValueError("The registered native Talker PCM changed")
    raw = np.fromfile(source, dtype="<i2").astype(float)
    waveform = resample_poly(raw, 2, 3)
    results = [measure(take, args.capture, waveform, plan["capture"]) for take in plan["trials"]]
    control, = (summary for _, summary in results if summary is not None)
    cancelled = [row for row, summary in results if summary is None]
    levels, mic_at, floor = control
    for row in cancelled:
        at = int((mic_at + row["clip_position_at_onset_ms"] * CAPTURE_RATE / 1000) // (CAPTURE_RATE // 100))
        if np.max(levels[at:at + 12]) <= 4 * floor:
            raise ValueError(f"Uninterrupted control has no measured speech after {row['id']} cancellation point")
    bands = [row["local_onset_to_last_acoustic_block_ms"]["2"] for row in cancelled]
    write_json(args.out, {"registration_sha256": args.sha256, "scope": plan["scope"],
                         "control_continued_after_every_cancel_point": True,
                         "median_acoustic_interval_ms_at_twice_room_floor": list(map(median, zip(*bands, strict=True))),
                         "trials": [row for row, _ in results]})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("registration", "capture", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    score(parser.parse_args())
