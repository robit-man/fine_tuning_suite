"""Measure where word-conditioned waveforms change on their original sample clock."""

from argparse import ArgumentParser
from math import log10
from pathlib import Path
from statistics import median
import wave

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json


RATE = 24000
SAMPLES_PER_CODE = 960
REGIONS = ("before", "word", "after")


def read_pcm(replay, entry):
    path = (replay / entry["file"]).resolve(strict=True)
    if not path.is_relative_to(replay) or digest(path) != entry["sha256"]:
        raise ValueError(f"Waveform is outside the registered render or has changed: {path}")
    with wave.open(str(path), "rb") as stream:
        if (stream.getframerate(), stream.getnchannels(), stream.getsampwidth(), stream.getnframes()) != (
                RATE, 1, 2, entry["samples"]):
            raise ValueError(f"Render differs from the registered PCM clock: {path}")
        return np.frombuffer(stream.readframes(stream.getnframes()), dtype="<i2").astype(np.float64)


def dbfs(rms):
    return 20 * log10(rms / 32768) if rms else None


def differences(stock, candidate, start, end):
    if candidate.shape != stock.shape or not 0 <= start < end <= len(stock):
        raise ValueError("The paired waveforms and word bounds require one original sample clock")
    delta = candidate - stock
    regions = {}
    for name, part in zip(REGIONS, (delta[:start], delta[start:end], delta[end:]), strict=True):
        rms = float(np.sqrt(np.mean(part ** 2))) if len(part) else 0.
        regions[name] = {"samples": len(part), "changed_samples": int(np.count_nonzero(part)),
                         "difference_rms_pcm": rms, "difference_rms_dbfs": dbfs(rms)}
    changed = np.flatnonzero(delta)
    before = int(max(0, start - changed[0])) if changed.size else 0
    after = int(max(0, changed[-1] + 1 - end)) if changed.size else 0
    return {"regions": regions, "first_change_before_word_ms": before * 1000 / RATE,
            "last_change_after_word_ms": after * 1000 / RATE}


def audit(args):
    replay = args.replay.resolve()
    config = read_pinned(replay / "manifest.json", args.replay_sha256)
    clock = read_pinned(args.clock, args.clock_sha256)
    timed = {item["id"]: item for item in clock["recordings"]}
    controls = config["conditions"]
    candidates = ("fitted", *controls)
    expected_arms = {"stock", *candidates}
    if len(expected_arms) != len(controls) + 2:
        raise ValueError("The render declares duplicate arm names")
    if [row["id"] for row in config["rows"]] != config["planned_recordings"]:
        raise ValueError("The render does not cover its complete registered training panel")
    results = []
    for row in config["rows"]:
        key = row["id"]
        word = timed[key]
        arms = row["arms"]
        if arms.keys() != expected_arms:
            raise ValueError(f"Render arms differ from the registered comparison for {key}")
        stock = read_pcm(replay, arms["stock"])
        slots = word["stock_focus_codes"]
        if (word["status"] != "aligned" or not slots or slots != list(range(slots[0], slots[-1] + 1))
                or word["stock_codes"] * SAMPLES_PER_CODE != len(stock)
                or word["stock_audio_sha256"] != arms["stock"]["sha256"]):
            raise ValueError(f"Stock PCM and the original word clock differ for {key}")
        start, end = slots[0] * SAMPLES_PER_CODE, (slots[-1] + 1) * SAMPLES_PER_CODE
        measures = {arm: differences(stock, read_pcm(replay, arms[arm]), start, end) for arm in candidates}
        results.append({"id": key, "word": word["focus"], "role": word["role"],
                        "native_word_samples": [start, end], "arms": measures})

    summaries = {}
    for arm in candidates:
        measures = [row["arms"][arm] for row in results]
        regions = {}
        for key in REGIONS:
            region = [row["regions"][key] for row in measures]
            regions[key] = {
                "median_difference_rms_dbfs": dbfs(median(value["difference_rms_pcm"] for value in region)),
                "identical_regions": sum(value["changed_samples"] == 0 for value in region),
                "total_samples": sum(value["samples"] for value in region),
                "changed_samples": sum(value["changed_samples"] for value in region),
            }
        summaries[arm] = {"recordings": len(measures), "regions": regions,
                          "median_first_change_before_word_ms": median(row["first_change_before_word_ms"] for row in measures),
                          "median_last_change_after_word_ms": median(row["last_change_after_word_ms"] for row in measures)}
    write_json(args.out, {"scope": "Sample-domain locality on the registered native word-code clock",
                          "replay_manifest_sha256": args.replay_sha256, "word_clock_sha256": args.clock_sha256,
                          "script_sha256": digest(Path(__file__)), "summaries": summaries, "rows": results})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("replay", "clock", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("replay-sha256", "clock-sha256"):
        parser.add_argument(f"--{name}", required=True)
    audit(parser.parse_args())
