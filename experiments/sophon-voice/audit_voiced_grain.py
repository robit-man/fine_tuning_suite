"""Measure acoustic periodicity on matched words and the exact audition files."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median

import numpy as np
import parselmouth
import soundfile

from admit_whisper_word_pairs import supported_words
from audit_opening_breath import digest, read_pinned, write_json
from confirm_four_affect_strength import clock_transcripts


def inventory(path, checksum):
    if digest(path) != checksum:
        raise ValueError(f"Original waveform changed: {path}")
    samples, rate = soundfile.read(path, dtype="float64")
    if rate != 24000 or samples.ndim != 1 or len(samples) < round(.07 * rate):
        raise ValueError("Expected original 24 kHz mono speech")
    sound = parselmouth.Sound(samples, sampling_frequency=rate)
    hnr = sound.to_harmonicity_ac(time_step=.01, minimum_pitch=75., silence_threshold=.1, periods_per_window=4.5)
    pitch = sound.to_pitch_ac(time_step=.01, pitch_floor=75., pitch_ceiling=500.)
    return {"times": hnr.xs(), "hnr": hnr.values.ravel(), "pitch": pitch.selected_array["frequency"],
            "pitch_times": pitch.xs(), "duration_s": len(samples) / rate,
            "peak": float(abs(samples).max()), "near_full_scale": int(np.count_nonzero(abs(samples) > .999))}


def window(data, start, end):
    if start >= end:
        return None
    pitch = np.interp(data["times"], data["pitch_times"], data["pitch"], left=0., right=0.)
    valid = ((data["times"] >= start) & (data["times"] < end) & (data["hnr"] > -100) & (pitch >= 75.))
    selected = data["hnr"][valid]
    if len(selected) < 3:
        return None
    jumps = valid[1:] & valid[:-1]
    ratios = pitch[1:][jumps] / pitch[:-1][jumps]
    return {"frames": int(len(selected)), "hnr_median_db": float(np.median(selected)),
            "hnr_p10_db": float(np.quantile(selected, .1)), "pitch_jump_opportunities": int(len(ratios)),
            "pitch_jumps_over_three_semitones": int(np.count_nonzero(np.abs(12 * np.log2(ratios)) > 3.))}


def provider_panel(root, pin):
    plan = read_pinned(root / "plan.json", pin)
    ctc_input = root / "ctc-input.json"
    read_pinned(ctc_input, plan["ctc_input_sha256"])
    catalog = read_pinned(root / "whisper-input.json", plan["whisper_input_sha256"])
    ctc_path, whisper_path = root / "ctc/summary.json", root / "whisper.json"
    ctc, whisper = (read_pinned(path, digest(path)) for path in (ctc_path, whisper_path))
    if (ctc["input_sha256"] != plan["ctc_input_sha256"] or whisper["catalog_sha256"] != plan["whisper_input_sha256"]
            or ctc["device"] != "cpu" or whisper["device"] != "cpu" or whisper["temperature_fallback"]):
        raise ValueError("Both word clocks must bind the same archived provider PCM")
    clips = {row["id"]: row for row in catalog["cases"]}
    clock_transcripts(ctc, clips, "ctc")
    clock_transcripts(whisper, clips, "whisper")
    a = {row["parent"]: row for row in ctc["rows"]}
    b = {row["id"]: row for row in whisper["rows"]}
    cases = []
    for number, case in enumerate(plan["cases"], 1):
        arms = case["arms"]
        if len(arms) != 3:
            raise ValueError("Require the reproducible same-script three-route archive")
        takes = {arm: inventory(root / clips[key]["file"], clips[key]["waveform_sha256"]) for arm, key in arms.items()}
        anchors = {arm: supported_words(case["text"], a[key], b[key]) for arm, key in arms.items()}
        shared = set.intersection(*(set(intervals) for intervals in anchors.values()))
        measurements = []
        for index in sorted(shared):
            compared = {}
            for arm, intervals in anchors.items():
                start, end = intervals[index]["start_s"], intervals[index]["end_s"]
                # Leave the less certain consonant boundaries outside the word window.
                margin = min(.02, (end - start) / 5.)
                compared[arm] = window(takes[arm], start + margin, end - margin)
            if all(compared.values()):
                measurements.append({"word_index": index, "arms": compared})
        cases.append({"id": case["id"], "supported_on_all_word_clocks": len(shared), "measurements": measurements,
                      "audio": {arm: {key: take[key] for key in ("duration_s", "peak", "near_full_scale")}
                                for arm, take in takes.items()}})
        print(f"{number}/{len(plan['cases'])} {case['id']}: {len(measurements)} shared voiced word windows", flush=True)
    pairs = [sample for case in cases for sample in case["measurements"]]
    metrics = {}
    for arm in ("phosphor", "eleven-v4", "eleven-v4-turbo"):
        rows = [sample["arms"][arm] for sample in pairs]
        comparison = [row["hnr_median_db"] - sample["arms"]["phosphor"]["hnr_median_db"]
                      for row, sample in zip(rows, pairs, strict=True)]
        metrics[arm] = {"common_words": len(rows), "median_word_hnr_db": median(row["hnr_median_db"] for row in rows) if rows else None,
                        "median_paired_hnr_difference_vs_phosphor_db": median(comparison) if rows else None,
                        "median_word_hnr_p10_db": median(row["hnr_p10_db"] for row in rows) if rows else None,
                        "pitch_jumps": sum(row["pitch_jumps_over_three_semitones"] for row in rows),
                        "pitch_jump_opportunities": sum(row["pitch_jump_opportunities"] for row in rows)}
    return {"plan_sha256": pin, "ctc_sha256": digest(ctc_path), "whisper_sha256": digest(whisper_path),
            "cases": cases, "metrics": metrics}


def inspect_audition(playlist, pin):
    data = read_pinned(playlist, pin)
    takes = []
    for track in data["tracks"]:
        pcm = inventory(Path(track["path"]), track["sha256"])
        takes.append({"group": track["group"], "label": track["label"], "sha256": track["sha256"],
                      "periodicity": window(pcm, 0., pcm["duration_s"]),
                      **{key: pcm[key] for key in ("duration_s", "peak", "near_full_scale")}})
    return {"playlist_sha256": pin, "takes": takes}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("panel", "playlist", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--playlist-sha256", required=True)
    args = parser.parse_args()
    write_json(args.out, {"scope": "Paired periodicity diagnostic. Phosphor and ElevenLabs use different voices. Requested unvoiced sounds and perceptual grain are evaluated separately.",
                          "parselmouth_version": parselmouth.__version__,
                          "provider": provider_panel(args.panel, args.plan_sha256),
                          "audition": inspect_audition(args.playlist, args.playlist_sha256)})
