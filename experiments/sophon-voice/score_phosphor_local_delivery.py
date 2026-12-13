"""Measure how local delivery directions affect the registered words and nearby speech."""

from argparse import ArgumentParser
from collections import Counter
from datetime import date
from os.path import commonpath
from pathlib import Path
import re
from statistics import median

import librosa
import numpy as np
import soundfile

from audit_opening_breath import digest, read_pinned, write_json


RATE = 24000
HOP = 240
DIGITS = "zero one two three four five six seven eight nine".split()
CLOCKS = ("ctc", "whisper")
ARMS = ("neutral", "directed")


def words(text):
    tokens = re.findall(r"[a-z]+(?:'[a-z]+)*|[0-9]+", text.casefold().replace("’", "'"))
    return [word for token in tokens for word in ([DIGITS[int(ch)] for ch in token] if token.isdecimal() else [token])]


def locate(case, observations):
    reference, focus = words(case["text"]), words(case["focus"])
    starts = [i for i in range(len(reference)) if reference[i:i + len(focus)] == focus]
    if len(starts) != 1 or not focus:
        raise ValueError("Expected a single registered focus span")
    start, stop = starts[0], starts[0] + len(focus)
    lo, hi = max(0, start - 1), min(len(reference), stop + 1)
    context = reference[lo:hi]
    timed = [(token, word) for word in observations for token in words(word["word"])]
    recognized = [token for token, _ in timed]
    starts = [i for i in range(len(timed)) if recognized[i:i + len(context)] == context]
    if len(starts) != 1:
        return None
    aligned = [word for _, word in timed[starts[0]:starts[0] + len(context)]]
    if any("posterior_mean" in word and word["posterior_mean"] < .70 for word in aligned):
        return None
    left = start - lo
    right = left + len(focus)
    focus_interval = (aligned[left]["start_s"], aligned[right - 1]["end_s"])
    neighbors = [(word["start_s"], word["end_s"]) for word in aligned[:left] + aligned[right:]]
    following = aligned[right]["start_s"] if right < len(aligned) else None
    return {"focus": focus_interval, "neighbors": neighbors, "after": following, "focus_words": len(focus)}


def get_audio(index_path, take):
    path = (index_path.parent / take["file"]).resolve()
    if not path.is_relative_to(index_path.parent.resolve()) or digest(path) != take["sha256"]:
        raise ValueError(f"Capture audio changed for {take['case']}")
    pcm, rate = soundfile.read(path, dtype="float64")
    if rate != RATE or pcm.shape != (take["samples"],) or not np.isfinite(pcm).all():
        raise ValueError(f"Expected original finite mono {RATE} Hz audio for {take['case']}")
    pitch, voiced, _ = librosa.pyin(pcm, sr=RATE, fmin=65, fmax=475, frame_length=1536, hop_length=HOP)
    return pcm, pitch, voiced, np.arange(len(pitch)) * HOP


def region(signal, pitch, voiced, clock, intervals, word_count):
    samples = energy = 0
    measure = np.zeros(clock.shape, dtype=bool)
    for start, stop in intervals:
        lo, hi = (round(value * RATE) for value in (start, stop))
        if not 0 <= lo < hi <= len(signal):
            return None
        samples += hi - lo
        energy += float(np.sum(signal[lo:hi] ** 2))
        measure |= (clock >= lo) & (clock < hi)
    if np.count_nonzero(measure) < 2:
        return None
    voiced_frequencies = pitch[measure & voiced & np.isfinite(pitch)]
    return {"mean_word_ms": 1000 * samples / (RATE * word_count),
            "power_dbfs": float(10 * np.log10(max(energy / samples, 1e-12))),
            "voiced_fraction": len(voiced_frequencies) / int(np.count_nonzero(measure)),
            "median_pitch_hz": float(np.median(voiced_frequencies)) if len(voiced_frequencies) >= 3 else None}


def after_gap(pcm, end, next_start, power_db):
    if next_start is None:
        return None, None
    duration = 1000 * (next_start - end)
    lo, hi = (round(value * RATE) for value in (end, next_start))
    if not 0 <= lo < hi <= len(pcm):
        return duration, 0.
    silence_threshold = 10 ** ((power_db - 24) / 10)
    window_count = (hi - lo) // HOP
    if not window_count:
        return duration, 0.
    energy = np.mean(pcm[lo:lo + HOP * window_count].reshape(-1, HOP) ** 2, axis=1)
    return duration, float(1000 * HOP * np.count_nonzero(energy < silence_threshold) / RATE)


def measure(signal, interval):
    if interval is None:
        return {"status": "no_unique_recognized_neighborhood"}
    target = region(*signal, [interval["focus"]], interval["focus_words"])
    neighbors = region(*signal, interval["neighbors"], len(interval["neighbors"]))
    if target is None or neighbors is None:
        return {"status": "unusable_clock_geometry"}
    a, b = target["median_pitch_hz"], neighbors["median_pitch_hz"]
    gap, quiet = after_gap(signal[0], interval["focus"][1], interval["after"], neighbors["power_dbfs"])
    return {"status": "scored", "word_timing": interval, "target": target, "neighbors": neighbors,
            "contrast": {"relative_power_db": target["power_dbfs"] - neighbors["power_dbfs"],
                         "relative_voiced_fraction": target["voiced_fraction"] - neighbors["voiced_fraction"],
                         "relative_duration_ratio": target["mean_word_ms"] / neighbors["mean_word_ms"],
                         "relative_pitch_st": 12 * float(np.log2(a / b)) if a and b else None,
                         "neighbor_voiced_fraction": neighbors["voiced_fraction"],
                         "after_gap_ms": gap, "after_quiet_ms": quiet}}


def difference(neutral, directed):
    if neutral["status"] != "scored" or directed["status"] != "scored":
        return None
    a, b = neutral["contrast"], directed["contrast"]
    return {name: b[name] - a[name] if a[name] is not None and b[name] is not None else None for name in a}


def diagnostic(family, delta, limits):
    if delta is None:
        return None
    if family == "mid-sentence-whisper":
        return (delta["relative_voiced_fraction"] <= -limits["whisper_relative_voiced_fraction_drop"]
                and abs(delta["neighbor_voiced_fraction"]) <= limits["whisper_neighbor_absolute_voiced_fraction_max"])
    if family == "deliberate-pause":
        return (delta["after_quiet_ms"] >= limits["pause_quiet_increase_ms"]
                if delta["after_quiet_ms"] is not None else None)
    if family == "underlined-word":
        pitch = delta["relative_pitch_st"]
        return (delta["relative_power_db"] >= limits["emphasis_relative_level_increase_db"]
                or pitch is not None and pitch >= limits["emphasis_relative_f0_increase_st"])
    return None


def registrations(path, pin):
    config = read_pinned(path, pin)
    sources = config["sources"]
    inputs = {key: read_pinned(Path(entry["path"]), entry["sha256"]) for key, entry in sources.items()}
    for arm in ARMS:
        capture = inputs[f"{arm}_capture"]
        if capture["registration_sha256"] != sources["registration"]["sha256"]:
            raise ValueError("The capture must share the registered benchmark")
    return config, inputs


def index_clock(arm, name, receipt):
    field = "parent" if name == "ctc" else "id"
    index = {row[field]: row for row in receipt["rows"]}
    if len(index) != len(receipt["rows"]):
        raise ValueError(f"Duplicate {arm} {name} clock entries")
    return index


def summary(rows, family):
    entries = [row for row in rows if row["family"] == family]
    scored = [row for row in entries if row["both_clocks_scored"]]
    fields = next((delta.keys() for row in entries for delta in row["delta"].values() if delta is not None), ())
    medians = {}
    for field in fields:
        aligned = [np.mean(values) for row in scored
                   if None not in (values := [row["delta"][name][field] for name in CLOCKS])]
        if aligned:
            medians[field] = {"value": float(median(aligned)), "compared": len(aligned)}
    return {"registered": len(entries), "both_clocks_scored": len(scored),
            "identical_waveforms": sum(row["identical_waveform"] for row in entries),
            "diagnostics": dict(Counter(row["diagnostic"] for row in entries)), "paired_medians": medians}


def report_manifest(args, config, cases, takes):
    capture_roots = {arm: Path(config["sources"][f"{arm}_capture"]["path"]).parent for arm in ARMS}
    root = Path(commonpath((args.out.resolve().parent, *capture_roots.values())))
    rows, coverage = [], []
    for name in config["families"]:
        for label, measure, detail in (
                ("Both word clocks", "both_clocks_scored", "Local acoustics could be compared at both word clocks."),
                ("Identical PCM", "identical_waveforms", "The original neutral and directed WAV digests matched."),
                ("Acoustic screen passed", "diagnostics/passes_on_both", "Both clocks supported the registered local diagnostic.")):
            if measure.startswith("diagnostics/") and name == "uneven-news-transition":
                continue
            value = f"/families/{name}/{measure}"
            if measure.startswith("diagnostics/"):
                detail = "Both clocks met the predeclared acoustic threshold. The figure is diagnostic."
            coverage.append({"group": name.replace("-", " ").capitalize(), "name": label, "detail": detail,
                             "candidate": {"value": {"source": "score", "pointer": value},
                                           "denominator": {"source": "score", "pointer": f"/families/{name}/registered"}}})
    for key in config["cases"]:
        case = cases[key]
        tracks = []
        for arm in ARMS:
            take = takes[arm][key]
            if "error" not in take:
                tracks.append({"label": arm.capitalize(),
                               "path": str((capture_roots[arm] / take["file"]).relative_to(root)),
                               "sha256": take["sha256"]})
        if tracks:
            rows.append({"id": key, "reference": case["text"], "direction": case["direction"], "tracks": tracks,
                         "queue_text": takes["directed"][key]["controls"]["registered_request"]["prompt"]})
    write_json(args.manifest_out, {"schema": 1, "title": "Local delivery on registered Phosphor prompts",
                                  "date": date.today().isoformat(), "scope": config["scope"],
                                  "summary": "Measured the marked words and their neighbors using both independent recognizers.",
                                  "arms": {"baseline": "Direct neutral", "candidate": "Queued direction"},
                                  "setup": [{"label": "Neutral", "value": "Original Talker direct synthesis"},
                                            {"label": "Directed", "value": "Local response model and original Talker"}],
                                  "sources": {"score": {"label": "Acoustic pair measurements",
                                                        "path": str(args.out.resolve().relative_to(root)),
                                                        "sha256": digest(args.out)}},
                                  "metrics": coverage,
                                  "audio": {"selection": "Every registered local prompt with original available recordings.",
                                            "examples": rows},
                                  "method": ["Compare the target span against immediately adjacent recognized words. "
                                             "Keep every unavailable span in the registered denominator."],
                                  "qualifications": [{"name": "Native and listener qualification",
                                                      "detail": "Emphasis, whisper and pause results are local acoustic diagnostics. "
                                                                "Relief measurements describe the audio and require listening for interpretation."}]})


def run(args):
    config, inputs = registrations(args.registration, args.registration_sha256)
    inputs["neutral_ctc"] = read_pinned(args.neutral_ctc, args.neutral_ctc_sha256)
    inputs["neutral_whisper"] = read_pinned(args.neutral_whisper, args.neutral_whisper_sha256)
    cases = inputs["registration"]["cases"]
    takes = {arm: {row["case"]: row for row in inputs[f"{arm}_capture"]["attempts"]} for arm in ARMS}
    clocks = {(arm, name): index_clock(arm, name, inputs[f"{arm}_{name}"]) for arm in ARMS for name in CLOCKS}
    rows = []
    for key in config["cases"]:
        case = cases[key]
        result = {"id": key, "family": case["family"], "reference": case["text"], "focus": case["focus"],
                  "direction": case["direction"], "measured": {}, "delta": {}, "model_reply": takes["directed"][key].get("reply_text")}
        neutral_sha, directed_sha = (takes[arm][key].get("sha256") for arm in ARMS)
        result["identical_waveform"] = neutral_sha is not None and neutral_sha == directed_sha
        for arm in ARMS:
            take = takes[arm][key]
            if take["text"] != case["text"]:
                raise ValueError(f"Captured reference changed for {key}")
            source = Path(config["sources"][f"{arm}_capture"]["path"])
            signal = get_audio(source, take) if "error" not in take else None
            measured = {}
            for name in CLOCKS:
                clock = clocks[arm, name].get(key)
                if signal is None or clock is None:
                    measured[name] = {"status": "capture_or_clock_unavailable"}
                    continue
                digest_field, spans_field = ("hash", "word_spans") if name == "ctc" else ("input_sha256", "words")
                if clock[digest_field] != take["sha256"]:
                    raise ValueError(f"Word clock and original waveform differ for {key}")
                measured[name] = measure(signal, locate(case, clock[spans_field]))
            result["measured"][arm] = measured
        result["delta"] = {name: difference(*(result["measured"][arm][name] for arm in ARMS)) for name in CLOCKS}
        checks = [diagnostic(case["family"], result["delta"][name], config["diagnostic_thresholds"]) for name in CLOCKS]
        result["both_clocks_scored"] = all(result["delta"].values())
        result["diagnostic"] = ("passes_on_both" if all(value is True for value in checks) else
                                "misses_on_both" if all(value is False for value in checks) else
                                "clock_disagreement" if None not in checks else
                                "descriptive_acoustics" if result["both_clocks_scored"] and
                                case["family"] == "uneven-news-transition" else "unavailable")
        rows.append(result)
        print(f"{len(rows)}/{len(config['cases'])} {key}", flush=True)
    summaries = {family: summary(rows, family) for family in config["families"]}
    for entry in summaries.values():
        entry["diagnostics"].setdefault("passes_on_both", 0)
    write_json(args.out, {"scope": config["scope"], "registration_sha256": args.registration_sha256,
                          "neutral_ctc_sha256": args.neutral_ctc_sha256, "neutral_whisper_sha256": args.neutral_whisper_sha256,
                          "registered": len(rows), "families": summaries,
                          "rows": rows})
    if args.manifest_out:
        report_manifest(args, config, cases, takes)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("registration", "neutral-ctc", "neutral-whisper", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("registration", "neutral-ctc", "neutral-whisper"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--manifest-out", type=Path)
    run(parser.parse_args())
