"""Score a pinned original Talker whisper pilot and its human reference recordings."""

from argparse import ArgumentParser
from collections import Counter
from math import gcd
from pathlib import Path
import re
from statistics import mean

from audit_opening_breath import digest, read_pinned, write_json
from training_suite.evals.transcription import word_error_rate
from training_suite.training.sophon_voice.data import SAMPLE_RATE as RATE


ARMS = ("unguarded", "guarded")
FIT_ARMS = ("previous", "expanded")
GUARD_ARMS = ("previous-guard", "balanced-guard")
LEVELS = ("stock", "half", "unit")


def read(path):
    return read_pinned(path, digest(path))


def word_scores(catalog, ctc_path, whisper_catalog, whisper_path):
    ctc, whisper = read(ctc_path), read(whisper_path)
    if ctc["input_sha256"] != digest(catalog) or whisper["catalog_sha256"] != digest(whisper_catalog):
        raise ValueError("Both clocks must score the registered waveform inventories")
    inputs = read(catalog)["review"]
    expected = {row["parent"]: row for row in inputs}
    ctc_rows = {row["parent"]: row for row in ctc["rows"]}
    whisper_rows = {row["id"]: row for row in whisper["rows"]}
    if len(inputs) != len(expected) or any(len(record["rows"]) != len(expected) for record in (ctc, whisper)):
        raise ValueError("The word clocks must cover each reference exactly once")
    if ctc_rows.keys() != expected.keys() or whisper_rows.keys() != expected.keys():
        raise ValueError("The word clocks skipped or substituted an evaluation take")
    scores = {}
    for key, entry in expected.items():
        audio = catalog.parent / entry["playback"]["file"]
        pin = digest(audio)
        if not pin == entry["playback"]["sha256"] == ctc_rows[key]["hash"] == whisper_rows[key]["input_sha256"]:
            raise ValueError(f"Waveform digest changed for {key}")
        text = entry["annotation"]
        count = len(re.findall(r"\w+", text))
        scores[key] = {"file": str(audio), "sha256": pin, "words": count,
                       "ctc_edits": round(count * word_error_rate(text, ctc_rows[key]["decoded"])),
                       "whisper_edits": round(count * word_error_rate(text, whisper_rows[key]["transcript"]))}
    return scores


def measure_audio(path):
    from probe_native_whisper_excitation import active_voicing
    from scipy.signal import resample_poly
    import soundfile

    pcm, rate = soundfile.read(path, dtype="float32")
    if pcm.ndim != 1:
        raise ValueError(f"Expected mono audio at {path}")
    if rate != RATE:
        factor = gcd(rate, RATE)
        pcm = resample_poly(pcm, RATE // factor, rate // factor)
    return active_voicing(pcm)


def human_scores(run):
    source = read(run / "source.json")
    scores = word_scores(run / "human-ctc.json", run / "human-ctc" / "summary.json",
                         run / "human-whisper.json", run / "human-whisper-score.json")
    rows = {}
    for case in source["rows"]:
        takes = {mode: scores[f"{case['id']}-{mode}"] for mode in ("neutral", "directed")}
        for mode, take in takes.items():
            if case[mode]["sha256"] != take["sha256"]:
                raise ValueError(f"The human reference changed for {case['id']}/{mode}")
            take.update(measure_audio(take["file"]))
        rows[case["id"]] = takes
    return rows


def native_catalog(run, *, write=False, verify_catalog=True, compare_fits=False, compare_guards=False):
    rows = {}
    arms = GUARD_ARMS if compare_guards else FIT_ARMS if compare_fits else ARMS
    baseline, plan = (read(run / f"{arm}-registration.json") for arm in arms)
    if compare_fits:
        fields = {"arm", "expanded_fit"}
        paired = {key: value for key, value in baseline.items() if key not in fields} == {
            key: value for key, value in plan.items() if key not in fields}
        if not paired or "voicing_guard" not in plan:
            raise ValueError("Match both fit arms on the same panel, strengths and original voicing guard")
    elif compare_guards:
        fields = {"arm", "voicing_guard"}
        paired = {key: value for key, value in baseline.items() if key not in fields} == {
            key: value for key, value in plan.items() if key not in fields}
        if (not paired or "voicing_guard" not in baseline or "voicing_guard" not in plan
                or baseline["voicing_guard"]["sha256"] == plan["voicing_guard"]["sha256"]):
            raise ValueError("Match both fitted guards on the same panel, strengths and spectral fit")
    elif {key: value for key, value in plan.items() if key not in {"arm", "voicing_guard"}} != {
            key: value for key, value in baseline.items() if key != "arm"}:
        raise ValueError("Match both guard arms on the same source, panel, strengths and fit")
    source = plan["source_inventory"]
    cases = {row["id"]: row for row in read_pinned(Path(source["path"]), source["sha256"])["rows"]}
    if cases.keys() != {case["id"] for case in plan["cases"]}:
        raise ValueError("The render plan dropped or substituted a human source row")
    stock_pin = digest(run / "stock" / "summary.json")
    voice_pin = read(run / "stock" / "source.json")["voice_sha256"]
    for arm in arms:
        capture = read(run / arm / "capture.json")
        variants = {(row["case"], row["arm"]): row for row in capture["rows"]}
        if len(capture["rows"]) != len(variants) or variants.keys() != {(key, level) for key in cases for level in LEVELS}:
            raise ValueError("The renderer must preserve each case at every strength")
        if (capture["registration_sha256"] != digest(run / f"{arm}-registration.json")
                or capture["stock_sha256"] != stock_pin or capture["voice_sha256"] != voice_pin
                or capture["sample_rate_hz"] != RATE):
            raise ValueError("Use the frozen render plan and original Talker stock takes")
        for (case, level), row in variants.items():
            name = f"{arm}/{row['file']}"
            if row["text"] != cases[case]["text"] or digest(run / name) != row["sha256"]:
                raise ValueError(f"The native take changed: {row['id']}")
            if level == "stock":
                if row["sha256"] != row["source_audio_sha256"] or (
                        (case, level) in rows and rows[case, level]["sha256"] != row["sha256"]):
                    raise ValueError(f"The paired zero-strength original PCM changed: {case}")
                if (case, level) in rows:
                    continue
            level = "stock" if level == "stock" else f"{arm}-{level}"
            rows[case, level] = {**row, "level": level, "file": name, "id": f"{case}-{level}"}
    ctc = [{"parent": row["id"], "speaker": "original-talker", "annotation": row["text"],
            "review_stratum": row["level"], "playback": {"file": row["file"], "sha256": row["sha256"]}}
           for row in rows.values()]
    whisper = [{"id": row["id"], "text": row["text"], "file": row["file"], "waveform_sha256": row["sha256"],
                "samples": row["samples"], "language": "en", "max_arrival_gap_ms": None} for row in rows.values()]
    for name, catalog in (("native-ctc.json", {"review": ctc}), ("native-whisper.json", {"cases": whisper})):
        if write:
            write_json(run / name, catalog)
        elif verify_catalog and read(run / name) != catalog:
            raise ValueError(f"The scoring catalog changed: {name}")
    return plan, rows


def acoustic_contrasts(rows, cases, human, arm):
    contrasts = []
    for case in sorted(cases):
        expected = (human[case]["directed"]["active_fraction_voiced"]
                    - human[case]["neutral"]["active_fraction_voiced"])
        stock, half, unit = (rows[case, level]["active_fraction_voiced"]
                             for level in ("stock", f"{arm}-half", f"{arm}-unit"))
        contrasts.append({"case": case, "ordered": stock > half > unit, "human_delta": expected,
                          "stock_error": abs(expected), "unit_error": abs(unit - stock - expected)})
    ordered = sum(case["ordered"] for case in contrasts)
    errors = {level: mean(row[f"{level}_error"] for row in contrasts) for level in ("stock", "unit")}
    return ordered, errors, contrasts


def compare(run, *, compare_fits=False, compare_guards=False):
    human_receipt = read(run / "human-voicing.json")
    human = human_receipt["rows"]
    plan, rows = native_catalog(run, compare_fits=compare_fits, compare_guards=compare_guards)
    scores = word_scores(run / "native-ctc.json", run / "native-ctc" / "summary.json",
                         run / "native-whisper.json", run / "native-whisper-score.json")
    cases = {row["id"] for row in plan["cases"]}
    if set(human) != cases or human_receipt["source_sha256"] != plan["source_inventory"]["sha256"]:
        raise ValueError("The human references must cover the same cases")
    arms = GUARD_ARMS if compare_guards else FIT_ARMS if compare_fits else ARMS
    totals = {arm: Counter() for arm in ("stock", *(f"{arm}-{level}" for arm in arms for level in LEVELS[1:]))}
    waveform_rows = []
    for row in rows.values():
        score = scores[row["id"]]
        row.update(measure_audio(score["file"]))
        for field in ("words", "ctc_edits", "whisper_edits"):
            row[field] = score[field]
            totals[row["level"]][field] += score[field]
        waveform_rows.append(row)
    decisions = {}
    gates = plan["gates"]
    for arm in arms:
        ordered, errors, contrasts = acoustic_contrasts(rows, cases, human, arm)
        limit = gates["maximum_added_wer_each_clock_at_each_strength"] * totals["stock"]["words"]
        pass_words = all(totals[f"{arm}-{level}"][f"{clock}_edits"] - totals["stock"][f"{clock}_edits"] <= limit
                         for level in LEVELS[1:] for clock in ("ctc", "whisper"))
        decisions[arm] = {"ordered": ordered, "voicing_error": errors, "word_retention_pass": pass_words,
                          "pilot_pass": (ordered / len(cases) >= gates["minimum_ordered_case_fraction"]
                                         and errors["unit"] < errors["stock"] and pass_words), "cases": contrasts}
    write_json(run / "pilot-decision.json", {"cases": len(cases), "audio_tracks": len(rows), "neutral_exact": len(cases),
                                            "word_totals": totals, "decisions": decisions, "rows": waveform_rows})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("human", "catalog", "compare"))
    parser.add_argument("run", type=Path)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument("--compare-fits", action="store_true", help="Compare two fits with the same prior voicing guard")
    comparison.add_argument("--compare-guards", action="store_true", help="Compare two fitted guards with the same spectral fit")
    args = parser.parse_args()
    if args.phase == "human":
        write_json(args.run / "human-voicing.json", {"source_sha256": digest(args.run / "source.json"),
                                                    "rows": human_scores(args.run)})
    elif args.phase == "catalog":
        native_catalog(args.run, write=True, compare_fits=args.compare_fits, compare_guards=args.compare_guards)
    else:
        compare(args.run, compare_fits=args.compare_fits, compare_guards=args.compare_guards)
