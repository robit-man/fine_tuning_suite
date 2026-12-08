"""Score opening-level edits against PCM from the very same native render."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median
import wave

import soundfile

from audit_guarded_openings import opening
from audit_opening_breath import GUARD_S, digest, prefix_windows, read_pinned, words, write_json
from inspect_talker_lexical_edits import min_edits


def stage(root, panel, comparison, rendered):
    pcm = {row["id"]: row for row in comparison["rows"]}
    expected = {row["id"]: row for row in panel["cases"] if row["role"] != "cancel"}
    if len(rendered["rows"]) != len(expected) or {row["id"] for row in rendered["rows"]} != expected.keys():
        raise ValueError("missing or duplicate scores for the frozen utterances")
    catalog, ctc = [], []
    known = {}
    pairings = []
    for row in rendered["rows"]:
        key = row["id"]
        case = expected[key]
        text = case["reference"]
        traces = pcm[key]
        if text != row["reference"] or not words(text):
            raise ValueError(f"changed lexical reference for {key}")
        arms = row["arms"]
        if traces["applied"] and (traces["applied"] != 1 or not traces["same_render_scope_bit_exact"]
                                  or "same-render-stock" not in arms):
            raise ValueError(f"missing original native PCM from edited packet for {key}")
        original = arms.get("same-render-stock", arms["causal"])
        inputs = {"exact-stock": original, "attenuated": arms["causal"], "stock-repeat": arms["stock"]}
        pairs = {}
        for name, item in inputs.items():
            path = root / item["file"]
            if path.resolve().parent != root or digest(path) != item["wav_sha256"]:
                raise ValueError(f"unexpected PCM path or digest for {key}/{name}")
            signature = (item["wav_sha256"], text)
            if signature not in known:
                with wave.open(str(path), "rb") as wav:
                    frames = wav.getnframes()
                    form = (wav.getnchannels(), wav.getframerate(), wav.getsampwidth())
                    if frames <= 0 or form != (1, 24000, 2):
                        raise ValueError(f"invalid native WAV for {key}/{name}")
                score_id = f"take-{len(known):03d}"
                known[signature] = score_id
                catalog.append({"id": score_id, "file": path.name, "text": text, "language": case["language"],
                                "waveform_sha256": signature[0], "samples": frames, "max_arrival_gap_ms": None})
                ctc.append({"parent": score_id, "annotation": text, "review_stratum": case["cohort"],
                            "speaker": "baked-three-recording-voice",
                            "playback": {"file": path.name, "sha256": signature[0]}})
            pairs[name] = known[signature]
        pairings.append({"id": key, "role": case["role"], "cohort": case["cohort"], "reference": text,
                         "edited": bool(traces["applied"]), "pair": pairs})
    write_json(root / "whisper-catalog.json", {"cases": catalog})
    write_json(root / "ctc-catalog.json", {"review": ctc})
    write_json(root / "lexical-pairs.json", {"rows": pairings,
                                            "whisper_catalog_sha256": digest(root / "whisper-catalog.json"),
                                            "ctc_catalog_sha256": digest(root / "ctc-catalog.json")})


def score(pairs, whisper, ctc, root):
    if (whisper["catalog_sha256"] != pairs["whisper_catalog_sha256"]
            or ctc["input_sha256"] != pairs["ctc_catalog_sha256"]):
        raise ValueError("the recognizers must use the original frozen waveform catalogs")
    wants = {key for row in pairs["rows"] for key in row["pair"].values()}
    left = {row["id"]: row for row in whisper["rows"]}
    right = {row["parent"]: row for row in ctc["rows"]}
    if not len(whisper["rows"]) == len(ctc["rows"]) == len(wants) or not left.keys() == right.keys() == wants:
        raise ValueError("the recognizers disagree on which waveforms they scored")
    catalog = read_pinned(root / "whisper-catalog.json", pairs["whisper_catalog_sha256"])
    registered_audio = {row["id"]: row for row in catalog["cases"]}
    results, totals = [], {}
    for case in pairs["rows"]:
        reference = words(case["reference"])
        results_by_arm = {}
        for name, take in case["pair"].items():
            wrow, crow = left[take], right[take]
            if (wrow["input_sha256"] != crow["hash"] or crow["hash"] != registered_audio[take]["waveform_sha256"]
                    or reference != words(wrow["reference"])
                    or crow["expected_prefix"] != reference[:2]):
                raise ValueError(f"recognizer input mismatch for {case['id']}/{name}")
            transcripts = {"whisper": wrow["transcript"], "ctc": crow["decoded"]}
            starts = {engine: opening(reference, heard) for engine, heard in transcripts.items()}
            both = all(value["status"] == "first_word" for value in starts.values())
            errors = {engine: len(min_edits(reference, words(heard))) for engine, heard in transcripts.items()}
            results_by_arm[name] = {"transcripts": transcripts, "waveform_sha256": crow["hash"],
                                    "opening": {engine: onset["status"] for engine, onset in starts.items()},
                                    "both_first": both,
                                    "any_reference_word": any(onset["any_reference_word"] for onset in starts.values()),
                                    "errors": errors}
        control = results_by_arm["exact-stock"]
        treated = results_by_arm["attenuated"]
        groups = [case["cohort"], case["role"]]
        if case["edited"]:
            groups.append("edited-fresh" if case["cohort"] != "known-challenge" else "edited-known")
        for group in groups:
            totals.setdefault(group, Counter()).update({
                "cases": 1, "edited": int(case["edited"]),
                "stock_both_first": int(control["both_first"]), "attenuated_both_first": int(treated["both_first"]),
                "lost_joint_first": int(control["both_first"] and not treated["both_first"]),
                "recovered_joint_first": int(treated["both_first"] and not control["both_first"]),
                "stock_neither_recovers_words": int(not control["any_reference_word"]),
                "attenuated_neither_recovers_words": int(not treated["any_reference_word"]),
                "changed_stock_repeats": int(control["waveform_sha256"] !=
                                             results_by_arm["stock-repeat"]["waveform_sha256"]),
                **{f"{engine}_lost_first": int(status == "first_word" and treated["opening"][engine] != status)
                   for engine, status in control["opening"].items()},
                **{f"{engine}_stock_edits": number for engine, number in control["errors"].items()},
                **{f"{engine}_attenuated_edits": number for engine, number in treated["errors"].items()},
            })
        case_result = {**case, "arms": results_by_arm}
        if case["edited"] and control["both_first"]:
            source_id = case["pair"]["exact-stock"]
            timing = right[source_id]["timing"]
            whisper_words = left[source_id]["words"]
            if (timing and whisper_words and words(whisper_words[0]["word"]) == reference[:1]
                    and abs(whisper_words[0]["start_s"] - timing["first_word_emission_s"]) <= GUARD_S):
                levels = {}
                for arm in ("exact-stock", "attenuated"):
                    item = registered_audio[case["pair"][arm]]
                    waveform = root / item["file"]
                    if digest(waveform) != item["waveform_sha256"]:
                        raise ValueError(f"audio changed before prefix measurement for {case['id']}")
                    signal, rate = soundfile.read(waveform, dtype="float32")
                    levels[arm] = prefix_windows(signal, rate, timing["first_word_emission_s"],
                                                 timing["first_word_end_emission_s"])
                if all(levels.values()):
                    case_result["anchored_prefix_relative_db"] = {name: item["relative_db"]
                                                                   for name, item in levels.items()}
        results.append(case_result)
    anchored = [row["anchored_prefix_relative_db"] for row in results
                if row["cohort"] != "known-challenge" and "anchored_prefix_relative_db" in row]
    write_json(root / "opening-holdout-results.json", {
        "scope": "Changed and restored PCM from the same native streaming generation. Independent stock repeat and two lexical decoders.",
        "totals": totals,
        "recognizer_anchored_prefix": {"fresh_samples": len(anchored),
                                       "median_delta_db": median(row["attenuated"] - row["exact-stock"]
                                                                 for row in anchored) if anchored else None},
        "cases": results,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("stage", "score"))
    parser.add_argument("--root", type=Path, required=True)
    for option in ("panel", "comparison", "manifest", "pairs", "whisper", "ctc"):
        parser.add_argument(f"--{option}", nargs=2, metavar=("FILE", "SHA256"))
    args = parser.parse_args()

    def read(option):
        value = getattr(args, option)
        if value is None:
            parser.error(f"--{option} is required for {args.phase}")
        return read_pinned(Path(value[0]), value[1])

    if args.phase == "stage":
        panel, comparison = read("panel"), read("comparison")
        if comparison["panel_sha256"] != args.panel[1]:
            raise ValueError("the PCM comparison does not belong to the registered panel")
        stage(args.root.resolve(), panel, comparison, read("manifest"))
    else:
        score(read("pairs"), read("whisper"), read("ctc"), args.root)


if __name__ == "__main__":
    main()
