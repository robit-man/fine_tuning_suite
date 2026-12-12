"""Measure paired accuracy and neighboring speech with exact-outside-word PCM."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

from audit_native_pitch_retention import evidence_sources, normalized_counts
from audit_opening_breath import digest, read_pinned, write_json


def compare_arms(raw, scoped, commands, clock):
    paired = []
    for key, before in raw.items():
        after = scoped[key]
        for name, amount in commands.items():
            if not all({"stock", name} <= item[clock].keys() for item in (before, after)):
                continue
            row = {"case": key, "arm": name, "requested_st": amount}
            for mode, record in (("unscoped", before), ("scoped", after)):
                difference = [actual - stock for actual, stock in zip(record[clock][name], record[clock]["stock"], strict=True)]
                row[mode] = {"absolute_error_st": abs(difference[1] - amount), "focus_shift_st": difference[1],
                             "maximum_neighbor_shift_st": max(abs(difference[0]), abs(difference[2])),
                             "correct_direction": difference[1] * amount > 0 and abs(difference[1]) >= .1}
            paired.append(row)
    result = {"registered": len(raw) * len(commands), "measured": len(paired), "pairs": paired}
    for mode in ("unscoped", "scoped"):
        result[mode] = {"mean_abs_amount_error_st": mean(row[mode]["absolute_error_st"] for row in paired) if paired else None,
                        "median_max_neighbor_shift_st": median(row[mode]["maximum_neighbor_shift_st"] for row in paired) if paired else None,
                        "correct_direction": sum(row[mode]["correct_direction"] for row in paired)}
    return result


def run(args):
    runs = {name: (score, renders) for name, score, renders, _ in evidence_sources((
        ("unscoped", str(args.raw), args.raw_sha256), ("scoped", str(args.scoped), args.scoped_sha256)))}
    raw, original = runs["unscoped"]
    scoped, bounded = runs["scoped"]
    commands = raw["directive_pitch_probe"]["commands_st"]
    if (bounded["pcm_scope"]["source_renders_sha256"] != raw["renders_sha256"]
            or original["voice_sha256"] != bounded["voice_sha256"] or commands != scoped["directive_pitch_probe"]["commands_st"]
            or original["cases"].keys() != bounded["cases"].keys()):
        raise ValueError("the sample-bounded comparison requires the exact same pairings and original source")
    normalizer = EnglishTextNormalizer({})
    speech = defaultdict(lambda: defaultdict(lambda: {"edits": 0, "words": 0, "normalized_edits": 0,
                                                       "normalized_words": 0, "clone_deltas": []}))
    exact = 0
    for key, case in original["cases"].items():
        target = bounded["cases"][key]
        if (case["text"] != target["text"] or case["focus"] != target["focus"] or case["cohort"] != target["cohort"]
                or case["arms"]["stock"] != target["arms"]["stock"] or case["arms"].keys() != target["arms"].keys()):
            raise ValueError(f"stock or registered word changed in sample-bounded replay: {key}")
        for arm, asset in target["arms"].items():
            if arm == "stock":
                continue
            if (not asset["stock_exact_outside_focus"] or asset["unscoped_waveform_sha256"] != case["arms"][arm]["waveform_sha256"]):
                raise ValueError(f"the sample-bounded control lost its exact source binding: {key}/{arm}")
            exact += 1
            for name, (score, renders) in runs.items():
                observed = score["speech"][key][arm]
                stock = score["speech"][key]["stock"]
                if observed["waveform_sha256"] != renders["cases"][key]["arms"][arm]["waveform_sha256"]:
                    raise ValueError(f"the recorded transcript came from another waveform: {key}/{arm}")
                normalized = normalized_counts(case["text"], observed["transcript"], normalizer)
                bucket = speech[case["cohort"]][name]
                bucket["edits"] += observed["word_edits"]
                bucket["words"] += observed["reference_words"]
                bucket["normalized_edits"] += normalized["word_edits"]
                bucket["normalized_words"] += normalized["reference_words"]
                bucket["clone_deltas"].append(observed["baked_voice_cosine"] - stock["baked_voice_cosine"])
    if exact != bounded["pcm_scope"]["exact_outside_focus"]:
        raise ValueError("the sample-bounded comparison lost waveform pairs")
    result = {}
    for cohort in ("train", "validation"):
        earlier, modified = ({row["case"]: row for row in score["rows"] if row["cohort"] == cohort}
                             for score in (raw, scoped))
        if earlier.keys() != modified.keys():
            raise ValueError(f"sample bounding changed the {cohort} word cohort")
        result[cohort] = {clock: compare_arms(earlier, modified, commands, clock) for clock in ("recognized_absolute", "fixed_absolute")}
        for values in speech[cohort].values():
            values["median_clone_delta"] = median(values.pop("clone_deltas"))
        result[cohort]["speech"] = dict(speech[cohort])
    write_json(args.out, {"scope": "Paired original Talker waveform response with identical stock samples outside registered word windows.",
                          "source_sha256": digest(Path(__file__)), "raw_sha256": args.raw_sha256,
                          "scoped_sha256": args.scoped_sha256, "exact_outside_focus": exact, "cohorts": result})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("raw", "scoped", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("raw", "scoped"):
        cli.add_argument(f"--{name}-sha256", required=True)
    run(cli.parse_args())
