"""Measure paired accuracy and neighboring speech with localized pitch protection."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np
from transformers.models.whisper.english_normalizer import EnglishTextNormalizer

from audit_native_pitch_retention import ctc_absolute_rows, evidence_sources, normalized_counts
from audit_opening_breath import digest, read_pinned, write_json


def paired_interval(rows, field):
    by_script = defaultdict(list)
    for row in rows:
        by_script[row["case"]].append(row["scoped"][field] - row["unscoped"][field])
    groups = list(by_script.values())
    if len(groups) < 2:
        return None
    rng = np.random.default_rng(20261211)
    weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=2000)
    deltas = (weights @ [sum(group) for group in groups]) / (weights @ [len(group) for group in groups])
    return {"mean_difference_st": mean(value for group in groups for value in group), "measured_scripts": len(groups),
            "script_bootstrap_95_st": np.quantile(deltas, (.025, .975)).tolist()}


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
    result = {"registered": len(raw) * len(commands), "measured": len(paired), "pairs": paired,
              "paired_amount_difference": paired_interval(paired, "absolute_error_st"),
              "paired_neighbor_difference": paired_interval(paired, "maximum_neighbor_shift_st")}
    for mode in ("unscoped", "scoped"):
        result[mode] = {"mean_abs_amount_error_st": mean(row[mode]["absolute_error_st"] for row in paired) if paired else None,
                        "median_max_neighbor_shift_st": median(row[mode]["maximum_neighbor_shift_st"] for row in paired) if paired else None,
                        "correct_direction": sum(row[mode]["correct_direction"] for row in paired)}
    return result


def ctc_reserve(path, sha256, dataset):
    audit = read_pinned(path, sha256)
    binding = read_pinned(path.parent / "binding.json", audit["binding_sha256"])
    manifest = read_pinned(path.parent / "ctc-input.json", binding["ctc_input_sha256"])
    decoded = read_pinned(path.parent / "ctc" / "summary.json", audit["ctc_sha256"])
    clock = {row["parent"]: row for row in decoded["rows"]}
    inputs = {row["parent"]: row for row in manifest["review"]}
    selected = {key: row for key, row in audit["cases"][dataset].items() if row["cohort"] == "validation" and row["focus"]}
    results = {row["case"]: row for row in ctc_absolute_rows(selected, clock, inputs)}
    return results, binding


def run(args):
    runs = {name: (score, renders) for name, score, renders, _ in evidence_sources((
        ("unscoped", str(args.raw), args.raw_sha256), ("scoped", str(args.scoped), args.scoped_sha256)))}
    raw, original = runs["unscoped"]
    scoped, bounded = runs["scoped"]
    commands = raw["directive_pitch_probe"]["commands_st"]
    pcm_scope = bounded.get("pcm_scope")
    voicing = bounded["directive_pitch_probe"].get("voicing_fit_sha256")
    if (bool(pcm_scope) == bool(voicing) or (pcm_scope and pcm_scope["source_renders_sha256"] != raw["renders_sha256"])
            or original["voice_sha256"] != bounded["voice_sha256"] or commands != scoped["directive_pitch_probe"]["commands_st"]
            or original["directive_pitch_probe"]["registration_sha256"] != bounded["directive_pitch_probe"]["registration_sha256"]
            or original["cases"].keys() != bounded["cases"].keys()):
        raise ValueError("pitch protection comparison requires the same stock, commands and original word registration")
    normalizer = EnglishTextNormalizer({})
    speech = defaultdict(lambda: defaultdict(lambda: {"edits": 0, "words": 0, "normalized_edits": 0,
                                                       "normalized_words": 0, "clone_deltas": []}))
    exact = 0
    for key, case in original["cases"].items():
        target = bounded["cases"][key]
        if (case["text"] != target["text"] or case["focus"] != target["focus"] or case["cohort"] != target["cohort"]
                or case["arms"]["stock"]["waveform_sha256"] != target["arms"]["stock"]["waveform_sha256"]
                or case["arms"].keys() != target["arms"].keys()):
            raise ValueError(f"stock or registered word changed in protected replay: {key}")
        for arm, asset in target["arms"].items():
            if arm == "stock":
                continue
            if pcm_scope and (not asset["stock_exact_outside_focus"]
                              or asset["unscoped_waveform_sha256"] != case["arms"][arm]["waveform_sha256"]):
                raise ValueError(f"the sample-bounded control lost its exact source binding: {key}/{arm}")
            if voicing and (asset["applied_command_st"] != commands[arm] or asset["samples"] != case["arms"][arm]["samples"]):
                raise ValueError(f"the voiced protection replay changed the signed command or sample clock: {key}/{arm}")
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
    if pcm_scope and exact != pcm_scope["exact_outside_focus"]:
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
    independent = None
    if args.ctc is not None:
        rows = []
        for index, measured in enumerate(args.ctc):
            path, sha, dataset = measured
            selected, binding = ctc_reserve(Path(path), sha, dataset)
            pin = (args.raw_sha256, args.scoped_sha256)[index]
            if not any(name == dataset and score_pin == pin for name, _, score_pin in binding["evidence"]):
                raise ValueError("CTC clock does not bind to the corresponding archived score")
            rows.append(selected)
        if rows[0].keys() != rows[1].keys():
            raise ValueError("CTC comparison requires one complete matching reserved cohort")
        independent = compare_arms(*rows, commands, "ctc_absolute")
    scope = ("Paired original Talker waveform response with identical stock samples outside registered word windows."
             if pcm_scope else "Paired original Talker waveform response with learned voiced-frame protection at native HiFT inputs.")
    write_json(args.out, {"scope": scope,
                          "source_sha256": digest(Path(__file__)), "raw_sha256": args.raw_sha256,
                          "scoped_sha256": args.scoped_sha256, "exact_outside_focus": exact if pcm_scope else None,
                          "voicing_fit_sha256": voicing, "cohorts": result, "independent_ctc_reserve": independent})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("raw", "scoped", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("raw", "scoped"):
        cli.add_argument(f"--{name}-sha256", required=True)
    cli.add_argument("--ctc", action="append", nargs=3, metavar=("AUDIT", "SHA256", "DATASET"))
    args = cli.parse_args()
    if args.ctc is not None and len(args.ctc) != 2:
        cli.error("pass the baseline and candidate CTC audit receipts in that order")
    run(args)
