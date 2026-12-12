"""Compare held emitted pitch and prepare a listening report from its sealed receipts."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import mean, median

from audit_opening_breath import digest, read_pinned, write_json
from native_pitch_directives import REVIEW_AMOUNTS


def compare(rows, field):
    values, missing = [], []
    for row in rows:
        recording = row[field]
        for request, desired in REVIEW_AMOUNTS.items():
            labels = ("stock", f"raw-{request}", f"calibrated-{request}")
            if not set(labels) <= recording.keys():
                missing.append({"case": row["case"], "request": request, "missing_roles": sorted(set(labels) - recording.keys())})
                continue
            baseline, *variants = [recording[name] for name in labels]
            shifts = [[actual - stock for actual, stock in zip(pitch, baseline, strict=True)] for pitch in variants]
            outcomes = {}
            for mode, (left, focus, right) in zip(("raw", "calibrated"), shifts, strict=True):
                outcomes[mode] = {"focus_shift_st": focus, "absolute_error_st": abs(focus - desired),
                                  "maximum_neighbor_shift_st": max(abs(left), abs(right)),
                                  "correct_direction": focus * desired > 0 and abs(focus) >= .1}
            values.append({"case": row["case"], "request": request, "desired_st": desired, **outcomes})
    registered = len(rows) * len(REVIEW_AMOUNTS)
    summary = {"registered": registered, "measured_pairs": len(values), "missing": missing, "pairs": values}
    for mode in ("raw", "calibrated"):
        error = [pair[mode]["absolute_error_st"] for pair in values]
        summary[mode] = {"mean_absolute_error_st": mean(error) if error else None,
                         "median_absolute_error_st": median(error) if error else None,
                         "median_maximum_neighbor_shift_st": median(pair[mode]["maximum_neighbor_shift_st"]
                                                                    for pair in values) if values else None,
                         "correct_direction": sum(pair[mode]["correct_direction"] for pair in values)}
    changes = [pair["calibrated"]["absolute_error_st"] - pair["raw"]["absolute_error_st"] for pair in values]
    summary["median_paired_error_change_st"] = median(changes) if changes else None
    return summary


def publish_manifest(args, renders, score, result):
    files = {"comparison": args.out, "renders": args.renders, "score": args.score}
    root = args.out.parent
    sources = {name: {"path": str(path.relative_to(root)), "label": name.title(), "sha256": digest(path)}
               for name, path in files.items()}

    def pointer(source, field):
        return {"source": source, "pointer": field}

    def metric(name, key, detail, unit="", ratio=False, group="recognized_absolute"):
        row = {"group": "Waveform measurements", "name": name, "detail": detail, "unit": unit}
        for label, arm in (("baseline", "raw"), ("candidate", "calibrated")):
            if result[group][arm][key] is None:
                continue
            row[label] = {"value": pointer("comparison", f"/{group}/{arm}/{key}")}
            if ratio:
                row[label]["denominator"] = pointer("comparison", f"/{group}/registered")
        return row

    ranked = sorted(result["recognized_absolute"]["pairs"], key=lambda row: (
        row["calibrated"]["absolute_error_st"] - row["raw"]["absolute_error_st"], row["case"], row["request"]))
    # Include both ends of the measured distribution and a median case.
    examples = []
    for i in sorted({0, len(ranked) // 2, len(ranked) - 1}) if ranked else []:
        row = ranked[i]
        case, request = row["case"], row["request"]
        source = renders["cases"][case]
        scope = f"‘{source['focus']['words'][1]}’ {row['desired_st']:+g} semitones"
        labels = (("stock", "Stock"), (f"raw-{request}", f"Raw command · {scope}"),
                  (f"calibrated-{request}", f"Calibrated command · {scope}"))
        tracks = [{"label": label, "path": f"{args.renders.parent.relative_to(root)}/{source['arms'][arm]['file']}",
                   "sha256": pointer("renders", f"/cases/{case}/arms/{arm}/waveform_sha256"),
                   "transcript": pointer("score", f"/speech/{case}/{arm}/transcript"), "transcript_source": "Whisper transcript"}
                  for arm, label in labels]
        examples.append({"id": f"{case}-{request}", "reference": source["text"], "tracks": tracks})
    write_json(args.manifest, {"schema": 1, "title": "Phosphor signed pitch interpolation", "date": args.date,
                               "scope": "Original Sophon Talker fixed-latent replay on nine script-disjoint optimizer checks.",
                               "summary": "Compare the raw signed command with the fitted response at four requested amounts absent from fitting.",
                               "arms": {"baseline": "Raw", "candidate": "Calibrated"}, "sources": sources,
                               "setup": [{"label": "Voice", "value": "Pinned default voice"},
                                         {"label": "Playback", "value": "A100 renderer and original 24 kHz PCM"}],
                               "metrics": [metric("Mean pitch amount error", "mean_absolute_error_st", "Common independently recognized word windows.", "semitones"),
                                           metric("Direction matches", "correct_direction", "Every missing observation stays in the denominator.", ratio=True),
                                           metric("Median largest neighboring shift", "median_maximum_neighbor_shift_st", "Adjacent word pitch at independent recognition clocks.", "semitones"),
                                           metric("Fixed-word timing amount error", "mean_absolute_error_st", "Registered stock word windows.", "semitones", group="fixed_absolute"),
                                           metric("Word edits", "word_edits", "Whisper edits over all registered candidate takes.", ratio=True, group="retention"),
                                           metric("Median change in clone cosine", "clone_change", "CAM++ cosine measured against the pinned voice and paired to stock.", group="retention")],
                               "method": ["The stock, raw and calibrated takes share the same pinned voice, Talker latents and renderer.",
                                          "The amount curves were fitted on different scripts. The four requested shifts were absent from the training grid.",
                                          "The fixed word windows and the independently recognized word windows are scored separately."],
                               "audio": {"selection": "Largest measured gain, median result and largest measured loss. All takes retain their original PCM level.",
                                         "examples": examples},
                               "qualifications": [{"name": "Independent behavioral qualification",
                                                   "detail": "Natural instruction following, preference listening and physical conversation retain separate gates."}]})


def run(args):
    score = read_pinned(args.score, args.score_sha256)
    renders = read_pinned(args.renders, score["renders_sha256"])
    probe = score["directive_pitch_probe"]
    if (not probe["review_fit_sha256"] or score["native_pcm_matches"] != len(renders["cases"])
            or len(score["rows"]) != len(renders["cases"]) or any(row["cohort"] != "validation" for row in score["rows"])):
        raise ValueError("comparison requires all frozen held-script replays and the fitted amount pin")
    result = {field: compare(score["rows"], field) for field in ("recognized_absolute", "fixed_absolute")}
    result["retention"] = {"registered": sum(speech["stock"]["reference_words"] * len(REVIEW_AMOUNTS)
                                             for speech in score["speech"].values())}
    for mode in ("raw", "calibrated"):
        paired = [(speech["stock"], speech[f"{mode}-{request}"]) for speech in score["speech"].values()
                  for request in REVIEW_AMOUNTS]
        result["retention"][mode] = {"word_edits": sum(candidate["word_edits"] for _, candidate in paired),
                                     "clone_change": median(candidate["baked_voice_cosine"] - stock["baked_voice_cosine"]
                                                            for stock, candidate in paired)}
    result.update(score_sha256=args.score_sha256, source_sha256=digest(Path(__file__)), native_pcm_matches=score["native_pcm_matches"])
    write_json(args.out, result)
    if args.manifest:
        publish_manifest(args, renders, score, result)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("score", "renders", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    cli.add_argument("--score-sha256", required=True)
    cli.add_argument("--manifest", type=Path)
    cli.add_argument("--date")
    args = cli.parse_args()
    if args.manifest and not args.date:
        cli.error("the listening manifest requires the measured run date")
    run(args)
