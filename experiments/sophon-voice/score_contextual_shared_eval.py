"""Prepare held pronunciation clocks and summarize a paired Talker development run."""

from argparse import ArgumentParser
from itertools import groupby
from pathlib import Path

from audit_opening_breath import digest, read_pinned, words, write_json
from score_shared_talker import load_runs
from training_suite.evals.transcription import word_error_rate
from training_suite.sophon_speech import MARKUP


def pinned(path, manifest):
    pins = dict((name, checksum) for checksum, name in
                (line.split(maxsplit=1) for line in manifest.read_text().splitlines()))
    return read_pinned(path, pins[str(path)])


def prepare(work, human):
    panel = work / "panel" / "panel.json"
    cohorts = pinned(panel.with_name("cohorts.json"), work / "registration.sha256")
    source = pinned(human / "registration.json", human / "acoustic-capture.sha256")
    human_cases = {row["case"]: row for row in source["cases"]}
    comparison = work / "comparison"
    arms = comparison_runs(work, panel, cohorts)
    cases, review = [], []
    for key, held in cohorts["contextual_holdouts"].items():
        original = human_cases[held["human_case"]]
        if (original["focus"] != held["focus"] or original["role"] != held["role"]
                or str(original["speaker_id"]) != held["reader"]):
            raise ValueError(f"Held pronunciation metadata changed for {key}")
        for arm, (_, rendered) in arms.items():
            native = rendered[key]
            wav = comparison / arm / f"{key}.wav"
            if (words(MARKUP.sub("", native["tagged_text"])) != words(original["text_normalized"])
                    or digest(wav) != native["waveform_sha256"]):
                raise ValueError(f"Held recording no longer matches the native input: {key}/{arm}")
            identifier = f"{key}-{arm}"
            cases.append({**original, "case": identifier, "arm": arm, "file": str(wav),
                          "sha256": native["waveform_sha256"], "samples": native["replay_samples"]})
            review.append({"parent": identifier, "annotation": original["text_normalized"], "review_stratum": arm,
                           "speaker": original["speaker"], "playback": {"file": str(wav), "sha256": native["waveform_sha256"]}})
    held_dir = work / "held"
    held_dir.mkdir(mode=0o700)
    write_json(held_dir / "registration.json", {"teacher": source["teacher"], "panel_sha256": digest(panel),
                                                "cases": cases, "arms": cohorts["arms"]})
    write_json(held_dir / "ctc-input.json", {"review": review})


def comparison_runs(work, panel, cohorts):
    registration_path = work / "panel" / "registration.json"
    registration = pinned(registration_path, work / "registration.sha256")
    training = registration["fit_registration"]
    audit = read_pinned(Path(training["path"]), training["sha256"])["inputs"]["audit"]
    voice = read_pinned(Path(audit["path"]), audit["sha256"])["conditioning"]["sha256"]
    arms = load_runs(work / "comparison", panel, voice, cohorts["arms"])
    stock, candidate = (arms[name][0] for name in ("stock", "candidate"))
    overlay_path = work / "overlay" / "overlay.json"
    overlay = read_pinned(overlay_path, candidate["overlay_sha256"])
    if (registration["panel_sha256"] != digest(panel)
            or any(source["audit_sha256"] != audit["sha256"] or source["seed"] != registration["seed"]
                   or not source["cursors"] for source, _ in arms.values())
            or any(stock[key] != candidate[key] for key in ("capture_code_sha256", "dtype"))
            or stock.get("text_memory") != candidate.get("text_memory")
            or stock["training_arm"] != "stock" or candidate["training_arm"] != overlay["arm"]
            or candidate["projection_sha256"] != overlay["delta_sha256"]):
        raise ValueError("Native render provenance differs from the registered comparison")
    return arms


def terminal_stall(row):
    alignment = row["text_alignment"]
    final = len(alignment["token_ids"]) - 2
    return any(cursor == final and sum(1 for _ in steps) >= 20
               for cursor, steps in groupby(alignment["pre_step_cursors"]))


def local_recognition(clip, transcript):
    terms = words(clip["text_normalized"])
    offset = clip["word_offset"]
    start = max(0, offset - 1)
    context = terms[start:offset + 2]
    heard = words(transcript)
    hits = sum(heard[index:index + len(context)] == context for index in range(len(heard) - len(context) + 1))
    edits = round(len(terms) * word_error_rate(" ".join(terms), " ".join(heard)))
    return {"exact_local_words": hits == 1, "word_edits": edits}


def summarize(work):
    panel = work / "panel" / "panel.json"
    cohorts = pinned(panel.with_name("cohorts.json"), work / "registration.sha256")
    arms = comparison_runs(work, panel, cohorts)
    scores = pinned(work / "scores" / "summary.json", work / "measurements.sha256")
    delivery = pinned(work / "delivery.json", work / "measurements.sha256")
    held = work / "held"
    capture_pins = held / "acoustic-capture.sha256"
    registration = pinned(held / "registration.json", capture_pins)
    ctc = pinned(held / "ctc" / "summary.json", capture_pins)
    whisper = pinned(held / "whisper.json", capture_pins)
    phones = pinned(held / "acoustic-results.json", work / "measurements.sha256")
    if (len({digest(panel), scores["panel_sha256"], delivery["panel_sha256"], registration["panel_sha256"]}) != 1
            or delivery["cohorts_sha256"] != digest(panel.with_name("cohorts.json"))):
        raise ValueError("The measurements use different frozen panels")
    clocks = (("ctc", "decoded", "hash", ctc), ("whisper", "transcript", "waveform_sha256", whisper))
    observations = {row["case"]: row for row in phones["observations"]}
    recognition = {name: {row["parent"]: row for row in receipt["rows"]} for name, _, _, receipt in clocks}
    held_results = {arm: {} for arm in arms}
    for clip in registration["cases"]:
        identifier, arm = clip["case"], clip["arm"]
        observation = observations[identifier]
        if observation["audio_sha256"] != clip["sha256"]:
            raise ValueError(f"Phone scorer used a different waveform for {identifier}")
        lexical = {}
        for name, field, checksum, _ in clocks:
            row = recognition[name][identifier]
            if row[checksum] != clip["sha256"]:
                raise ValueError(f"{name} used a different waveform for {identifier}")
            lexical[name] = local_recognition(clip, row[field])
        held_results[arm][identifier.removesuffix(f"-{arm}")] = {"phones": observation["consensus"], "lexical": lexical}
    if any(cases.keys() != cohorts["contextual_holdouts"].keys() for cases in held_results.values()):
        raise ValueError("Both arms must cover all held readings")

    supported = {}
    for arm in arms:
        pairs = [row for row in phones["pair_results"] if row["arm"] == arm]
        if 2 * len(pairs) != len(held_results[arm]) or any(len(pair["cases"]) != 2 for pair in pairs):
            raise ValueError(f"Incomplete held pronunciation contrast for {arm}")
        supported[arm] = sorted(row["focus"] for row in pairs if row["both_roles_supported"])
    broad = scores["cohorts"]
    broad_ids = set(cohorts["development_lexical_ids"]) | set(cohorts["fixed_word_playback_ids"])
    stalls = {arm: sum(terminal_stall(row) for key, row in cases.items() if key in broad_ids)
              for arm, (_, cases) in arms.items()}
    held_lexical = [(trial, held_results["stock"][key]["lexical"][clock])
                    for key, case in held_results["candidate"].items() for clock, trial in case["lexical"].items()]
    checks = {
        "improve_held_pairs": set(supported["candidate"]) > set(supported["stock"]),
        "preserve_held_local_words": all(trial["exact_local_words"] >= stock["exact_local_words"]
                                        for trial, stock in held_lexical),
        "preserve_held_word_edits": all(trial["word_edits"] <= stock["word_edits"] for trial, stock in held_lexical),
        "preserve_broad_word_edits": all(group["candidate"]["word_edits"] <= group["stock"]["word_edits"]
                                         for group in broad.values()),
        "reduce_word_edits_in_a_broad_cohort": any(group["candidate"]["word_edits"] < group["stock"]["word_edits"]
                                                   for group in broad.values()),
        "preserve_broad_voice": all(group["candidate"]["median_baked_voice_cosine"] >=
                                    group["stock"]["median_baked_voice_cosine"] for group in broad.values()),
        "preserve_broad_stalls": stalls["candidate"] <= stalls["stock"],
    }
    write_json(work / "comparison-result.json", {
        "scope": "Development measurements on paired original Talker PCM",
        "passed": all(checks.values()), "checks": checks, "held_supported_pairs": supported,
        "held_readings": held_results, "broad_cohorts": broad, "terminal_stalls": stalls,
        "broad_scores_sha256": digest(work / "scores" / "summary.json"),
        "delivery_sha256": digest(work / "delivery.json"), "phones_sha256": digest(held / "acoustic-results.json"),
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    catalog = commands.add_parser("prepare")
    catalog.add_argument("work", type=Path)
    catalog.add_argument("human", type=Path)
    report = commands.add_parser("summarize")
    report.add_argument("work", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.work, args.human)
    else:
        summarize(args.work)
