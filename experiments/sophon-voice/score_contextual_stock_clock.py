"""Score pronunciation and word retention on matched original-clock waveforms."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from statistics import median
import re
import wave

from audit_opening_breath import digest, read_pinned, write_json
from score_contextual_shared_eval import local_recognition, pinned
from training_suite.evals.transcription import word_error_rate


ARMS = ("stock", "word-local")


def validate_plan(work, render, fit):
    plan = pinned(work / "plan.json", work / "input-pins.sha256")
    if ([row["id"] for row in render["rows"]] != plan["planned_recordings"]
            or render["fit_summary_sha256"] != digest(work / "fit" / "summary.json")
            or any(plan[key] != fit[key] or plan[key] != render[key] for key in plan)):
        raise ValueError("The matched render does not follow the registered training plan")
    return plan


def certify_render(work, fit_pins):
    """Verify a complete render independently of the exit status of its GPU wrapper."""
    render_path = work / "render" / "manifest.json"
    fit_path = work / "fit" / "summary.json"
    render_digest = digest(render_path)
    render = read_pinned(render_path, render_digest)
    fit = pinned(fit_path, fit_pins)
    plan = validate_plan(work, render, fit)
    archive = Path(plan["selection_path"]).parent / "latent"
    native = read_pinned(archive / "summary.json", plan["native_summary_sha256"])
    stock = {row["id"]: row for row in native["rows"]}
    for row in render["rows"]:
        baseline = stock[row["id"]]
        if not baseline["native_replay_exact"] or tuple(row["arms"]) != ARMS:
            raise ValueError(f"Missing exact original paired replay for {row['id']}")
        for arm, item in row["arms"].items():
            path = (work / "render" / item["file"]).resolve(strict=True)
            if (not path.is_relative_to(work / "render") or digest(path) != item["sha256"]
                    or (arm == "stock" and item["sha256"] != baseline["waveform_sha256"])):
                raise ValueError(f"Native or candidate PCM bytes differ for {row['id']}/{arm}")
            with wave.open(str(path), "rb") as stream:
                if ((stream.getframerate(), stream.getnchannels(), stream.getsampwidth()) != (24000, 1, 2)
                        or stream.getnframes() != item["samples"] or item["samples"] != baseline["replay_samples"]):
                    raise ValueError(f"Native PCM geometry differs for {row['id']}/{arm}")
    return {"recordings_per_arm": len(render["rows"]), "fit_summary_sha256": render["fit_summary_sha256"],
            "render_manifest_sha256": render_digest}


def prepare(work, human):
    render = pinned(work / "render" / "manifest.json", work / "results.sha256")
    fit = pinned(work / "fit" / "summary.json", work / "results.sha256")
    plan = validate_plan(work, render, fit)
    selection_path = Path(plan["selection_path"])
    selection = read_pinned(selection_path, plan["selection_sha256"])
    selected = {row["id"]: row for row in selection["cases"]}
    source = pinned(human / "registration.json", human / "acoustic-capture.sha256")
    human_cases = {row["case"]: row for row in source["cases"]}
    rows, voice_cases, review = [], [], []
    for rendered in render["rows"]:
        case = selected[rendered["id"]]
        original = human_cases[case["human_case"]]
        if (tuple(rendered["arms"]) != ARMS or original["sha256"] != case["source_waveform_sha256"]
                or rendered["reference"] != original["text_normalized"]):
            raise ValueError(f"Original human source or rendered transcript changed for {case['id']}")
        for arm, item in rendered["arms"].items():
            wav = (work / "render" / item["file"]).resolve(strict=True)
            if not wav.is_relative_to(work / "render") or digest(wav) != item["sha256"]:
                raise ValueError(f"Original waveform changed for {case['id']}/{arm}")
            key = f'{case["id"]}-{arm}'
            rows.append({**original, "case": key, "anchor_case": case["id"], "arm": arm, "file": str(wav),
                         "sha256": item["sha256"], "samples": item["samples"]})
            voice_cases.append({"id": key, "arm": arm, "file": str(wav.relative_to(work)),
                                "waveform_sha256": item["sha256"]})
            review.append({"parent": key, "annotation": original["text_normalized"], "review_stratum": arm,
                           "speaker": original["speaker"], "playback": {"file": str(wav), "sha256": item["sha256"]}})
    catalog = work / "catalog"
    catalog.mkdir(mode=0o700)
    write_json(catalog / "registration.json", {"teacher": source["teacher"], "cases": rows, "arms": ARMS,
                                               "render_manifest_sha256": digest(work / "render" / "manifest.json")})
    write_json(catalog / "ctc-input.json", {"review": review})
    write_json(work / "speaker-catalog.json", {"cases": voice_cases})


def summarize(work):
    catalog = work / "catalog"
    clocks = catalog / "acoustic-capture.sha256"
    registration = pinned(catalog / "registration.json", clocks)
    ctc = pinned(catalog / "ctc" / "summary.json", clocks)
    whisper = pinned(catalog / "whisper.json", clocks)
    acoustic = pinned(catalog / "acoustic-results.json", work / "measurements.sha256")
    speaker = pinned(work / "speaker.json", work / "measurements.sha256")
    fit = pinned(work / "fit" / "summary.json", work / "results.sha256")
    if speaker["catalog_sha256"] != digest(work / "speaker-catalog.json"):
        raise ValueError("Speaker measurements do not match the rendered comparison")
    clip_ids = {row["case"] for row in registration["cases"]}
    observed = {row["case"]: row for row in acoustic["observations"]}
    identity = {row["id"]: row for row in speaker["rows"]}
    recognizers = {"ctc": {row["parent"]: row for row in ctc["rows"]},
                   "whisper": {row["parent"]: row for row in whisper["rows"]}}
    if any(rows.keys() != clip_ids for rows in (observed, identity, *recognizers.values())):
        raise ValueError("Scorers must cover every registered case and arm")

    rows = []
    for clip in registration["cases"]:
        key, arm = clip["case"], clip["arm"]
        if (observed[key]["audio_sha256"] != clip["sha256"] or identity[key]["waveform_sha256"] != clip["sha256"]
                or identity[key]["arm"] != arm or recognizers["ctc"][key]["hash"] != clip["sha256"]
                or recognizers["whisper"][key]["waveform_sha256"] != clip["sha256"]):
            raise ValueError(f"Scorers did not measure the same PCM for {key}")
        lexical = {}
        text = clip["text_normalized"]
        reference_words = len(re.findall(r"\w+", text.casefold()))
        for clock, field in (("ctc", "decoded"), ("whisper", "transcript")):
            transcript = recognizers[clock][key][field]
            lexical[clock] = {"word_edits": round(reference_words * word_error_rate(text, transcript)),
                              "exact_local_words": local_recognition(clip, transcript)["exact_local_words"]}
        rows.append({"id": key, "arm": arm, "anchor_case": clip["anchor_case"],
                     "cloned_voice_cosine": identity[key]["enrollment_cosine"], "consensus": observed[key]["consensus"],
                     "lexical": lexical, "reference_words": reference_words})
    outcomes = {}
    for arm in ARMS:
        cases = [row for row in rows if row["arm"] == arm]
        pairs = [row for row in acoustic["pair_results"] if row["arm"] == arm]
        if (len(cases) != len(fit["planned_recordings"]) or 2 * len(pairs) != len(cases)
                or any(len(pair["cases"]) != 2 for pair in pairs)):
            raise ValueError(f"Incomplete paired comparison for {arm}")
        outcomes[arm] = {
            "recordings": len(cases), "pairs": len(pairs),
            "pairs_with_both_pronunciations": sum(pair["both_roles_supported"] for pair in pairs),
            "phone_support": dict(Counter(row["consensus"] for row in cases)),
            "median_clone_cosine": median(row["cloned_voice_cosine"] for row in cases),
            "reference_words": sum(row["reference_words"] for row in cases),
            "lexical": {clock: {field: sum(row["lexical"][clock][field] for row in cases)
                                for field in ("word_edits", "exact_local_words")} for clock in recognizers},
        }
    stock, local = (outcomes[arm] for arm in ARMS)
    checks = {"improved_complete_pairs": local["pairs_with_both_pronunciations"] > stock["pairs_with_both_pronunciations"],
              "preserved_total_words": all(local["lexical"][key]["word_edits"] <= stock["lexical"][key]["word_edits"]
                                           for key in recognizers),
              "preserved_local_words": all(local["lexical"][key]["exact_local_words"] >= stock["lexical"][key]["exact_local_words"]
                                           for key in recognizers)}
    write_json(work / "comparison.json", {
        "scope": "Training-only original-clock inverse pronunciation comparison",
        "records": rows, "pair_results": acoustic["pair_results"], "outcomes": outcomes, "checks": checks,
        "admitted": all(checks.values()), "excluded_pairs": fit["excluded_pairs"],
        "fit_sha256": digest(work / "fit" / "summary.json"), "recognition_sha256": digest(clocks),
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="phase", required=True)
    certify = commands.add_parser("certify")
    certify.add_argument("work", type=Path)
    certify.add_argument("out", type=Path)
    certify.add_argument("--fit-pins", type=Path)
    setup = commands.add_parser("prepare")
    setup.add_argument("work", type=Path)
    setup.add_argument("human", type=Path)
    report = commands.add_parser("summarize")
    report.add_argument("work", type=Path)
    args = parser.parse_args()
    if args.phase == "certify":
        work = args.work.resolve()
        write_json(args.out, certify_render(work, args.fit_pins or work / "scaled.sha256"))
    elif args.phase == "prepare":
        prepare(args.work.resolve(), args.human.resolve())
    else:
        summarize(args.work.resolve())
