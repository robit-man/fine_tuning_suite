"""Score paired vowel-code replays with the original training-word guards."""

import re
from argparse import ArgumentParser
from pathlib import Path

from audit_opening_breath import digest, write_json
from score_contextual_shared_eval import local_recognition, pinned

from training_suite.evals.transcription import word_error_rate

ARMS = ("stock", "word-aligned", "phone-aligned")


def prepare(work, native_clocks=None):
    replay = work / "vowel-replay"
    manifest = pinned(replay / "render/manifest.json", replay / "render.sha256")
    plan = pinned(replay / "plan.json", replay / "plan.sha256")
    clocks = native_clocks.resolve() if native_clocks else work / "native-clocks"
    stock = pinned(clocks / "registration.json", clocks / "acoustic-capture.sha256")
    original = {row["case"]: row for row in stock["cases"]}
    planned = [row["id"] for row in plan["rows"]]
    if (manifest["plan_sha256"] != digest(replay / "plan.json") or [row["id"] for row in manifest["rows"]] != planned
            or set(planned) != original.keys()):
        raise ValueError("The rendered vowel comparison differs from its registered training scope")
    cases = []
    render = replay / "render"
    for rendered in manifest["rows"]:
        key = rendered["id"]
        clip = original[key]
        if tuple(rendered["arms"]) != ARMS or rendered["arms"]["stock"]["sha256"] != clip["sha256"]:
            raise ValueError(f"Native source or arm order changed for {key}")
        for arm in ARMS:
            item = rendered["arms"][arm]
            path = (render / item["file"]).resolve(strict=True)
            if not path.is_relative_to(render) or digest(path) != item["sha256"] or item["samples"] != clip["samples"]:
                raise ValueError(f"Invalid sealed audio for {key}/{arm}")
            cases.append({**clip, "case": f"{key}-{arm}", "anchor_case": key, "arm": arm,
                          "file": str(path), "sha256": item["sha256"]})
    out = replay / "catalog"
    out.mkdir(mode=0o700)
    write_json(out / "registration.json", {"teacher": stock["teacher"], "cases": cases,
                                           "manifest_sha256": digest(render / "manifest.json")})
    write_json(out / "ctc-input.json", {"review": [
        {"parent": clip["case"], "annotation": clip["text_normalized"], "review_stratum": clip["arm"],
         "speaker": clip["speaker"], "playback": {"file": clip["file"], "sha256": clip["sha256"]}} for clip in cases]})


def summarize(replay):
    catalog = replay / "catalog"
    inputs = catalog / "acoustic-capture.sha256"
    clips = pinned(catalog / "registration.json", inputs)["cases"]
    ctc = pinned(catalog / "ctc/summary.json", inputs)
    whisper = pinned(catalog / "whisper.json", inputs)
    acoustic = pinned(catalog / "acoustic-results.json", replay / "acoustic-results.sha256")
    clocks = {"ctc": ("decoded", "hash", {row["parent"]: row for row in ctc["rows"]}),
              "whisper": ("transcript", "waveform_sha256", {row["parent"]: row for row in whisper["rows"]})}
    observations = {row["case"]: row for row in acoustic["observations"]}
    all_cases = {row["case"] for row in clips}
    if (all_cases != observations.keys() or len(all_cases) != len(clips)
            or any(index.keys() != all_cases for _, _, index in clocks.values())):
        raise ValueError("All comparison arms must have the same complete recognition and phone coverage")

    records = []
    for clip in clips:
        key = clip["case"]
        reference = clip["text_normalized"]
        count = len(re.findall(r"\w+", reference.casefold()))
        condition = observations[key]
        if condition["audio_sha256"] != clip["sha256"]:
            raise ValueError(f"Phone evidence differs from sealed replay PCM for {key}")
        lexical = {}
        for name, (field, checksum, index) in clocks.items():
            row = index[key]
            if row[checksum] != clip["sha256"]:
                raise ValueError(f"{name} evidence differs from sealed replay PCM for {key}")
            lexical[name] = {"word_edits": round(word_error_rate(reference, row[field]) * count),
                             "exact_local_words": local_recognition(clip, row[field])["exact_local_words"]}
        records.append({"id": key, "anchor_case": clip["anchor_case"], "arm": clip["arm"], "role": clip["role"],
                        "focus": clip["focus"], "consensus": condition["consensus"], "words": count, "lexical": lexical})
    outcomes = {}
    for arm in ARMS:
        cases = [row for row in records if row["arm"] == arm]
        pairs = [row for row in acoustic["pair_results"] if row["arm"] == arm]
        if (not cases or len(cases) * len(ARMS) != len(records)
                or len(cases) != len(pairs) * 2 or any(len(pair["cases"]) != 2 for pair in pairs)):
            raise ValueError(f"Incomplete native contrast for {arm}")
        outcomes[arm] = {"recordings": len(cases), "pairs": len(pairs), "reference_words": sum(row["words"] for row in cases),
                         "complete_pairs": sum(row["both_roles_supported"] for row in pairs),
                         "lexical": {clock: {field: sum(row["lexical"][clock][field] for row in cases)
                                             for field in ("word_edits", "exact_local_words")} for clock in clocks}}
    baseline = outcomes["stock"]
    checks = {}
    for arm in ARMS[1:]:
        candidate = outcomes[arm]
        checks[arm] = {"improved_complete_pairs": candidate["complete_pairs"] > baseline["complete_pairs"],
                       "preserved_total_words": all(candidate["lexical"][clock]["word_edits"] <=
                                                    baseline["lexical"][clock]["word_edits"] for clock in clocks),
                       "preserved_local_words": all(candidate["lexical"][clock]["exact_local_words"] >=
                                                    baseline["lexical"][clock]["exact_local_words"] for clock in clocks)}
    write_json(replay / "comparison.json", {"scope": "Training-only matched original-voice vowel code comparisons",
                                            "checks": checks, "admitted": [arm for arm, trial in checks.items() if all(trial.values())],
                                            "outcomes": outcomes, "rows": records, "pair_results": acoustic["pair_results"],
                                            "measurements_sha256": digest(replay / "acoustic-results.sha256")})


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("prepare", "summarize"))
    cli.add_argument("work", type=Path)
    cli.add_argument("--native-clocks", type=Path)
    args = cli.parse_args()
    if args.phase == "prepare":
        prepare(args.work.resolve(), args.native_clocks)
    else:
        summarize(args.work.resolve())
