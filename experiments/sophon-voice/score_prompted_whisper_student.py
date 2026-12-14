"""Score a five-arm, text-generated Talker comparison on the registered development prompts."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import mean

from audit_opening_breath import digest, read_pinned, write_json
from fit_paired_whisper_mel import verified_file
from fit_whisper_phone_aligned_mels import read_manifest
from score_native_whisper_transfer import measure_audio
from training_suite.evals.transcription import word_error_counts


CLOCKS = ("ctc", "whisper")
PROFILES = ("existing", "student")
PROJECTION_PROFILES = ("existing", "projected", "projected_norm")


def reader_rows(root, banks):
    pairs = {}
    admission = read_pinned(root / "registration.json", digest(root / "registration.json"))
    for row in admission["pairs"]:
        pairs[row["id"]] = {"neutral": row["takes"]["neutral"], "directed": row["takes"]["whisper"]}
    for bank in banks:
        for row in read_pinned(bank, digest(bank))["rows"]:
            pairs[row["id"]] = {role: {"path": row[name]["file"], "sha256": row[name]["sha256"]}
                                for role, name in (("neutral", "neutral"), ("directed", "directed"))}
    return pairs


def read(path):
    return read_pinned(path, digest(path))


def registered_profiles(work, render, registration):
    if "candidate_lock_sha256" in registration:
        expected = registration["candidate_lock_sha256"]
        plan = read_pinned(work / "projection-registration.json", expected)
        profiles = ("existing", "projected_norm")
        if (registration["cohort"] != "independent" or render.get("projection_registration_sha256") != expected
                or plan["supplemental_source_registration"]["sha256"] != registration["source_registration_sha256"]
                or plan["spectral_profile"]["sha256"] != registration["profile_sha256"]
                or tuple(plan["native_arms"]) != profile_arms(profiles)
                or plan["native_arms"] != registration["native_arms"]):
            raise ValueError("Score only the frozen supplemental projection arms")
        return profiles
    if "projection_registration_sha256" not in render:
        return PROFILES
    plan = read_pinned(work / "projection-registration.json", render["projection_registration_sha256"])
    if (registration.get("cohort", "development") != "development"
            or plan["source_registration_sha256"] != render["registration_sha256"]
            or plan["spectral_profile_sha256"] != registration["profile_sha256"]
            or plan["variants"] != ["existing", "remove_speaker_subspace", "remove_speaker_subspace_with_bounded_norm_match"]):
        raise ValueError("Use the frozen speaker projection arms on the original development panel")
    return PROJECTION_PROFILES


def profile_arms(profiles):
    return ("stock", *(f"{profile}_{strength}" for profile in profiles for strength in ("half", "full")))


def catalog(work, source):
    registration = read(work / "registration.json")
    independent = registration.get("cohort") == "independent"
    render = read_manifest(work / "rendered.json", work / "native-evidence.sha256")
    arms = profile_arms(registered_profiles(work, render, registration))
    stock = read_manifest(source / "native/summary.json", source / "capture-evidence.sha256")
    originals = {row["id"]: row for row in stock["rows"]}
    cases = {row["id"]: row for row in registration["cases"]}
    if (render["registration_sha256"] != digest(work / "registration.json")
            or len(render["rows"]) != len(cases) or len(cases) != len(registration["cases"])
            or {row["id"] for row in render["rows"]} != cases.keys() or cases.keys() != originals.keys()):
        raise ValueError("The comparison must preserve the registered prompts and stock generations")
    if independent:
        origin = read_manifest(source / "native/source.json", source / "capture-evidence.sha256")
        if origin["panel_sha256"] != registration["panel_sha256"]:
            raise ValueError("Use stock from the frozen independent text panel")
    elif registration["generated_summary_sha256"] != digest(source / "native/summary.json") or len(cases) != 22:
        raise ValueError("Use all 22 verified development stock generations")
    recognition = []
    for row in render["rows"]:
        key = row["id"]
        original = originals[key]
        if (row["text"] != original["tagged_text"] or row["fold"] != cases[key]["fold"]
                or row["arms"].keys() != set(arms) or row["arms"]["stock"]["sha256"] != original["waveform_sha256"]):
            raise ValueError(f"Prompt, checkpoint, or bit-exact stock changed for {key}")
        for arm, take in row["arms"].items():
            verified_file(work, take["file"], take["sha256"])
            if take["samples"] != original["replay_samples"]:
                raise ValueError(f"Sample clock changed for {key}/{arm}")
            if independent or arm != "stock":
                identity = key if arm == "stock" else f"{key}-{arm}"
                recognition.append({"id": identity, "text": row["text"], "language": original["language"],
                                    "file": take["file"], "samples": take["samples"],
                                    "waveform_sha256": take["sha256"], "max_arrival_gap_ms": None})
    write_json(work / "prompted-ctc-catalog.json", {"review": [
        {"parent": row["id"], "annotation": row["text"], "speaker": "default", "review_stratum": "prompted",
         "playback": {"file": row["file"], "sha256": row["waveform_sha256"]}} for row in recognition
    ]})
    for index in range(4):
        write_json(work / f"prompted-whisper-{index}-catalog.json", {"cases": recognition[index::4]})


def clocks(source, work, complete_count, independent):
    stock_ctc, stock_whisper = [read_manifest(source / name, source / "clock-evidence.sha256") for name in (
        "generated-ctc/summary.json", "generated-whisper.json"
    )]
    new_ctc = read(work / "prompted-ctc/summary.json")
    if (stock_ctc["input_sha256"] != digest(source / "generated-ctc-catalog.json")
            or stock_whisper["catalog_sha256"] != digest(source / "generated-whisper-catalog.json")
            or new_ctc["input_sha256"] != digest(work / "prompted-ctc-catalog.json")
            or any(new_ctc[key] != stock_ctc[key] for key in ("aligner_sha256", "device", "compute_dtype", "guard_s"))):
        raise ValueError("The CTC control and candidate must use the same frozen recognition path")
    new_whisper = []
    for index in range(4):
        chunk = read(work / f"prompted-whisper-{index}.json")
        if (chunk["catalog_sha256"] != digest(work / f"prompted-whisper-{index}-catalog.json")
                or any(chunk[key] != stock_whisper[key] for key in
                       ("asr_model_sha256", "device", "compute_type", "gpu", "temperature_fallback"))):
            raise ValueError("The Whisper control and candidate must use the same frozen recognition path")
        new_whisper.extend(chunk["rows"])
    retained_ctc = [] if independent else stock_ctc["rows"]
    retained_whisper = [] if independent else stock_whisper["rows"]
    ctc = {row["parent"]: row for row in (*retained_ctc, *new_ctc["rows"])}
    whisper = {row["id"]: row for row in (*retained_whisper, *new_whisper)}
    new_count = complete_count if independent else complete_count - len(retained_ctc)
    if (len(new_ctc["rows"]) != new_count or len(new_whisper) != new_count or len(ctc) != complete_count
            or ctc.keys() != whisper.keys()):
        raise ValueError("Both recognizers must cover every waveform identity exactly once")
    return ctc, whisper


def compare(totals, rows, profile, gates, words):
    half, full = f"{profile}_half", f"{profile}_full"
    order = 0
    errors = []
    for row in rows:
        stock, middle, strongest = (row["arms"][arm]["voiced"] for arm in ("stock", half, full))
        order += stock > middle > strongest
        errors.append(abs(strongest - stock - row["human_delta"]))
    bound = gates["maximum_added_wer_each_clock_at_each_strength"] * words
    added = {arm: {clock: totals[arm][clock] - totals["stock"][clock] for clock in CLOCKS} for arm in (half, full)}
    words_pass = all(value <= bound for result in added.values() for value in result.values())
    order_pass = order / len(rows) >= gates["minimum_ordered_case_fraction"]
    error = {"stock": mean(abs(row["human_delta"]) for row in rows), "full": mean(errors)}
    matches_human = error["full"] < error["stock"]
    return {"ordered": order, "voicing_error": error, "added_edits": added, "word_gate": words_pass,
            "order_gate": order_pass, "human_delta_gate": matches_human,
            "waveform_pass": words_pass and order_pass and matches_human}


def score(work, source, fitting, banks, profile_path, clock_reference=None):
    registration = read(work / "registration.json")
    independent = registration.get("cohort") == "independent"
    profile = read_pinned(profile_path, registration["profile_sha256"])
    gates = profile["gates"]
    rendered = read_manifest(work / "rendered.json", work / "native-evidence.sha256")
    profiles = registered_profiles(work, rendered, registration)
    arm_names = profile_arms(profiles)
    cases = {row["id"]: row for row in registration["cases"]}
    if rendered["registration_sha256"] != digest(work / "registration.json"):
        raise ValueError("The native rendering registration changed after scoring started")
    if independent:
        if clock_reference is None:
            raise ValueError("Pin the original recognizer configuration for independent scoring")
        pairs = {key: row["source_case"] for key, row in cases.items()}
        human = {row["source_case"]: {role: {"path": row["reference"][role]["file"],
                 "sha256": row["reference"][role]["sha256"]} for role in ("neutral", "directed")} for row in cases.values()}
    else:
        if banks is None:
            raise ValueError("Use the two registered development human reference banks")
        fitting_rows = read_manifest(fitting / "score-catalog.json", fitting / "score-evidence.sha256")["rows"]
        fitting_pairs = {row["id"]: row["pair"] for row in fitting_rows}
        human = reader_rows(fitting.parent, banks)
        pairs = {key: fitting_pairs[row["source_case"]] for key, row in cases.items()}
    ctc, whisper = clocks(clock_reference or source, work, len(cases) * len(arm_names), independent)
    totals = {arm: dict.fromkeys(CLOCKS, 0) for arm in arm_names}
    results = []
    words = 0
    for row in rendered["rows"]:
        key = row["id"]
        reference = row["text"]
        arms = {}
        for arm, take in row["arms"].items():
            identity = key if arm == "stock" else f"{key}-{arm}"
            pin = take["sha256"]
            path = verified_file(work, take["file"], pin)
            if (ctc[identity]["hash"] != pin or whisper[identity]["input_sha256"] != pin
                    or whisper[identity]["reference"] != reference):
                raise ValueError(f"Recognition lost the pinned waveform or reference for {identity}")
            text = {"ctc": ctc[identity]["decoded"], "whisper": whisper[identity]["transcript"]}
            edits = {clock: word_error_counts(reference, text[clock])[0] for clock in CLOCKS}
            for clock in CLOCKS:
                totals[arm][clock] += edits[clock]
            arms[arm] = {"file": take["file"], "sha256": pin, "edits": edits, "transcripts": text,
                         "voiced": measure_audio(path)["active_fraction_voiced"]}
        pair = human[pairs[key]]
        neutral, directed = (measure_audio(verified_file(Path("/"), pair[role]["path"], pair[role]["sha256"]))[
            "active_fraction_voiced"] for role in ("neutral", "directed"))
        count = word_error_counts(reference, reference)[1]
        words += count
        result = {"id": key, "text": reference, "fold": row["fold"], "words": count, "arms": arms,
                  "human_pair": pairs[key], "human_delta": directed - neutral}
        if independent:
            result["actor"] = cases[key]["actor"]
        results.append(result)
        print(f"Prompted acoustic measures {len(results)}/{len(cases)}", flush=True)
    decisions = {name: compare(totals, results, name, gates, words) for name in profiles}
    if not independent:
        for decision in decisions.values():
            decision["development_pass"] = decision["waveform_pass"]
    write_json(work / "prompted-decision.json", {
        "scope": (rendered["scope"] if "projection_registration_sha256" in rendered else
                  registration.get("scope", "Development-only prompted text generation with the original Talker and default voice")),
        "cohort": registration.get("cohort", "development"),
        "source_pairs": registration.get("source_pairs", len(cases)),
        "prescreen_registered_pairs": registration.get("prescreen_registered_pairs", len(cases)),
        "render_sha256": digest(work / "rendered.json"), "registration_sha256": digest(work / "registration.json"),
        "prompts": len(results), "words": words, "exact_stock": len(results), "totals": totals, "gates": gates,
        "decisions": decisions, "rows": results,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("catalog", "score"))
    for name in ("work", "source", "fitting", "profile"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--banks", type=Path, nargs=2)
    parser.add_argument("--clock-reference", type=Path)
    args = parser.parse_args()
    if args.phase == "catalog":
        catalog(args.work, args.source)
    else:
        score(args.work, args.source, args.fitting, args.banks, args.profile, args.clock_reference)
