"""Bind and score disjoint native affect development and reserve panels."""

import argparse
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from score_native_delivery import LEVELS


def load(path):
    return read_pinned(path, digest(path))


def cohort(plan, name="development"):
    styles = plan["styles"]
    if not styles or len(set(styles)) != len(styles) or tuple(plan["levels_percent"]) != LEVELS:
        raise ValueError("Unexpected direction or strength registration")
    take_styles = {"neutral", *styles}
    development, reserve = (plan["cohorts"][key] for key in ("development", "reserve"))
    n = len(development)
    directions = len(styles)
    denominators = {"scripts": n, "stock_renders": n, "directed_renders": n * directions * len(LEVELS),
                    "adjacent_comparisons": n * directions * (len(LEVELS) - 1), "exact_zero_pairs": n * directions}
    if not n or len(reserve) != n or plan["per_cohort"] != denominators:
        raise ValueError("Frozen qualification denominators changed")
    actors, scripts, ids, row_groups = set(plan["fitting_reader_ids"]), set(), set(), set()
    for split, cases in (("development", development), ("reserve", reserve)):
        seen_actors, seen_groups = set(), set()
        for case in cases:
            if (case["split"] != split or case["speaker"] in actors or case["id"] in ids
                    or case["script_sha256"] in scripts or set(case["takes"]) != take_styles):
                raise ValueError(f"Unexpected actor, script or take reuse in {split}")
            seen_actors.add(case["speaker"])
            scripts.add(case["script_sha256"])
            ids.add(case["id"])
            for style, take in case["takes"].items():
                if (take["speaker_id"], take["transcript"], take["emotion"], take["language"]) != (
                        case["speaker"], case["text"], style, "en"):
                    raise ValueError("A matched take changes actor, text, direction or language")
                seen_groups.add((take["shard"], take["group"]))
        if seen_groups & row_groups:
            raise ValueError("Development would read a reserve Parquet row group")
        actors.update(seen_actors)
        row_groups.update(seen_groups)
    return {row["id"]: row for row in plan["cohorts"][name]}


def freeze(out, hold, name="development"):
    plan = load(hold)
    cases = cohort(plan, name)
    if any(digest(Path(path)) != expected for path, expected in plan["sources"].items()):
        raise ValueError("A registered source metadata receipt changed")
    write_json(out / "panel.json", [[ident, "en", row["text"]] for ident, row in cases.items()])
    write_json(out / "human" / "registration.json", {
        "scope": f"Reader- and script-disjoint {name} after verified checkpoint qualification",
        "cohort": name,
        "hold_sha256": digest(hold), "revision": plan["revision"], "style_order": ["neutral", *plan["styles"]],
        "registered_cases": len(cases), "development_triplets": len(cases), "cases": list(cases.values()),
    })


def verify_development(decision, hold_pin, fit_pin, condition, schedule_pin=None):
    required = {"strength_order", "zero_pcm", "whisper_words", "ctc_words"}
    if (decision["passed_development_screen"] is not True or decision["gates"].keys() != required
            or any(decision["gates"][gate] is not True for gate in required)
            or decision["fit_sha256"] != fit_pin or decision["hold_sha256"] != hold_pin
            or decision["condition_sha256"] != condition or decision["reserve_audio_read"] is not False
            or decision.get("strength_schedule_sha256") != schedule_pin):
        raise ValueError("A sealed passing development decision for this condition and panel is required")


def verify_release(development, hold_pin, fit_pin, condition, schedule_pin=None):
    seal = development / "qualification.sha256"
    decision_path = development / "decision.json"
    matches = [checksum for line in seal.read_text().splitlines()
               for checksum, _, filename in (line.partition("  "),) if filename == str(decision_path)]
    if len(matches) != 1:
        raise ValueError("The development qualification must seal exactly one decision")
    evidence = read_pinned(decision_path, matches[0])
    verify_development(evidence, hold_pin, fit_pin, condition, schedule_pin)
    return matches[0]


def released_schedule(path, pin, plan, hold_pin, fit_pin, condition_pin):
    schedule = read_pinned(path, pin)
    acoustic = read_pinned(path.parent.parent / "calibration.json", schedule["acoustic_sha256"])
    words = read_pinned(path.parent / "decision.json", schedule["word_decision_sha256"])
    matrix = schedule["effective_percent_by_direction"]
    if (schedule["fit"]["sha256"] != fit_pin or schedule["conditions"]["sha256"] != condition_pin
            or schedule["hold"]["sha256"] != hold_pin or not acoustic["training_acoustic_gate_passed"]
            or not words["fitting_word_gate_passed"] or set(matrix) != set(plan["styles"])
            or schedule["requested_percent"] != [int(arm) for arm in LEVELS]):
        raise ValueError("The calibrated schedule must match the passing fitting gates, hold and selected fit")
    for style, levels in matrix.items():
        if (len(levels) != len(LEVELS) or levels[0] != 0 or levels[-1] > 200
                or any(type(gain) is not int for gain in levels) or sorted(set(levels)) != levels
                or levels != [int(gain) for gain in acoustic["by_style"][style]["proposed_schedule"]]):
            raise ValueError(f"Invalid or changed native strength schedule for {style}")
    return {"strength_schedule_sha256": pin, "effective_percent_by_direction": matrix}


def ready(out, hold, fit, source, name="development", development=None, schedule=None, schedule_pin=None):
    plan = load(hold)
    cases = cohort(plan, name)
    registration = load(fit / "registration.json")
    summary = load(fit / "fit/summary.json")
    condition = fit / "fit/conditions.safetensors"
    condition_pin = (summary["best"] or {}).get("condition_sha256")
    preflight = load(fit / "preflight.json")
    if (summary["registration_sha256"] != digest(fit / "registration.json") or not condition_pin
            or set(summary["styles"]) != set(plan["styles"]) or digest(condition) != condition_pin
            or not preflight["eligible"] or preflight["fresh_held_registration_sha256"] != digest(hold)):
        raise ValueError("The selected condition does not match the frozen holdout and optimizer")
    hold_pin = digest(hold)
    fit_pin = digest(fit / "fit/summary.json")
    release = released_schedule(schedule, schedule_pin, plan, hold_pin, fit_pin, condition_pin) if schedule else {}
    if name == "reserve":
        if development is None:
            raise ValueError("Reserve access requires the sealed development receipt")
        release.update(development=str(development), development_decision_sha256=verify_release(
            development, hold_pin, fit_pin, condition_pin, schedule_pin))
    held_actors = {row["speaker"] for rows in plan["cohorts"].values() for row in rows}
    held_scripts = {row["script_sha256"] for rows in plan["cohorts"].values() for row in rows}
    fit_train_actors = {registration["links"][key]["speaker_id"] for key in registration["groups"]["train"]}
    if any(row["speaker_id"] in held_actors or row["text_sha256"] in held_scripts
           for row in registration["links"].values()):
        raise ValueError("The optimizer overlaps the held actors or scripts")
    scale = load(source)
    source_reg = source.with_name("registration.json")
    if (scale["registration_sha256"] != digest(source_reg)
            or plan["sources"].get(str(source_reg)) != digest(source_reg)):
        raise ValueError("Acoustic scale must come from the frozen fitting source")
    selected = [row for row in scale["rows"] if row["admitted_twin_clock"] and row["reader"] in fit_train_actors]
    if set(plan["styles"]) != {row["direction"] for row in selected} or any(
            row["script_sha256"] in held_scripts for row in selected):
        raise ValueError("The fitting-only acoustic scale has incomplete or overlapping directions")
    expected = [[key, "en", row["text"]] for key, row in cases.items()]
    staged = load(out / "human/registration.json")
    if (load(out / "panel.json") != expected or staged["cases"] != list(cases.values())
            or staged.get("cohort", "development") != name or staged["hold_sha256"] != hold_pin):
        raise ValueError("The staged panel differs from its frozen scripts or cohort")
    write_json(out / "training-features.json", {"feature_names": scale["features"], "source_sha256": digest(source),
              "train_readers": sorted(fit_train_actors), "scale_source_counts": dict(Counter(row["direction"] for row in selected)),
              "pairs": {"train": [{"acoustic_target": row["contrast"]} for row in selected]}})
    write_json(out / "access.json", {"scope": f"Frozen {name} only", "cohort": name, "hold_sha256": hold_pin,
              "condition_sha256": condition_pin, "fit_sha256": fit_pin, **release})


def bind(out, hold, name="development"):
    plan = load(hold)
    cases = cohort(plan, name)
    human = load(out / "human/audio.json")
    access = load(out / "access.json")
    split = "dev" if name == "development" else "reserve"
    if (access["hold_sha256"] != digest(hold) or access.get("cohort", "development") != name
            or human["input_registration_sha256"] != digest(out / "human/registration.json")):
        raise ValueError("The frozen cohort access or audio provenance is missing")
    expected = {(key, style) for key in cases for style in ("neutral", *plan["styles"])}
    actual, manifest = set(), []
    for row in human["audio"]:
        ident, style = row["case"], row["style"]
        key = (ident, style)
        path = out / "human/pcm" / f"{ident}-{style}.wav"
        if (key not in expected or key in actual or row["speaker"] != cases[ident]["speaker"]
                or row["script_sha256"] != cases[ident]["script_sha256"] or row["file"] != f"pcm/{path.name}"
                or digest(path) != row["sha256"]):
            raise ValueError("A recorded take failed provenance or completeness")
        actual.add(key)
        manifest.append({"id": f"{ident}-{style}", "speaker_id": row["speaker"], "split": split,
                         "audio": {"path": path.relative_to(out).as_posix(), "sha256": row["sha256"]}})
    if actual != expected:
        raise ValueError("The matched development audio inventory is incomplete")
    write_json(out / "human-corpus.json", {"samples": manifest})
    panel_pin = digest(out / "panel.json")
    schedule = {key: access[key] for key in ("strength_schedule_sha256", "effective_percent_by_direction") if key in access}
    write_json(out / "registration.json", {
        "scope": f"Fresh matched native component {name}", "seed": plan["seed"], "hold_sha256": digest(hold),
        "human_split": split, "cohort": name, **schedule,
        "source_manifest_sha256": digest(out / "human-corpus.json"),
        "target_source_sha256": digest(out / "training-features.json"),
        "by_style": {style: {"panel": "panel.json", "sha256": panel_pin, "level_panel": "panel.json",
                             "level_sha256": panel_pin, "count": len(cases), "level_count": len(cases),
                             "links": {key: {"neutral": f"{key}-neutral", "directed": f"{key}-{style}",
                                             "actor": row["speaker"], "text_sha256": row["script_sha256"]}
                                       for key, row in cases.items()}}
                     for style in plan["styles"]},
    })


def evaluate(plan, wave, ctc, name="development"):
    cases = cohort(plan, name)
    keys = {(style, ident) for style in plan["styles"] for ident in cases}
    arms = ("stock", *LEVELS)
    expected_ctc = {(style, ident, arm) for style, ident in keys for arm in arms}
    observed = {(row["style"], row["case"], row["arm"]): row for row in ctc["rows"]}
    value = wave["overall"]
    whisper_bound = value["word_error_delta_ci95_pp"][1]
    ctc_bound = ctc["word_error_delta_ci95_pp"][1]
    if not all(math.isfinite(value) for value in (whisper_bound, ctc_bound)):
        raise ValueError("The frozen word-error confidence bounds must be finite")
    denominators = plan["per_cohort"]
    indexed = {(row["style"], row["case"]): row for row in wave["rows"]}
    if (indexed.keys() != keys or len(wave["rows"]) != len(keys) or value["cases"] != len(keys)
            or value["adjacent_levels_total"] != denominators["adjacent_comparisons"]
            or value["zero_pcm_cases"] != denominators["exact_zero_pairs"]
            or ctc["independent_scripts"] != len(cases) or observed.keys() != expected_ctc
            or len(ctc["rows"]) != len(expected_ctc) or value["script_clusters"] != len(cases)):
        raise ValueError("The reports must retain every frozen case, strength and independent script")
    by_style = defaultdict(lambda: defaultdict(Counter))
    for (style, ident), row in indexed.items():
        if set(row["lexical"]) != set(arms) or row["script"] != cases[ident]["script_sha256"]:
            raise ValueError("A word score changed its registered strength or script")
        for arm, lexical in row["lexical"].items():
            independent = observed[style, ident, arm]
            if lexical["waveform_sha256"] != independent["waveform_sha256"]:
                raise ValueError("The independent word clocks did not score the same sound")
            by_style[style][arm].update({"takes": 1, "word_count_whisper": lexical["reference_words"],
                                        "whisper_edits": lexical["word_edits"], "ctc_edits": independent["word_edits"],
                                        "word_count_ctc": independent["reference_words"]})
    gates = {"strength_order": value["adjacent_levels_ordered"] / value["adjacent_levels_total"] >=
                               plan["minimum_adjacent_strength_order"],
             "zero_pcm": value["zero_pcm_matches"] == value["zero_pcm_cases"],
             "whisper_words": whisper_bound <= plan["max_word_error_increase_pp"],
             "ctc_words": ctc_bound <= plan["max_word_error_increase_pp"]}
    return gates, by_style


def decide(out, hold, fit, name="development"):
    plan = load(hold)
    wave, ctc = (load(out / name) for name in ("report.json", "ctc-score.json"))
    fit_file = fit / "fit/summary.json"
    fit_pin = digest(fit_file)
    access = load(out / "access.json")
    panel = load(out / "registration.json")
    if (access.get("cohort", "development") != name or wave["fit_sha256"] != fit_pin
            or access["hold_sha256"] != digest(hold) or access["fit_sha256"] != fit_pin
            or any(panel.get(key) != access.get(key)
                   for key in ("strength_schedule_sha256", "effective_percent_by_direction"))
            or wave["registration_sha256"] != digest(out / "registration.json")):
        raise ValueError("The waveform score belongs to a different selected fit or held panel")
    schedule_pin = access.get("strength_schedule_sha256")
    release = {"strength_schedule_sha256": schedule_pin} if schedule_pin is not None else {}
    if name == "reserve":
        prior = verify_release(Path(access["development"]), digest(hold), fit_pin, access["condition_sha256"], schedule_pin)
        if prior != access["development_decision_sha256"]:
            raise ValueError("The reserve decision must retain its original development release")
        release["development_decision_sha256"] = prior
    gates, by_style = evaluate(plan, wave, ctc, name)
    write_json(out / "decision.json", {"gates": gates, f"passed_{name}_screen": all(gates.values()),
               "cohort": name, "component_only": True, "reserve_audio_read": name == "reserve",
               "hold_sha256": digest(hold), "fit_sha256": fit_pin, **release,
               "condition_sha256": access["condition_sha256"], "word_counts_by_style_and_strength": by_style,
               "waveform_report_sha256": digest(out / "report.json"), "ctc_sha256": digest(out / "ctc-score.json")})
    manifest(out, plan, fit_file, wave, ctc, name)


def manifest(out, plan, fit_file, wave, ctc, name="development"):
    root = fit_file.parent.parent.parent
    schedule = load(out / "registration.json").get("effective_percent_by_direction")

    def point(source, pointer):
        return {"source": source, "pointer": pointer}

    metrics = []
    for label, source, pointer, total, operator, threshold in (
        ("Ordered strength steps", "delivery", "/overall/adjacent_levels_ordered", "/overall/adjacent_levels_total",
         ">=", plan["minimum_adjacent_strength_order"]),
        ("Exact neutral controls", "delivery", "/overall/zero_pcm_matches", "/overall/zero_pcm_cases", "=", 1),
        ("Whisper word-error upper bound", "delivery", "/overall/word_error_delta_ci95_pp/1", None,
         "<=", plan["max_word_error_increase_pp"]),
        ("CTC word-error upper bound", "ctc", "/word_error_delta_ci95_pp/1", None, "<=", plan["max_word_error_increase_pp"]),
    ):
        metric = {"value": point(source, pointer)}
        if total:
            metric["denominator"] = point(source, total)
        metrics.append({"group": "Frozen component checks", "name": label, "detail": "Matched native waveform comparison on all registered scripts.",
                        "candidate": metric,
                        "gate": {"operator": operator, "target": threshold, "display": f"{operator} {threshold:g}"}})
    for style in plan["styles"]:
        base = f"/by_style/{style}"
        metrics.append({"group": "By direction", "name": f"Ordered {style} strength steps",
                        "detail": "Projection toward the same-reader human reference.", "candidate": {
            "value": point("delivery", f"{base}/adjacent_levels_ordered"),
            "denominator": point("delivery", f"{base}/adjacent_levels_total")}})
    case = plan["cohorts"][name][0]["id"]
    examples = []
    for row in wave["rows"]:
        if row["case"] != case:
            continue
        style = row["style"]
        tracks = []
        for arm in ("stock", *LEVELS):
            take = row["lexical"][arm]
            phase = "stock" if arm == "stock" else "candidate"
            path = out / phase / style / arm / f"{case}.wav"
            label = "Original Talker" if arm == "stock" else f"Strength {int(arm) / 100:g}"
            if schedule is not None and arm != "stock":
                label += f" (applied gain {schedule[style][LEVELS.index(arm)] / 100:g})"
            tracks.append({"label": label,
                           "path": path.relative_to(root).as_posix(), "sha256": take["waveform_sha256"],
                           "transcript": take["transcript"], "transcript_source": "Automatic Whisper transcript"})
        examples.append({"id": f"{style}-{case}", "reference": row["lexical"]["stock"]["reference"],
                         "direction": style, "tracks": tracks})
    files = {"delivery": out / "report.json", "ctc": out / "ctc-score.json", "decision": out / "decision.json", "fit": fit_file}
    write_json(out / "report-manifest.json", {"schema": 1, "title": f"Phosphor four-direction affect controls · {name}",
              "date": datetime.now(timezone.utc).date().isoformat(), "scope": f"Frozen {name} with disjoint readers and scripts",
              "summary": (f"{wave['overall']['adjacent_levels_ordered']} of {wave['overall']['adjacent_levels_total']} ordered steps. "
                          f"Independent CTC scored {ctc['independent_scripts']} scripts."),
              "arms": {"baseline": "Original Talker", "candidate": "Selected native affect conditions"},
              "setup": [{"label": "Measured route", "value": "Original Talker, E2 and HiFT on this workstation to 24 kHz PCM"},
                        {"label": "Condition digest", "value": load(fit_file)["best"]["condition_sha256"]}],
              "sources": {name: {"label": name, "path": path.relative_to(root).as_posix(), "sha256": digest(path)}
                          for name, path in files.items()}, "metrics": metrics,
              "audio": {"selection": f"First registered {name} script at all strengths, original PCM level.", "examples": examples},
              "method": ["Same-reader recorded contrast defines strength direction. The acoustic scale uses fitting readers only.",
                         "Whisper and CTC use the same captured sound. Confidence intervals resample whole scripts."],
              "qualifications": [{"name": "Independent confirmation", "detail": "Blind preference and clone transfer retain separate gates."},
                                 {"name": "Device validation", "detail": "Use Egg or this workstation for physical microphone and speaker tests."}]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("freeze", "ready", "bind", "decide"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hold", type=Path, required=True)
    parser.add_argument("--fit", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--cohort", choices=("development", "reserve"), default="development")
    parser.add_argument("--development", type=Path)
    parser.add_argument("--strength-schedule", type=Path)
    parser.add_argument("--strength-schedule-sha256")
    args = parser.parse_args()
    if (args.step in ("ready", "decide") and args.fit is None) or (args.step == "ready" and args.source is None):
        parser.error("This step requires its fit or acoustic source receipt")
    if bool(args.strength_schedule) != bool(args.strength_schedule_sha256):
        parser.error("Supply the calibrated schedule and its pinned digest together")
    actions = {"freeze": (freeze, (args.cohort,)), "ready": (ready, (args.fit, args.source, args.cohort, args.development,
               args.strength_schedule, args.strength_schedule_sha256)),
               "bind": (bind, (args.cohort,)), "decide": (decide, (args.fit, args.cohort))}
    action, inputs = actions[args.step]
    action(args.out, args.hold, *inputs)
