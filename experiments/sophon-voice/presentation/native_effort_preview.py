"""Present fixed fitting waveforms and decisions at their original PCM level."""

from argparse import ArgumentParser
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from build_report import build
from search_native_effort import BASELINE, VALIDATION_CANDIDATE


def exact_captures(plan, rendered):
    captures = {row["id"]: (number, row) for number, row in enumerate(rendered["rows"])}
    count = len(captures)
    if (set(captures) != set(plan["trials"]) or len(rendered["rows"]) != count
            or any(rendered[key] != count for key in ("planned", "completed", "replay_exact"))
            or any(not row["native_replay_exact"] or row["replay_sha256"] != row["waveform_sha256"]
                   for _, row in captures.values())):
        raise ValueError("The fitting render must cover the frozen panel with exact replay")
    return captures


def track_take(run, root, captures, take, label, text):
    number, row = captures[take]
    path = run / "render" / f"{take}.wav"
    if row["tagged_text"] != text or digest(path.with_name(f"{take}-replay.wav")) != row["waveform_sha256"]:
        raise ValueError(f"The original text or exact replay changed for {take}")
    return {"label": label, "path": path.relative_to(root).as_posix(),
            "sha256": {"source": "render", "pointer": f"/rows/{number}/waveform_sha256"}}


def exact_neutral_count(plan, captures):
    return sum(captures[case["stock"]][1]["waveform_sha256"] == captures[case["zero"]][1]["waveform_sha256"]
               for case in plan["cases"])


def preview(run, root, fit_path, plan_pin, render_pin, source_pin):
    files = {"plan": (run / "search.json", plan_pin),
             "render": (run / "render/summary.json", render_pin),
             "renderer": (run / "render/source.json", source_pin)}
    plan, rendered, renderer = (read_pinned(*files[key]) for key in files)
    fit_pin = plan["batch_fit_sha256"]
    fit = read_pinned(fit_path, fit_pin)
    files["fit"] = fit_path, fit_pin
    changed = plan["declared_changed_styles"]
    compared = {case["style"] for case in plan["cases"]
                if case["arms"][BASELINE] != case["arms"][VALIDATION_CANDIDATE]}
    if (plan.get("phase") is not None or plan["optimizer_validation_audio_opened"] is not False
            or fit["optimizer_validation_audio_opened"] is not False
            or changed != fit["best"]["styles"] or not changed or len(changed) != len(set(changed))
            or plan["proposals"] != [BASELINE, VALIDATION_CANDIDATE]
            or plan["strengths"] != [50, 100, 150]
            or compared != set(changed)
            or not all(fit["fitting_envelope"][style]["accepted"] is True for style in changed)
            or renderer["search_sha256"] != plan_pin or renderer["voice_sha256"] != fit["voice_sha256"]
            or renderer["delivery_panel_sha256"] != plan["delivery_panel_sha256"]
            or renderer["panel_sha256"] != plan["panel_sha256"] or renderer["independent_render_phase"] is not True
            or renderer["audit_sha256"] != fit["audit_sha256"] or renderer["sample_rate_hz"] != 24_000):
        raise ValueError("The preview requires the fixed fitting candidate and its original Talker render")

    captures = exact_captures(plan, rendered)
    count = len(captures)

    def track(take, label, text):
        return track_take(run, root, captures, take, label, text)

    examples = []
    for style in changed:
        case = min((case for case in plan["cases"] if case["style"] == style), key=lambda row: row["id"])
        text = captures[case["stock"]][1]["tagged_text"]
        tracks = [track(case["stock"], "Neutral", text)]
        for strength in plan["strengths"]:
            for arm, label in ((BASELINE, "Guarded baseline"), (VALIDATION_CANDIDATE, "Fitted candidate")):
                tracks.append(track(case["arms"][arm][str(strength)], f"{label} · {strength}%", text))
        examples.append({"id": style, "reference": text, "tracks": tracks})

    neutral_matches = exact_neutral_count(plan, captures)
    return {"schema": 1, "title": "Phosphor affect fitting preview", "date": datetime.now(timezone.utc).date().isoformat(),
            "scope": "Original Talker synthesis on fitting scripts with the pinned default clone.",
            "summary": f"Captured {count} original renders for {len(plan['cases'])} fitting pairs.",
            "arms": {"baseline": "Guarded baseline", "candidate": "Fitted candidate"},
            "setup": [{"label": "Voice digest", "value": fit["voice_sha256"]},
                      {"label": "Condition digest", "value": fit["best"]["condition_sha256"]},
                      {"label": "Measured route", "value": "Original Sophon Talker, E2 and HiFT to 24 kHz PCM"}],
            "sources": {name: {"label": name.title(), "path": path.relative_to(root).as_posix(), "sha256": pin}
                        for name, (path, pin) in files.items()},
            "metrics": [{"group": "Fitting waveform verification", "name": "Byte-identical neutral controls",
                         "detail": "Stock and zero-strength PCM across the whole fitting panel",
                         "candidate": {"value": neutral_matches, "denominator": len(plan["cases"])},
                         "gate": {"operator": "=", "target": 1, "display": "Every pair"}},
                        {"group": "Fitting waveform verification", "name": "Waveform and word decision",
                         "detail": "Effort ordering and error, CTC words and Whisper words",
                         "gate": {"operator": "=", "target": 1, "display": "All checks"}}],
            "audio": {"selection": "First registered fitting case per changed direction, at all three strengths. Original PCM level.",
                      "examples": examples},
            "method": ["Compare the fixed candidate and guarded baseline at each strength using the same text, seed and voice.",
                       "Verify each published WAV against the sealed capture digest and its exact replay."],
            "qualifications": [{"name": "Waveform and word measurements", "detail": "Fitting score and selection are pending."},
                               {"name": "Independent qualification", "detail": "The held optimizer recordings and development and reserve cohorts have separate gates."},
                               {"name": "Deployed evaluation", "detail": "Blind listening, provider comparison and physical validation remain open."}]}


def evidence_source(root, path, pin, label):
    return {"label": label, "path": path.relative_to(root).as_posix(), "sha256": pin}


def search_preview(run, root, plan_pin, render_pin, source_pin):
    files = {"plan": (run / "search.json", plan_pin),
             "render": (run / "render/summary.json", render_pin),
             "renderer": (run / "render/source.json", source_pin)}
    plan, rendered, renderer = (read_pinned(*files[key]) for key in files)
    if (plan.get("phase") is not None or plan["optimizer_validation_audio_opened"] is not False
            or renderer["search_sha256"] != plan_pin or renderer["panel_sha256"] != plan["panel_sha256"]
            or renderer["delivery_panel_sha256"] != plan["delivery_panel_sha256"]
            or renderer["audit_sha256"] != plan["inputs"]["audit"]["sha256"]
            or renderer["sample_rate_hz"] != 24_000 or renderer["independent_render_phase"] is not True):
        raise ValueError("The preview requires sealed original Talker fitting renders")
    captures = exact_captures(plan, rendered)
    examples, compared = [], {}
    for style in plan["styles"]:
        cases = sorted((case for case in plan["cases"] if case["style"] == style), key=lambda case: case["id"])
        arms = [arm for arm in plan["proposals"] if arm != BASELINE
                and any(case["arms"][arm] != case["arms"][BASELINE] for case in cases)]
        if not arms:
            continue
        compared[style] = arms
        case = cases[0]
        text = captures[case["stock"]][1]["tagged_text"]
        tracks = [track_take(run, root, captures, case["stock"], "Neutral", text)]
        for arm in (BASELINE, *arms):
            for grade, take in case["arms"][arm].items():
                tracks.append(track_take(run, root, captures, take, f"{arm} · {grade}%", text))
        examples.append({"id": style, "reference": text, "tracks": tracks})
    if not compared:
        raise ValueError("The preview requires a proposal that changes a fitting direction")
    report = {"schema": 1, "title": "Phosphor native voice fitting comparison",
              "date": datetime.now(timezone.utc).date().isoformat(),
              "scope": "Original Sophon Talker fitting speech with the pinned default clone.",
              "summary": f"Captured {len(captures)} original waveforms across {len(plan['cases'])} fitting pairs.",
              "arms": {"baseline": "Guarded baseline", "candidate": "Candidate"},
              "setup": [{"label": "Voice digest", "value": renderer["voice_sha256"]},
                        {"label": "Measured route", "value": "Original Talker, E2 and HiFT to 24 kHz PCM"}],
              "sources": {name: evidence_source(root, path, pin, name.title()) for name, (path, pin) in files.items()},
              "metrics": [{"group": "Original PCM", "name": "Exact neutral matches",
                           "detail": "Stock and zero-strength PCM on every fitting pair",
                           "candidate": {"value": exact_neutral_count(plan, captures), "denominator": len(plan["cases"])},
                           "gate": {"operator": "=", "target": 1, "display": "Every fitting pair"}},
                          {"group": "Fitting checks", "name": "Fitting admission", "detail": "Emitted effort and both word clocks",
                           "gate": {"operator": "=", "target": 1, "display": "All registered gates"}}],
              "audio": {"selection": "First registered example per changed direction at all three strengths. Original PCM level.",
                        "examples": examples},
              "method": ["Compare curves on identical text, waveform seeds and the pinned voice.",
                         "Apply both word clocks at every registered strength of each acoustically shortlisted arm."],
              "qualifications": [{"name": "Fitting", "detail": "Fitting evidence is pending."},
                                 {"name": "Qualification", "detail": "Held, provider and deployed-device evidence is tracked separately."}]}
    return report, compared


def add_search_scores(report, compared, run, root, plan_pin, render_pin, acoustic_pin, decision_pin, verdict_path):
    acoustic_path, decision_path = run / "acoustic.json", run / "fitting-decision.json"
    acoustic, decision = read_pinned(acoustic_path, acoustic_pin), read_pinned(decision_path, decision_pin)
    if (acoustic["search_sha256"] != plan_pin or acoustic["render_sha256"] != render_pin
            or decision["search_sha256"] != plan_pin or decision["acoustic_sha256"] != acoustic_pin):
        raise ValueError("The fitting scores must bind this exact waveform comparison")
    if amount := acoustic["candidate_clips_to_transcribe"]:
        for clock, relative in (("ctc", "ctc/summary.json"), ("whisper", "whisper.json")):
            path = run / relative
            pin = decision["word_receipts"][clock]
            if len(read_pinned(path, pin)["rows"]) != amount:
                raise ValueError(f"The sealed {clock} report must cover the full word panel")
            report["sources"][clock] = evidence_source(root, path, pin, f"Sealed {clock.upper()} word receipts")
    passed = bool(decision["updated_styles"])
    write_json(verdict_path, {"fitting_decision_sha256": decision_pin, "passed": passed})
    report["sources"].update(acoustic=evidence_source(root, acoustic_path, acoustic_pin, "Acoustic scores"),
                             decision=evidence_source(root, decision_path, decision_pin, "Sealed fitting decision"),
                             verdict=evidence_source(root, verdict_path, digest(verdict_path), "Derived fitting verdict"))
    report["registered_decision"] = {"source": "verdict", "pointer": "/passed", "gate_aggregation": "any_group"}
    neutral = report["metrics"][0]
    report["metrics"].clear()
    for style, arms in compared.items():
        for arm in arms:
            group = f"{style.capitalize()} · {arm}"
            report["metrics"].append(deepcopy(neutral) | {"group": group})
            for name, field, unit in (("Ordered effort steps", "ordered", ""), ("Unit-strength effort error", "unit_mae_db", "dB")):
                row = {"group": group, "name": name, "unit": unit, "detail": "Measured on original fitting PCM"}
                for side, label in (("baseline", BASELINE), ("candidate", arm)):
                    prefix = f"/by_style/{style}/{label}"
                    row[side] = {"value": {"source": "acoustic", "pointer": f"{prefix}/{field}"}}
                    if field == "ordered":
                        row[side]["denominator"] = {"source": "acoustic", "pointer": f"{prefix}/steps"}
                report["metrics"].append(row)
            shortlisted = arm in acoustic["shortlist"][style]
            report["metrics"].append({"group": group, "name": "Acoustic admission",
                                      "detail": "Improve ordered effort or unit effort error without worsening the other",
                                      "candidate": {"value": int(shortlisted)},
                                      "gate": {"operator": "=", "target": 1, "display": "Improvement required"}})
            if shortlisted:
                clocks = decision["lexical"][style][arm]["word_clocks"]
                if set(clocks) != {"ctc", "whisper"} or any(set(grades) != {"50", "100", "150"} for grades in clocks.values()):
                    raise ValueError("A shortlisted arm needs both completed word clocks at all strengths")
                for clock, grades in clocks.items():
                    for grade, cells in grades.items():
                        edits, words = cells["baseline_edits"], cells["words"]
                        prefix = f"/lexical/{style}/{arm}/word_clocks/{clock}/{grade}"
                        report["metrics"].append({
                            "group": group, "name": f"{clock.upper()} word edits at {grade}%",
                            "detail": "Matched words from the same registered fitting prompts",
                            "baseline": {"value": {"source": "decision", "pointer": f"{prefix}/baseline_edits"},
                                         "denominator": {"source": "decision", "pointer": f"{prefix}/words"}},
                            "candidate": {"value": {"source": "decision", "pointer": f"{prefix}/trial_edits"},
                                          "denominator": {"source": "decision", "pointer": f"{prefix}/words"}},
                            "gate": {"operator": "<=", "target": edits / words, "display": f"At most {edits} edits"},
                        })
    report["summary"] += (" A fitting direction advanced." if passed else " No fitting direction advanced.")
    report["qualifications"][0]["detail"] = (
        "Both word clocks scored every acoustically eligible arm." if acoustic["candidate_clips_to_transcribe"]
        else "No candidate met acoustic admission. Both word clocks were skipped.")


def add_scores(report, run, root, plan_pin, render_pin, acoustic_pin, decision_pin):
    acoustic_path, decision_path = run / "acoustic.json", run / "fitting-decision.json"
    acoustic = read_pinned(acoustic_path, acoustic_pin)
    decision = read_pinned(decision_path, decision_pin)
    if (acoustic["search_sha256"] != plan_pin or acoustic["render_sha256"] != render_pin
            or decision["search_sha256"] != plan_pin or decision["acoustic_sha256"] != acoustic_pin):
        raise ValueError("The fitting scores must bind this exact waveform comparison")
    report["sources"].update({name: {"label": label, "path": path.relative_to(root).as_posix(), "sha256": pin}
                              for name, label, path, pin in (
                                  ("acoustic", "Fitting waveform score", acoustic_path, acoustic_pin),
                                  ("decision", "Sealed fitting decision", decision_path, decision_pin))})
    report["metrics"].pop()
    for example in report["audio"]["examples"]:
        style = example["id"]
        for name, field, total, unit in (("Ordered effort steps", "ordered", "steps", ""),
                                         ("Unit-strength target error", "unit_mae_db", None, "dB")):
            row = {"group": style.capitalize(), "name": name, "unit": unit,
                   "detail": "Calibrated effort measured directly on original fitting PCM"}
            for arm, source in (("baseline", BASELINE), ("candidate", VALIDATION_CANDIDATE)):
                pointer = f"/by_style/{style}/{source}"
                row[arm] = {"value": {"source": "acoustic", "pointer": f"{pointer}/{field}"}}
                if total:
                    row[arm]["denominator"] = {"source": "acoustic", "pointer": f"{pointer}/{total}"}
            report["metrics"].append(row)
        report["metrics"].append({"group": style.capitalize(), "name": "Fitting waveform selection",
                                  "detail": "Fixed acoustic and word retention gates",
                                  "candidate": {"value": int(style in decision["updated_styles"])},
                                  "gate": {"operator": "=", "target": 1, "display": "Direction advances"}})
    for style, arms in decision["lexical"].items():
        for clock, strengths in arms.get(VALIDATION_CANDIDATE, {}).get("word_clocks", {}).items():
            for grade, cells in strengths.items():
                report["metrics"].append({"group": style.capitalize(), "name": f"{clock.upper()} word edits · {grade}%",
                                          "detail": "Matched fitting takes at the same strength",
                                          "baseline": {"value": cells["baseline_edits"], "denominator": cells["words"]},
                                          "candidate": {"value": cells["trial_edits"], "denominator": cells["words"]}})
    accepted = decision["updated_styles"]
    report["summary"] += f" Directions selected for held validation: {', '.join(accepted) if accepted else 'none'}."
    report["qualifications"][0]["detail"] = (
        "The two word clocks scored every acoustically shortlisted direction." if acoustic["candidate_clips_to_transcribe"]
        else "The acoustic screen admitted no direction to the two word clocks.")
    return report


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("run", "root", "manifest", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--fit", type=Path, help="Pinned batch fit summary for a two-arm whole-affect comparison")
    for name in ("plan-sha256", "render-sha256", "source-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--acoustic-sha256")
    parser.add_argument("--decision-sha256")
    args = parser.parse_args()
    if bool(args.acoustic_sha256) != bool(args.decision_sha256):
        parser.error("The scored edition requires both the acoustic and decision digests")
    if args.manifest.exists() or args.out.exists():
        raise FileExistsError("Use new report and manifest paths")
    if args.fit:
        result = preview(args.run, args.root, args.fit, args.plan_sha256, args.render_sha256, args.source_sha256)
    else:
        result, compared = search_preview(args.run, args.root, args.plan_sha256, args.render_sha256, args.source_sha256)
    if args.acoustic_sha256 and args.fit:
        add_scores(result, args.run, args.root, args.plan_sha256, args.render_sha256,
                   args.acoustic_sha256, args.decision_sha256)
    elif args.acoustic_sha256:
        verdict = args.manifest.with_suffix(".verdict.json")
        add_search_scores(result, compared, args.run, args.root, args.plan_sha256, args.render_sha256,
                          args.acoustic_sha256, args.decision_sha256, verdict)
    write_json(args.manifest, result)
    build(args.manifest, args.out, args.root)


if __name__ == "__main__":
    main()
