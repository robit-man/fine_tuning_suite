"""Present held optimizer audio and the four gates for one fixed voice condition."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path

from audit_opening_breath import read_pinned, write_json
from build_report import build
from native_effort_preview import evidence_source, exact_captures, exact_neutral_count, track_take
from search_native_effort import BASELINE, SELECTION, STRENGTHS, VALIDATION_CANDIDATE


def ref(source, pointer):
    return {"source": source, "pointer": pointer}


def preview(run, root, plan_pin, render_pin, source_pin):
    paths = {"plan": (run / "search.json", plan_pin), "render": (run / "render/summary.json", render_pin),
             "renderer": (run / "render/source.json", source_pin)}
    plan, rendered, source = (read_pinned(*path) for path in paths.values())
    if (plan.get("phase") != "optimizer-validation" or plan["selection"] != SELECTION
            or plan["strengths"] != list(STRENGTHS) or plan["proposals"] != [BASELINE, VALIDATION_CANDIDATE]
            or len(plan["cases"]) != plan["optimizer_validation_count"]
            or source["search_sha256"] != plan_pin or source["panel_sha256"] != plan["panel_sha256"]
            or source["delivery_panel_sha256"] != plan["delivery_panel_sha256"]
            or source["audit_sha256"] != plan["inputs"]["audit"]["sha256"]
            or source["independent_render_phase"] is not True or source["sample_rate_hz"] != 24_000):
        raise ValueError("The report requires the frozen held optimizer plan and exact original Talker rendering")
    changed = {case["style"] for case in plan["cases"]
               if case["arms"][BASELINE] != case["arms"][VALIDATION_CANDIDATE]}
    if not changed or changed != set(plan["changed_styles"]):
        raise ValueError("The held examples must retain the original changed directions")
    captures = exact_captures(plan, rendered)
    examples = []
    for style in plan["changed_styles"]:
        case = min((case for case in plan["cases"] if case["style"] == style), key=lambda item: item["id"])
        text = captures[case["stock"]][1]["tagged_text"]
        tracks = [track_take(run, root, captures, case["stock"], "Neutral", text)]
        for arm, label in ((BASELINE, "Guarded baseline"), (VALIDATION_CANDIDATE, "Fixed condition")):
            for grade in plan["strengths"]:
                take = case["arms"][arm][str(grade)]
                tracks.append(track_take(run, root, captures, take, f"{label} · {grade}%", text))
        examples.append({"id": style, "reference": text, "tracks": tracks})
    return {
        "schema": 1, "title": "Phosphor held optimizer validation", "date": datetime.now(timezone.utc).date().isoformat(),
        "scope": "Original Sophon Talker on reader- and script-disjoint held optimizer speech.",
        "summary": f"Compared a fixed fitting winner on {len(plan['cases'])} held pairs and {len(captures)} original waveforms.",
        "arms": {"baseline": "Guarded baseline", "candidate": "Fixed condition"},
        "setup": [{"label": "Pinned voice", "value": source["voice_sha256"]},
                  {"label": "Measured route", "value": "Original Talker, E2 and HiFT to 24 kHz PCM"}],
        "sources": {name: evidence_source(root, path, pin, name.title()) for name, (path, pin) in paths.items()},
        "metrics": [{"group": "Held optimizer validation", "name": "Exact neutral waveforms",
                     "detail": "Stock versus zero-strength PCM for every held pair",
                     "candidate": {"value": exact_neutral_count(plan, captures), "denominator": len(plan["cases"])},
                     "gate": {"operator": "=", "target": 1, "display": "Every held pair"}},
                    {"group": "Held optimizer validation", "name": "Fixed-condition qualification",
                     "detail": "Measured effort and both word clocks",
                     "gate": {"operator": "=", "target": 1, "display": "Every registered gate"}}],
        "audio": {"selection": "First registered held script per changed direction at all strengths. Original PCM level.",
                  "examples": examples},
        "method": ["Use the exact fitting-selected conditioning on the sealed held records.",
                   "Score both word clocks at every strength regardless of the held acoustic result."],
        "qualifications": [{"name": "Held optimizer validation", "detail": "The effort and word decision is pending."},
                           {"name": "Independent qualification", "detail": "Development, reserve, provider comparison and deployed voice validation have separate gates."}],
    }


def add_scores(report, run, root, plan_pin, render_pin, acoustic_pin, decision_pin):
    acoustic_path, decision_path = run / "acoustic.json", run / "validation-decision.json"
    acoustic, decision = read_pinned(acoustic_path, acoustic_pin), read_pinned(decision_path, decision_pin)
    changed = [example["id"] for example in report["audio"]["examples"]]
    if (acoustic["search_sha256"] != plan_pin or acoustic["render_sha256"] != render_pin
            or decision["search_sha256"] != plan_pin or decision["acoustic_sha256"] != acoustic_pin
            or decision["changed_styles"] != changed
            or set(decision["gates"]) != {"zero_pcm", "effort", "ctc_words", "whisper_words"}):
        raise ValueError("The four held scores do not bind the frozen candidate and waveforms")
    report["sources"].update(acoustic=evidence_source(root, acoustic_path, acoustic_pin, "Held waveform scores"),
                             decision=evidence_source(root, decision_path, decision_pin, "Sealed held decision"))
    for clock, relative in (("ctc", "ctc/summary.json"), ("whisper", "whisper.json")):
        pin = decision["word_receipts"][clock]
        path = run / relative
        if len(read_pinned(path, pin)["rows"]) != acoustic["candidate_clips_to_transcribe"]:
            raise ValueError(f"The sealed held {clock} word receipt must cover the complete panel")
        report["sources"][clock] = evidence_source(root, path, pin, f"Held {clock.upper()} word evidence")
    report["registered_decision"] = ref("decision", "/passed_optimizer_validation")
    report["metrics"].pop()
    for style in changed:
        group = style.capitalize()
        for name, field, unit in (("Ordered effort steps", "ordered", ""), ("Unit-strength effort error", "unit_mae_db", "dB")):
            row = {"group": group, "name": name, "unit": unit, "detail": "Measured on original held PCM"}
            for side, arm in (("baseline", BASELINE), ("candidate", VALIDATION_CANDIDATE)):
                prefix = f"/by_style/{style}/{arm}"
                row[side] = {"value": ref("acoustic", f"{prefix}/{field}")}
                if field == "ordered":
                    row[side]["denominator"] = ref("acoustic", f"{prefix}/steps")
            report["metrics"].append(row)
        report["metrics"].append({
            "group": group, "name": "Effort gate", "detail": "Improve ordering or unit target error while preserving the other",
            "candidate": {"value": int(VALIDATION_CANDIDATE in acoustic["shortlist"][style])},
            "gate": {"operator": "=", "target": 1, "display": "Improvement required"},
        })
        clocks = decision["lexical"][style][VALIDATION_CANDIDATE]["word_clocks"]
        if set(clocks) != {"ctc", "whisper"} or any(set(steps) != set(map(str, STRENGTHS)) for steps in clocks.values()):
            raise ValueError("Held word scores require both clocks at every registered strength")
        for clock, grades in clocks.items():
            for grade, cells in grades.items():
                edits, words = cells["baseline_edits"], cells["words"]
                prefix = f"/lexical/{style}/{VALIDATION_CANDIDATE}/word_clocks/{clock}/{grade}"
                report["metrics"].append({
                    "group": group, "name": f"{clock.upper()} word edits at {grade}%",
                    "detail": "Matched words on the same held speech",
                    "baseline": {"value": ref("decision", f"{prefix}/baseline_edits"), "denominator": ref("decision", f"{prefix}/words")},
                    "candidate": {"value": ref("decision", f"{prefix}/trial_edits"), "denominator": ref("decision", f"{prefix}/words")},
                    "gate": {"operator": "<=", "target": edits / words, "display": f"At most {edits} edits"},
                })
    outcome = "The fixed condition passed all four gates." if decision["passed_optimizer_validation"] else "The fixed condition missed the held gate."
    report["summary"] += f" {outcome}"
    report["qualifications"][0]["detail"] = outcome


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for key in ("run", "root", "manifest", "out"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    for key in ("plan", "render", "source"):
        parser.add_argument(f"--{key}-sha256", required=True)
    parser.add_argument("--acoustic-sha256")
    parser.add_argument("--decision-sha256")
    args = parser.parse_args()
    if bool(args.acoustic_sha256) != bool(args.decision_sha256):
        parser.error("The scored edition requires both the acoustic and decision digests")
    report = preview(args.run, args.root, args.plan_sha256, args.render_sha256, args.source_sha256)
    if args.acoustic_sha256:
        add_scores(report, args.run, args.root, args.plan_sha256, args.render_sha256, args.acoustic_sha256, args.decision_sha256)
    if args.out.exists():
        raise FileExistsError(args.out)
    write_json(args.manifest, report)
    build(args.manifest, args.out, args.root)
