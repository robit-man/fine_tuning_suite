"""Build the scored emitted-effort report after the original fitting workflow finishes."""

from argparse import ArgumentParser
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from build_report import build
from native_effort_preview import add_search_scores, evidence_source, search_preview
from prepare_expanded_esd_effort_targets import sealed
from score_native_effort_search import eligible
from search_native_effort import BASELINE


def add_duration_gates(report, plan, acoustic, compared):
    for style, arms in compared.items():
        shorts = acoustic["shortlist"][style]
        measurements = acoustic["by_style"][style]
        duration = acoustic["duration_misses"][style]
        qualified = [] if acoustic["zero_misses"] else [
            arm for arm in eligible(measurements, plan["selection"]) if not duration[arm]
        ]
        if shorts != qualified:
            raise ValueError("The shortlist must match the registered effort and duration gates")
        for arm in arms:
            report["metrics"].append({
                "group": f"{style.capitalize()} · {arm}", "name": "Duration envelope misses",
                "detail": "Matched case-strength pairs outside the human fitting duration allowance",
                "baseline": {"value": len(duration[BASELINE]), "denominator": measurements[BASELINE]["steps"]},
                "candidate": {"value": len(duration[arm]), "denominator": measurements[arm]["steps"]},
                "gate": {"operator": "=", "target": 0, "display": "Zero misses"},
            })
    for metric in report["metrics"]:
        if metric["name"] == "Acoustic admission":
            metric["detail"] = "Improve effort ordering or unit error, and stay inside the duration envelope"


def finished_report(root, out):
    run = root / "plan"
    render = run / "render"
    execution = sealed(root, "execution.sha256")
    render_pins = sealed(root, "render-evidence.sha256")
    plan_path, render_path, source_path = run / "search.json", render / "summary.json", render / "source.json"
    plan_pin, render_pin = execution[plan_path], render_pins[render_path]
    plan = read_pinned(plan_path, plan_pin)
    if plan.get("fitting_duration_guard") is not True:
        raise ValueError("The emitted fitting report requires the registered duration guard")
    report, compared = search_preview(run, root, plan_pin, render_pin, render_pins[source_path])
    report["title"] = "Phosphor emitted affect fitting results"
    acoustic_path, decision_path = run / "acoustic.json", run / "fitting-decision.json"
    pins = sealed(root, "fitting-evidence.sha256") if (root / "fitting-evidence.sha256").exists() else {}
    acoustic_pin = pins[acoustic_path] if pins else digest(acoustic_path)
    acoustic = read_pinned(acoustic_path, acoustic_pin)
    if (acoustic["search_sha256"] != plan_pin or acoustic["render_sha256"] != render_pin
            or acoustic["cases"] != len(plan["cases"]) or acoustic["recordings"] != len(plan["trials"])):
        raise ValueError("The fitting metrics do not cover the sealed original waveform panel")
    if pins:
        add_search_scores(report, compared, run, root, plan_pin, render_pin, acoustic_pin, pins[decision_path],
                          root / "emitted-fit-report-verdict.json")
    else:
        if acoustic["candidate_clips_to_transcribe"] != 0 or any(acoustic["shortlist"].values()):
            raise ValueError("Eligible fitting mixtures still require the sealed word decision")
        report["metrics"].pop()
        report["sources"]["acoustic"] = evidence_source(root, acoustic_path, acoustic_pin, "Fitting acoustic scores")
        report["summary"] += " The waveform gates admitted zero mixtures."
        report["qualifications"][0]["detail"] = "Zero mixtures reached the word clocks. The fresh optimizer audio remains sealed."
        report["metrics"].append({"group": "Fitting", "name": "Acoustically eligible mixtures",
                                  "detail": "Count after the exact-zero, effort and duration checks",
                                  "candidate": {"value": 0},
                                  "gate": {"operator": ">=", "target": 1, "display": "At least one"}})
        for style, arms in compared.items():
            for arm in arms:
                for name, field, unit in (("Ordered effort steps", "ordered", ""),
                                           ("Unit-strength effort error", "unit_mae_db", "dB")):
                    baseline, candidate = (acoustic["by_style"][style][label] for label in (BASELINE, arm))
                    row = {"group": f"{style.capitalize()} · {arm}", "name": name, "unit": unit,
                           "detail": "Measured on original fitting PCM"}
                    for side, result in (("baseline", baseline), ("candidate", candidate)):
                        row[side] = {"value": result[field]}
                        if field == "ordered":
                            row[side]["denominator"] = result["steps"]
                    report["metrics"].append(row)
    add_duration_gates(report, plan, acoustic, compared)
    manifest = root / "emitted-fit-report-manifest.json"
    write_json(manifest, report)
    build(manifest, out, root)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    finished_report(args.root, args.out)
