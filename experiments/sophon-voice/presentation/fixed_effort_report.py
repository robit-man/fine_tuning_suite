"""Present paired original-level decoder audio and the frozen waveform gates."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from build_report import build
from native_effort_preview import exact_captures
from score_native_effort_search import BASELINE


CANDIDATE = "fixed-frame"


def report(root, plan_pin, render_pin, fit_path, acoustic_pin=None, decision_pin=None):
    run = root / "waveforms"
    plan_path, render_path, acoustic_path, decision_path = (run / path for path in
        ("search.json", "render/summary.json", "acoustic.json", "fitting-decision.json"))
    plan = read_pinned(plan_path, plan_pin)
    fit = read_pinned(fit_path, plan["decoder_fit_sha256"])
    captures = exact_captures(plan, read_pinned(render_path, render_pin))
    styles = plan["styles"]
    if (plan["proposals"] != [BASELINE, CANDIDATE] or styles != fit["selected_styles"]
            or plan["optimizer_validation_audio_opened"] is not False):
        raise ValueError("The decoder report requires the original fitting-only render")
    evidence = {"plan": (plan_path, plan_pin), "render": (render_path, render_pin), "fit": (fit_path, plan["decoder_fit_sha256"])}
    acoustic, decision = None, None
    if acoustic_pin:
        acoustic = read_pinned(acoustic_path, acoustic_pin)
        if acoustic["search_sha256"] != plan_pin or acoustic["render_sha256"] != render_pin:
            raise ValueError("Acoustic scoring used another render")
        evidence["acoustic"] = (acoustic_path, acoustic_pin)
    if decision_pin:
        decision = read_pinned(decision_path, decision_pin)
        if not acoustic or decision["search_sha256"] != plan_pin or decision["acoustic_sha256"] != acoustic_pin:
            raise ValueError("The fitting decision must bind the original waveform score")
        evidence["decision"] = (decision_path, decision_pin)
    metrics, examples = [], []

    def metric(style, label, detail, candidate, *, baseline=None, total=None, unit="", gate=None):
        row = {"group": style.capitalize(), "name": label, "detail": detail, "unit": unit}
        for key, value in (("baseline", baseline), ("candidate", candidate)):
            if value is not None:
                row[key] = {"value": value} if total is None else {"value": value, "denominator": total}
        if gate is not None:
            row["gate"] = {"operator": "=", "target": 1, "display": gate}
        metrics.append(row)

    def track(take, label):
        number, _ = captures[take]
        return {"label": label, "path": f"waveforms/render/{take}.wav",
                "sha256": {"source": "render", "pointer": f"/rows/{number}/waveform_sha256"}}

    for style in styles:
        cases = sorted((row for row in plan["cases"] if row["style"] == style), key=lambda row: row["id"])
        zero = 0
        fixed = 0
        for row in cases:
            original = captures[row["stock"]][1]
            zero += original["waveform_sha256"] == captures[row["zero"]][1]["waveform_sha256"]
            for key in row["arms"][CANDIDATE].values():
                control = captures[key][1]
                fixed += control["fixed_stock"] == row["stock"] and original["replay_samples"] == control["replay_samples"]
        metric(style, "Exact zero PCM", "All neutral comparisons", zero, total=len(cases), gate="Every pair")
        metric(style, "Fixed PCM length", "All candidate strengths compared with the same neutral take", fixed,
               total=len(cases) * len(plan["strengths"]), gate="Every candidate")
        if acoustic:
            base, candidate = (acoustic["by_style"][style][key] for key in plan["proposals"])
            metric(style, "Ordered effort steps", "Direction of emitted effort across adjacent strengths", candidate["ordered"],
                   baseline=base["ordered"], total=candidate["steps"])
            metric(style, "Unit-strength effort error", "Mean absolute calibrated waveform error against paired humans",
                   candidate["unit_mae_db"], baseline=base["unit_mae_db"], unit="dB")
            admitted = int(CANDIDATE in acoustic["shortlist"][style])
        else:
            admitted = None
        metric(style, "Acoustic admission", "Effort magnitudes and ordering must meet the frozen baseline guards",
               admitted, gate="Pass")
        if admitted == 0:
            word = 0
            detail = "The acoustic screen kept this direction outside word qualification"
        else:
            word = None if decision is None else int(style in decision["updated_styles"])
            detail = "Both frozen word clocks must preserve words at every measured strength"
        metric(style, "Word qualification", detail, word, gate="Pass")
        case = cases[0]
        tracks = [track(case["stock"], "Neutral")]
        for strength in plan["strengths"]:
            for arm, label in ((BASELINE, "Guarded baseline"), (CANDIDATE, "Fixed-frame decoder")):
                tracks.append(track(case["arms"][arm][str(strength)], f"{label} · {strength}%"))
        examples.append({"id": style, "reference": captures[case["stock"]][1]["tagged_text"], "tracks": tracks})

    withheld = [style for style in plan["all_registered_styles"] if style not in styles]
    result = {"schema": 1, "title": "Phosphor fixed-frame affect experiment", "date": datetime.now(timezone.utc).date().isoformat(),
              "scope": "Original Talker, E2 and HiFT on fitting scripts with the pinned default clone.",
              "summary": f"Recorded {len(plan['cases'])} fitting pairs across {len(styles)} directions with exact replay.",
              "arms": {"baseline": "Guarded Talker", "candidate": "Fixed-frame decoder"},
              "setup": [{"label": "Conditioning voice SHA-256", "value": plan["voice_sha256"]},
                        {"label": "Controls measured", "value": ", ".join(styles)},
                        {"label": "Directions outside replay", "value": ", ".join(withheld) or "All registered directions measured"}],
              "sources": {key: {"label": key.capitalize(), "path": path.relative_to(root).as_posix(), "sha256": pin}
                          for key, (path, pin) in evidence.items()},
              "metrics": metrics,
              "audio": {"selection": "First registered case per measured direction. Every strength plays at its original PCM level.",
                        "examples": examples},
              "method": ["Candidate strengths modify native decoder spectra and retain the original neutral Talker frames.",
                         "The guarded comparison uses archived original Talker replays of the identical scripts and paired seeds."],
              "qualifications": [{"name": "Independent qualification", "detail": "Held optimizer recordings and physical deployment are separate gates."}]}
    if decision:
        status_path = root / "fixed-effort-report-verdict.json"
        write_json(status_path, {"decision_sha256": decision_pin, "eligible": bool(decision["updated_styles"])})
        result["sources"]["verdict"] = {"label": "Fitting verdict", "path": status_path.name, "sha256": digest(status_path)}
        result["registered_decision"] = {"source": "verdict", "pointer": "/eligible", "gate_aggregation": "any_group"}
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=lambda arg: Path(arg).resolve())
    parser.add_argument("--out", required=True, type=Path)
    for key in ("search", "render"):
        parser.add_argument(f"--{key}-sha256", required=True)
    for key in ("acoustic", "decision"):
        parser.add_argument(f"--{key}-sha256")
    args = parser.parse_args()
    manifest = args.root / f"{args.out.name}-manifest.json"
    write_json(manifest, report(args.root, args.search_sha256, args.render_sha256, args.root / "fit/fit.json",
                               args.acoustic_sha256, args.decision_sha256))
    build(manifest, args.out, args.root)


if __name__ == "__main__":
    main()
