"""Build a full, original-level comparison of the native completion controller."""

import json
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

from build_report import build

GATES = {
    "reproduce_originals": "Original speech reproduction",
    "zero_identity": "Zero strength matches originals",
    "terminal_identity": "Intentional closing sounds unchanged",
    "ctc_retention": "CTC total word retention",
    "whisper_retention": "Whisper total word retention",
    "changed_take_retention": "No individual reading regression",
    "observed_tail_reduction": "At least one shorter active tail",
    "no_lost_endpoints": "No lost first or last word timing support",
    "no_long_unmarked_tails": "No prolonged unmarked endings",
    "no_new_activity": "No substantial new activity",
    "no_unmarked_stalls": "No prolonged unmarked token holds",
}


def prepare(root, date, hardware, expected):
    sources = {}

    def source(key, name, title):
        data = (root / name).read_bytes()
        sources[key] = {"label": title, "path": name, "sha256": sha256(data).hexdigest()}
        return json.loads(data)

    decision = source("decision", "score/endings.json", "Paired activity and token holds")
    score = source("score", "score/qualification.json", "Both word clocks and paired audio")
    plan = source("plan", "decision-plan.json", "Predeclared diagnostic checks")
    fit = source("fit", "fit.json", "Human endpoint fit and timing checks")
    panel = source("panel", "held-panel.json", "Original scripts and directions")
    if (
        sources["decision"]["sha256"] != expected
        or decision["score_sha256"] != sources["score"]["sha256"]
        or decision["plan_sha256"] != sources["plan"]["sha256"]
        or plan["fit_sha256"] != sources["fit"]["sha256"]
        or plan["panel_sha256"] != sources["panel"]["sha256"]
        or set(GATES) != set(decision["gates"])
        or set(plan["gates"]) != set(GATES)
        or decision["pass_count"] != sum(decision["gates"].values())
        or decision["gate_count"] != len(GATES)
        or decision["passes"] != all(decision["gates"].values())
        or not fit["qualifies_for_native_replay"]
    ):
        raise ValueError("Mismatched qualification or registration")
    clips = []
    for case, trace, (name, _, text) in zip(score["cases"], decision["rows"], panel, strict=True):
        if name != case["id"] or name != trace["id"]:
            raise ValueError("Different paired audio order")
        tracks = []
        for arm, label in [("stock", "Original Talker"), ("candidate", "Learned completion")]:
            item = case["arms"][arm]
            if Path(item["file"]).parent != Path("audio"):
                raise ValueError("Expected original audio under the score directory")
            tracks.append(
                {
                    "label": label,
                    "sha256": item["sha256"],
                    "path": "score/" + item["file"],
                    "transcript": "CTC · "
                    + item["clocks"]["ctc"]["transcript"]
                    + " / Whisper · "
                    + item["clocks"]["whisper"]["transcript"],
                    "transcript_source": "Automatic transcripts",
                }
            )
        changed = name in score["changed"]
        length = " → ".join(f"{trace[arm]['duration']:.2f} s" for arm in ("stock", "candidate"))
        clips.append(
            {
                "id": name,
                "reference": text,
                "tracks": tracks,
                "direction": ("Changed" if changed else "Unchanged") + " · " + length,
            }
        )
    clips.sort(key=lambda r: r["id"] not in score["changed"])

    def ptr(path):
        key, field = path.split("/", 1)
        return {"source": key, "pointer": "/" + field}

    def measurement(field, denom=None):
        row = {"value": ptr(field)}
        if denom:
            row["denominator"] = ptr(denom)
        return row

    metrics = [
        {
            "group": "Decision",
            "name": "Checks passed",
            "detail": "All registered checks must pass.",
            "candidate": measurement("decision/pass_count", "decision/gate_count"),
            "gate": {"operator": "=", "target": 1, "display": "Every check"},
        },
    ]
    for key, title in (("zero_identity", "Exact zero strength"), ("terminal_identity", "Unchanged final cues")):
        metrics.append(
            {
                "group": "Identity",
                "name": title,
                "detail": "Exact original PCM.",
                "candidate": measurement(f"score/{key}/0", f"score/{key}/1"),
            }
        )
    for clock in ("ctc", "whisper"):
        metrics.append(
            {
                "group": "Pronunciation",
                "name": clock.upper() + " word edits",
                "detail": "Substitutions, deletions and insertions on all scripts.",
                **{
                    label: measurement(f"score/lexical/{arm}/{clock}/edits", f"score/lexical/{arm}/{clock}/words")
                    for arm, label in [("stock", "baseline"), ("candidate", "candidate")]
                },
            }
        )
    for name, title, denom in [
        ("measurable", "Supported endpoints", "plain"),
        ("paired_active_s", "Active seconds across paired endings", None),
        ("long_count", "Prolonged endings", "measurable"),
        ("stalls_count", "Extended cursor holds", "plain"),
    ]:
        metrics.append(
            {
                "group": "Unmarked endings",
                "name": title,
                "detail": "Explicit closing cues are measured separately.",
                **{
                    label: measurement(
                        f"decision/{arm}/{name}",
                        f"decision/{arm}/measurable"
                        if denom == "measurable"
                        else ("decision/plain" if denom else None),
                    )
                    for arm, label in [("stock", "baseline"), ("candidate", "candidate")]
                },
            }
        )
    failed = [GATES[key] for key in GATES if not decision["gates"][key]]
    objective = {"binary": "Binary readiness", "remaining_time": "Signed duration"}[
        fit["model"].get("objective", "binary")
    ]
    calibration = []
    if "decoder_guard" in fit:
        objective += " with a decoder margin"
        margin = fit["decoder_guard"]["margin_s"]
        calibration.append(
            f"Measure when a timing change first affects training audio. Require the later of the human "
            f"deadline and {margin:.3f} s beyond the last word when fitting the speech and punctuation thresholds."
        )
    if fit.get("activity_cost", {}).get("kind") == "terminal_activity_margin_v1":
        objective += " and a first safe step penalty"
        calibration.append(
            "Penalize early steps and missing the first safe step. Give extra weight to training "
            "pairs where the Talker stays active longer than the recorded speaker after their last words."
        )
    if "comparison" in fit:
        objective += " with separate punctuation calibration"
        calibration.append(
            "Use training speakers to set separate thresholds for punctuation and spoken tokens. "
            "Select by delay across held speakers within training before checking the validation recordings."
        )
    return {
        "schema": 1,
        "date": date,
        "title": f"Phosphor · Speech endings · {objective}",
        "scope": "Isolated native Talker, pinned default voice and complete input through scheduled 24 kHz mono PCM16.",
        "summary": f"{len(score['changed'])} of {len(panel)} recordings changed. {decision['paired']} of {decision['plain']} unmarked endings had timing support on both arms.",
        "arms": {"baseline": "Original Talker", "candidate": "Learned completion"},
        "sources": sources,
        "metrics": metrics,
        "registered_decision": ptr("decision/passes"),
        "setup": [
            {"label": "Hardware", "value": hardware},
            {
                "label": "Training",
                "value": f"{fit['train']['cases']} training and {fit['validation']['cases']} validation pairs",
            },
            {"label": "Diagnostic checks missed", "value": " · ".join(failed) if failed else "None"},
        ],
        "audio": {
            "selection": "All registered scripts, changed pairs first. Each pair preserves original PCM levels and includes the entire ending.",
            "examples": clips,
        },
        "method": [
            *calibration,
            "Compare stock, zero and full strength on identical prompts. Listen past the final word for flutter or extra syllables.",
            "Require timing support for both the first and last word. After a 250 ms guard beyond both final-word clocks, count 20 ms frames within 25 dB of speech power. Unsupported endpoints stay ungraded.",
            f"Flag more than {plan['max_unmarked_activity_s']} seconds of unmarked activity, increases of at least {plan['max_added_activity_s']} seconds or a hold of {plan['stall_frames']} emitted frames.",
        ],
        "qualifications": [
            {
                "name": "Scope",
                "detail": "These diagnostic scripts have been opened before. Fresh speaker and script checks, independent listening and live duplex remain separate.",
            }
        ],
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    for name in ("date", "hardware", "decision-sha256"):
        parser.add_argument("--" + name, required=True)
    args = parser.parse_args()
    spec = prepare(args.root, args.date, args.hardware, args.decision_sha256)
    path = args.root / "manifest.json"
    with path.open("x") as f:
        json.dump(spec, f, indent=2, ensure_ascii=False)
    build(path, args.root / "report", args.root)
