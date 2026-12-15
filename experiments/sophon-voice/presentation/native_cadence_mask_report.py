"""Present the original-level native packet timing comparison and its gates."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from audit_opening_breath import read_pinned, write_json
from build_report import build
from training_suite.evals.transcription import word_error_counts


LABELS = {"stock": "Original timing", "50": "Sadness timing · 50%", "100": "Sadness timing · 100%",
          "150": "Sadness timing · 150%", "matched-uniform": "Uniform timing · same duration as 100%"}
GATE_NAMES = {"ctc_lexical": "CTC word retention", "whisper_lexical": "Whisper word retention",
              "ctc_word_timing": "CTC word timing", "whisper_word_timing": "Whisper word timing",
              "ctc_pause_protection": "CTC pause protection", "whisper_pause_protection": "Whisper pause protection",
              "clone": "Default clone retention"}


def parakeet_edits(replay, receipt):
    registered = {f"{row['id']}-{arm}": (row, arm) for row in replay["rows"] for arm in LABELS}
    decoded = {row["parent"]: row for row in receipt["rows"]}
    if receipt["engine"] != "parakeet" or decoded.keys() != registered.keys() or len(decoded) != len(receipt["rows"]):
        raise ValueError("The diagnostic must cover every registered native timing recording exactly once")
    totals = {arm: {"errors": 0, "words": 0} for arm in LABELS}
    for key, (case, arm) in registered.items():
        take = decoded[key]
        if take["sha256"] != case["arms"][arm]["sha256"]:
            raise ValueError("The diagnostic decoded a different native waveform")
        edits, denominator = word_error_counts(case["text"], take["transcript"])
        totals[arm]["errors"] += edits
        totals[arm]["words"] += denominator
    return totals


def word_metrics(label, results, *, diagnostic=False):
    role = "Diagnostic only" if diagnostic else "Original registered word clock"
    for arm in LABELS:
        row = results[arm]
        yield {"group": "Word edits", "name": f"{label} · {LABELS[arm]}", "detail": role,
               "candidate": {"value": row["errors"], "denominator": row["words"]}}


def make_manifest(root, render_pin, score_pin, diagnostic_path=None, diagnostic_pin=None):
    render_path = root / "render/summary.json"
    replay = read_pinned(render_path, render_pin)
    scored = read_pinned(root / "native-timing-score.json", score_pin) if score_pin else None
    if scored and scored["render_sha256"] != render_pin:
        raise ValueError("The timing score belongs to different native audio")
    rows = replay["rows"]
    if len(rows) != replay["cases"] or not rows:
        raise ValueError("The native timing report needs the complete comparison")
    unchanged = sum(row["arms"]["stock"]["sha256"] == row["arms"]["zero"]["sha256"] for row in rows)
    sizes = [median(row["arms"][arm]["samples"] / row["arms"]["stock"]["samples"] for row in rows)
             for arm in ("50", "100", "150")]
    comparisons = sum(row["arms"]["100"]["samples"] == row["arms"]["matched-uniform"]["samples"] for row in rows)
    metrics = [{"group": "Native PCM", "name": label, "detail": detail, "candidate": {"value": value, "denominator": len(rows)},
                "gate": {"operator": "=", "target": 1, "display": "Every pair"}}
               for label, detail, value in (("Exact zero strength", "Byte-identical original PCM", unchanged),
                                            ("Duration-matched control", "Equal output sample count at unit strength", comparisons))]
    for name, title in GATE_NAMES.items():
        metrics.append({"group": "Independent scores", "name": title, "detail": "Frozen fitting acceptance gate",
                        **({"candidate": {"value": int(scored["gates"][name])}} if scored else {}),
                        "gate": {"operator": "=", "target": 1, "display": "Pass"}})
    examples = []
    selected = set()
    for index, row in enumerate(rows):
        if row["actor"] in selected:
            continue
        selected.add(row["actor"])
        examples.append({"id": row["id"], "reference": row["text"],
                         "tracks": [{"label": label, "path": f"render/{row['arms'][arm]['file']}",
                                     "sha256": {"source": "native", "pointer": f"/rows/{index}/arms/{arm}/sha256"}}
                                    for arm, label in LABELS.items()]})
    result = {"schema": 1, "title": "Phosphor native sadness timing", "date": datetime.now(timezone.utc).date().isoformat(),
              "scope": "Original Talker packet replay with the pinned default clone and fitting texts.",
              "summary": f"Rendered {len(rows)} pairs to test the learned spoken-word duration target.",
              "arms": {"baseline": "Original timing", "candidate": "Native sadness timing"},
              "setup": [{"label": "Median whole-clip extension at 50%, 100%, 150%", "value": ", ".join(f"{n - 1.:.1%}" for n in sizes)},
                        {"label": "Voice SHA-256", "value": replay["voice_sha256"]}],
              "sources": {"native": {"label": "Original packet replay", "path": "render/summary.json", "sha256": render_pin}},
              "metrics": metrics,
              "audio": {"selection": "First registered fitting case per reader. The uniform control has the same number of samples as the 100% timing take.",
                        "examples": examples},
              "method": ["The causal timing mask expands the original decoder mel clock at predicted speech frames.",
                         "The original HiFT synthesizes the stretched mel packets and keeps its overlapping output schedule."],
              "qualifications": [{"name": "Independent listener and device qualification",
                                   "detail": "The examples represent fitting replay. Deployment and independent listening require separate evidence."}]}
    if "stationary_fit_sha256" in replay:
        result["title"] = "Phosphor sadness timing with fitted word-boundary protection"
        result["scope"] = "Offline timing changes to original Talker audio with the pinned default clone and fitting texts."
        result["arms"]["candidate"] = "Retimed steady speech"
        result["sources"]["native"]["label"] = "Original PCM and verified timing edit map"
        result["setup"].append({"label": "Word-boundary fit SHA-256", "value": replay["stationary_fit_sha256"]})
        result["method"] = ["The fitted acoustic controller protects word boundaries and expands steady parts of speech.",
                            "The waveform outside each edited region retains its original samples. The uniform comparison uses the achieved 100% length."]
        for grade in ("50", "100", "150"):
            arms = [row["arms"][grade] for row in rows]
            metrics.append({"group": "Achieved duration", "name": f"Reached the requested duration at {grade}%",
                            "detail": "The original target length stays fixed when an edit runs out of eligible speech.",
                            "candidate": {"value": sum(arm["missing_extra_samples"] == 0 for arm in arms), "denominator": len(rows)}})
    elif "transition_fit_sha256" in replay:
        result["title"] = "Phosphor native sadness timing with voicing transition protection"
        result["method"].append("At predicted voicing transitions, the renderer selects the nearest original mel frame. The graded and matched-uniform arms use the same transition protection.")
        result["setup"].append({"label": "Voicing transition fit SHA-256", "value": replay["transition_fit_sha256"]})
    if scored:
        result["sources"]["scores"] = {"label": "Frozen word, cadence and clone checks", "path": "native-timing-score.json", "sha256": score_pin}
        result["registered_decision"] = {"source": "scores", "pointer": "/passed"}
        for clock, label in (("ctc", "CTC"), ("whisper", "Whisper")):
            metrics.extend(word_metrics(label, scored["lexical"][clock]))
    if diagnostic_path:
        relative = diagnostic_path.resolve().relative_to(root.resolve())
        diagnostic = read_pinned(diagnostic_path, diagnostic_pin)
        metrics.extend(word_metrics("Parakeet", parakeet_edits(replay, diagnostic), diagnostic=True))
        result["sources"]["parakeet"] = {"label": "Independent Parakeet diagnostic", "path": str(relative), "sha256": diagnostic_pin}
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--render-sha256", required=True)
    parser.add_argument("--score-sha256")
    parser.add_argument("--diagnostic", type=Path)
    parser.add_argument("--diagnostic-sha256")
    args = parser.parse_args()
    if bool(args.diagnostic) != bool(args.diagnostic_sha256) or (args.diagnostic and not args.score_sha256):
        parser.error("A diagnostic needs its own digest and a sealed registered score")
    manifest = args.root / f"{args.out.name}-manifest.json"
    write_json(manifest, make_manifest(args.root, args.render_sha256, args.score_sha256, args.diagnostic, args.diagnostic_sha256))
    build(manifest, args.out, args.root)


if __name__ == "__main__":
    main()
