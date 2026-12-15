"""Present the original-level native packet timing comparison and its gates."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
from statistics import median

from audit_opening_breath import read_pinned, write_json
from build_report import build


LABELS = {"stock": "Original timing", "50": "Sadness timing · 50%", "100": "Sadness timing · 100%",
          "150": "Sadness timing · 150%", "matched-uniform": "Uniform timing · same duration as 100%"}
GATE_NAMES = {"ctc_lexical": "CTC word retention", "whisper_lexical": "Whisper word retention",
              "ctc_word_timing": "CTC word timing", "whisper_word_timing": "Whisper word timing",
              "ctc_pause_protection": "CTC pause protection", "whisper_pause_protection": "Whisper pause protection",
              "clone": "Default clone retention"}


def make_manifest(root, render_pin, score_pin):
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
    if scored:
        result["sources"]["scores"] = {"label": "Frozen word, cadence and clone checks", "path": "native-timing-score.json", "sha256": score_pin}
        result["registered_decision"] = {"source": "scores", "pointer": "/passed"}
    return result


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--render-sha256", required=True)
    parser.add_argument("--score-sha256")
    args = parser.parse_args()
    manifest = args.root / f"{args.out.name}-manifest.json"
    write_json(manifest, make_manifest(args.root, args.render_sha256, args.score_sha256))
    build(manifest, args.out, args.root)


if __name__ == "__main__":
    main()
