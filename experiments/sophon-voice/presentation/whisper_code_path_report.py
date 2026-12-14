"""Build the listening manifest for the matched E2 input and output comparison."""

import argparse
from datetime import date
from hashlib import sha256
import json
from pathlib import Path
import shutil


ARMS = {
    "stock": "Original whispered code-only reconstruction",
    "conditioning_half": "Half-strength interpolation before E2",
    "conditioning_full": "Full-strength interpolation before E2",
    "mel_half": "Half-strength interpolation after E2",
    "mel_full": "Full-strength interpolation after E2",
}


def measured(pointer, denominator):
    return {
        "value": {"source": "score", "pointer": pointer},
        "denominator": {"source": "score", "pointer": denominator},
    }


def metrics(total):
    result = []
    for arm, label in ARMS.items():
        if arm == "stock":
            continue
        for clock, clock_label in (("ctc", "CTC"), ("whisper", "Whisper ASR")):
            source_edits = total["source_edits"][clock]
            result.append({
                "name": f"{clock_label} word edits", "group": label,
                "detail": f"The original human source recorded {source_edits} word edits.",
                "baseline": measured(f"/total/arms/stock/edits/{clock}", "/total/words"),
                "candidate": measured(f"/total/arms/{arm}/edits/{clock}", "/total/words"),
                "gate": {"operator": "<=", "target": source_edits / total["words"] + .015,
                         "display": "Human source plus at most 1.5 percentage points"},
            })
        result.append({
            "name": "Reduced voiced fraction", "group": label,
            "detail": "The whisper test arm must have lower voiced fraction than its paired native neutral.",
            "baseline": measured("/total/arms/stock/ordered", "/total/pairs"),
            "candidate": measured(f"/total/arms/{arm}/ordered", "/total/pairs"),
            "gate": {"operator": ">=", "target": .75, "display": "At least 75% ordered"},
        })
    return result


def examples(work, catalog):
    selected = json.loads((work / "listening-selection.json").read_text())
    rows = {row["id"]: row for row in catalog["rows"]}
    target = work / "report-audio"
    target.mkdir(mode=0o700, exist_ok=True)
    for key in selected:
        row = rows[key]
        tracks = []
        for name, label in ARMS.items():
            proof = row["labels"][name]
            path = Path(proof["path"])
            checksum = sha256(path.read_bytes()).hexdigest()
            if checksum != proof["sha256"]:
                raise ValueError(f"Original PCM changed for {key}/{name}")
            if not path.is_relative_to(work):
                copy = target / f"{key}-{name}.wav"
                shutil.copyfile(path, copy)
                path = copy
            tracks.append({"label": label, "path": str(path.relative_to(work)), "sha256": checksum})
        yield {"id": key, "reference": row["human"]["text"], "tracks": tracks}


def build(work):
    score_path = work / "restoration-audio-decision.json"
    data = score_path.read_bytes()
    score = json.loads(data)
    catalog = json.loads((work / "score-catalog.json").read_text())
    total = score["total"]
    if total["pairs"] != len(catalog["rows"]) or set(total["arms"]) != set(ARMS):
        raise ValueError("The listening manifest requires all registered arms for the full panel")
    decision = work / "reference-gates.json"
    score_sha = sha256(data).hexdigest()
    passes = [name for name, metric in total["arms"].items()
              if name != "stock" and metric["word_gate"] and metric["phonation_gate"]]
    decision.write_text(json.dumps({"score_sha256": score_sha, "passes": passes,
                                    "any_passed": bool(passes)}, indent=2) + "\n")
    report = {
        "schema": 1, "date": date.today().isoformat(), "title": "Phosphor whisper decoder path comparison",
        "scope": "Matched-source reconstruction before and after the original E2 decoder.",
        "summary": f"Both word clocks and voicing comparisons covered {total['pairs']} matched fitting scripts.",
        "arms": {"baseline": "Original whispered code-only reconstruction",
                 "candidate": "Neutral guidance at the E2 input or output"},
        "setup": [{"label": "Synthesis", "value": "Frozen E2 and HiFT with the original conditioning voice and seeds"},
                  {"label": "Waveforms", "value": "Original 24 kHz mono PCM at unity gain"}],
        "method": ["Matching word midpoints and utterance endpoints map the paired neutral speech to the whisper clock.",
                   "Both decoder locations receive the same warped neutral source at strengths 0.5 and 1.0.",
                   f"Both recognizers scored {score['new_per_word_clock']} new waveforms and reused "
                   f"{score['reused_per_word_clock']} exact waveform and transcript matches."],
        "qualifications": [{"name": "Measured path", "detail": "The four diagnostic arms use paired recordings of the "
                             "same source text. Prompted independent speech and live qualification require separate evidence."}],
        "sources": {"score": {"path": score_path.name, "sha256": score_sha, "label": "Waveform and word comparisons"},
                    "decision": {"path": decision.name, "sha256": sha256(decision.read_bytes()).hexdigest(),
                                 "label": "Registered matched-source thresholds"}},
        "registered_decision": {"source": "decision", "pointer": "/any_passed", "gate_aggregation": "any_group"},
        "metrics": metrics(total),
        "audio": {"selection": "One frozen recording per fitting reader. Every example includes all five controls and arms.",
                  "examples": list(examples(work, catalog))},
    }
    (work / "report-manifest.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    build(parser.parse_args().receipt)
