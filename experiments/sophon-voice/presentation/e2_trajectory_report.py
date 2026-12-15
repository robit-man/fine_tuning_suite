"""Build a complete local listening comparison for the paired E2 trajectory experiment."""

import json
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

from build_report import build

LABELS = {
    "stock": "Original E2",
    "spectral": "Spectral fit",
    "waveform": "Waveform refinement",
    "whole": "Offline reference",
}


def prepare(root, date, hardware):
    sources = {}

    def source(key, file, label):
        raw = (root / file).read_bytes()
        sources[key] = {"label": label, "path": file, "sha256": sha256(raw).hexdigest()}
        return json.loads(raw)

    renders = source("render", "fit-out/renders.json", "Development waveforms and clocks")
    scan = source("scan", "fit-out/two-sided.json", "Waveform and phase measurements")
    words = source("words", "trajectory-score/trajectory-score.json", "Word and pitch scores")
    fit = source("fit", "student/fit.json", "Initial trajectory fit")
    refine = source("refine", "fit-out/fit.json", "Frozen HiFT refinement")
    if (
        renders["fit_sha256"] != sources["refine"]["sha256"]
        or not renders["initializer_sha256"] == refine["initializer_sha256"] == sources["fit"]["sha256"]
        or not scan["source_sha256"] == words["source_sha256"] == sources["render"]["sha256"]
    ):
        raise ValueError("Unmatched E2 fit, PCM or scoring receipts")
    prior_info = []
    if refine.get("median_teacher") != fit.get("median_teacher"):
        raise ValueError("Mismatched acoustic supervision")
    if fit.get("median_teacher"):
        prior_info.append(
            {
                "label": "Acoustic supervision",
                "value": "Median log mel across two level-adjusted streaming schedules and a whole-utterance solve. The offline audio is the original whole solve.",
            }
        )
    if refine.get("attack_prior_sha256"):
        prior = source("prior", "prior.json", "Synthetic training onset statistics")
        if (
            sources["prior"]["sha256"] != refine["attack_prior_sha256"]
            or prior["panel_sha256"] != fit["panel_sha256"]
        ):
            raise ValueError("Unmatched synthetic attack calibration")
        prior_info.append(
            {
                "label": "Synthetic training reference",
                "value": f"{prior['targets_used']} word starts from {prior['takes_used']} training clips, {len(prior['by_voice'])} voices. Delivery labels await review.",
            }
        )
    if refine.get("content_plan_sha256"):
        plan = source("content", "content-plan.json", "Frozen speech-content training plan")
        check = source("check", "verified.json", "Independent encoder frontend verification")
        if (
            refine["content_plan_sha256"] != sources["content"]["sha256"]
            or refine["verified_sha256"] != sources["check"]["sha256"]
            or check["plan_sha256"] != refine["content_plan_sha256"]
            or plan["panel_sha256"] != fit["panel_sha256"]
            or plan["initializer_sha256"] != sources["fit"]["sha256"]
            or plan["attack_prior_sha256"] != refine["attack_prior_sha256"]
            or len(refine["content_distances"]) != refine["epochs"] * refine["train_pairs"]
        ):
            raise ValueError("Mismatched speech-content evidence")
        prior_info.append(
            {
                "label": "Spoken content",
                "value": f"Frozen {plan['model']} layers {', '.join(map(str, plan['layers']))} guided training. CTC and Whisper were reserved for evaluation.",
            }
        )
    examples = []
    pairs = set()
    regressions = {name: {"ctc": [], "whisper": []} for name in LABELS}
    for row, scored in zip(renders["rows"], words["cases"], strict=True):
        key = row["id"], row["width"]
        if (
            scored["id"] != f"{key[0]}-block-{key[1]}"
            or key in pairs
            or set(row["arms"]) != set(LABELS)
            or set(scored["arms"]) != set(LABELS)
        ):
            raise ValueError("Incomplete or duplicate comparisons")
        pairs.add(key)
        tracks = []
        for name, label in LABELS.items():
            evidence = row["arms"][name]
            case = scored["arms"][name]
            if case["sha256"] != evidence["sha256"] or Path(evidence["file"]).name != evidence["file"]:
                raise ValueError("Transcript does not describe the supplied WAV")
            for clock, misses in regressions[name].items():
                if case["lexical"][clock]["counts"][0] > scored["arms"]["stock"]["lexical"][clock]["counts"][0]:
                    misses.append(scored["id"])
            transcript = (
                "Whisper · "
                + case["lexical"]["whisper"]["transcript"]
                + " / CTC · "
                + case["lexical"]["ctc"]["transcript"]
            )
            tracks.append(
                {
                    "label": label,
                    "path": "fit-out/" + evidence["file"],
                    "sha256": evidence["sha256"],
                    "transcript_source": "Automatic transcripts",
                    "transcript": transcript,
                }
            )
        examples.append(
            {
                "id": scored["id"],
                "reference": row["text"],
                "tracks": tracks,
                "direction": f"{key[1] * 20} ms blocks compared with a whole-utterance solve",
            }
        )
    if not pairs or pairs != {(row["id"], row["width"]) for row in fit["development"]}:
        raise ValueError("Require the entire fitted development panel")
    for row in regressions.values():
        row.update({k + "_count": len(v) for k, v in row.items()})
    with (root / "case-misses.json").open("x") as f:
        json.dump(regressions, f, indent=2)
    source("miss", "case-misses.json", "Recordings with additional word edits")
    metrics = []
    for arm in ("spectral", "waveform", "whole"):

        def add(label, src, field, desc, denom=None, gate=False, unit="", *, arm=arm):
            def value(key):
                prefix = {"scan": "/summary/", "words": "/totals/", "miss": "/"}[src] + key + "/"
                entry = {"value": {"source": src, "pointer": prefix + field}}
                if denom:
                    entry["denominator"] = {"source": src, "pointer": prefix + denom}
                return entry

            row = {
                "group": LABELS[arm],
                "name": label,
                "detail": desc,
                "baseline": value("stock"),
                "candidate": value(arm),
                "unit": unit,
            }
            if gate and arm != "whole":
                row["gate"] = {"operator": "=", "target": 0, "display": "No additional cases"}
            metrics.append(row)

        add("Clock alerts", "scan", "strong", "Original levels, including possible consonant releases.", "windows")
        add(
            "Matched-level alerts",
            "scan",
            "equal_rms_strong",
            "Threshold adjusted for each recording's RMS.",
            "windows",
        )
        add("New clock alerts", "scan", "new_strong", "Previously clear windows at original level.", gate=True)
        add(
            "New matched-level alerts",
            "scan",
            "equal_rms_new",
            "Additional crossings after level adjustment.",
            gate=True,
        )
        for side, label in (
            ("before", "24 ms before each cut"),
            ("after", "24 ms after each cut"),
            ("all", "Across the entire signal"),
        ):
            add(label, "scan", "matched_narrow/" + side, "Narrow high-frequency peaks at matched RMS.")
        add("RMS shift", "scan", "median_rms_change_db", "Median signal level change relative to stock.", unit="dB")
        add(
            "Pitch jumps",
            "words",
            "pitch_jumps",
            "Adjacent voiced measurements separated by over three semitones.",
            "pitch_jump_opportunities",
        )
        for clock, label in (("ctc", "CTC"), ("whisper", "Whisper")):
            add(
                label + " edits",
                "words",
                "word_edits/" + clock,
                "Substitutions, insertions and deletions on both clocks.",
                "reference_words",
            )
            add(
                label + " regressions",
                "miss",
                clock + "_count",
                f"Additional edits on individual recordings out of {len(pairs)} comparisons.",
                gate=True,
            )
    return {
        "schema": 1,
        "title": "Phosphor · Sharp speech attacks",
        "date": date,
        "scope": "Default Sophon Talker frames through E2 and one HiFT pass. Both block widths repeat each held script.",
        "summary": "Listen for changes in word attacks, vocal intensity and the ends of phrases. Both trained variants are experimental.",
        "arms": {"baseline": "Original E2", "candidate": "Compared arm"},
        "sources": sources,
        "metrics": metrics,
        "setup": [
            *prior_info,
            {"label": "Recordings", "value": f"{len(pairs)} paired comparisons · {4 * len(pairs)} original WAVs"},
            {
                "label": "Training",
                "value": f"{fit['train_pairs'] * fit['epochs']} spectral and {refine['train_pairs'] * refine['epochs']} waveform updates",
            },
            {"label": "History", "value": "Four carried frames" if fit.get("history") else "Current block only"},
            {"label": "Measured path", "value": hardware + " · fixed voice frames to mono 24 kHz PCM16"},
        ],
        "audio": {
            "selection": "Every development take in receipt order. The full-context reference repeats at both widths. Playback uses original PCM levels.",
            "examples": examples,
        },
        "method": [
            "The clock screen checks 4–10 kHz peaks at least 12 dB above their local background with a −38 dB floor.",
            "The narrow peak scan covers every phase. Matched-level counts adjust for the RMS difference without changing the audio.",
            "Both frozen CPU recognizers scored every file. Their transcripts can differ from what a listener hears.",
        ],
        "qualifications": [
            {
                "name": "Development evidence",
                "detail": "The scripts are separate from training and have appeared in earlier diagnostics.",
            },
            {
                "name": "Release checks",
                "detail": "Native streaming, enrolled voices, blinded listening, provider comparisons and physical devices require separate evidence.",
            },
        ],
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--date", required=True)
    parser.add_argument("--hardware", required=True)
    args = parser.parse_args()
    spec = prepare(args.root, args.date, args.hardware)
    manifest = args.root / "manifest.json"
    with manifest.open("x") as f:
        json.dump(spec, f, indent=2, ensure_ascii=False)
    build(manifest, args.root / "report", args.root)
