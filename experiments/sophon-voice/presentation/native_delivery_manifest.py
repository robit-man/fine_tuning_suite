"""Build a portable native delivery manifest from matched original PCM and score receipts."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

from training_suite.sophon_speech import MARKUP


ARMS = ("stock", "0", "50", "100", "150")


def build_manifest(args):
    source, records = {}, {}

    def add(name, label, path):
        raw = path.read_bytes()
        record = records[name] = json.loads(raw)
        source[name] = {"label": label, "path": str(path.relative_to(args.root)), "sha256": sha256(raw).hexdigest()}
        return record

    plan = add("registration", "Fixed six-style development registration", args.run / "registration.json")
    fit = add("fit", "Sealed native phrase training and optimizer decision", args.fit)
    if not fit["best"] or fit["groups"] != {"train": 303, "validation": 51}:
        raise ValueError("A selected native phrase checkpoint is required for candidate playback")
    evaluation = None
    scores = {}
    if args.edition == "scored":
        evaluation = add("delivery", "Paired independent waveform evaluation", args.run / "report.json")
        for phase in ("stock", "candidate"):
            score = add(f"{phase}_score", f"Independent {phase} word and clone scores", args.run / f"{phase}-score/summary.json")
            if evaluation[f"{phase}_score_sha256"] != source[f"{phase}_score"]["sha256"]:
                raise ValueError("Waveform scores differ from the paired evaluation")
            scores[phase] = {(row["style"], row["case"], row["arm"]): (offset, row)
                             for offset, row in enumerate(score["rows"])}
        if evaluation["fit_sha256"] != source["fit"]["sha256"] or evaluation["registration_sha256"] != source["registration"]["sha256"]:
            raise ValueError("The generated evaluation belongs to a different fit or registration")

    examples = []
    renderer = None
    for style, group in plan["by_style"].items():
        panel = add(f"panel_{style}", f"Frozen {style} strength panel", args.run / group["level_panel"])
        if source[f"panel_{style}"]["sha256"] != group["level_sha256"] or not panel:
            raise ValueError(f"The frozen {style} strength panel changed")
        case, language, text = panel[0]
        pairs = [(arm, args.run / ("stock" if arm == "stock" else "candidate") / style / arm) for arm in ARMS]
        if any(not (folder / f"{case}.json").is_file() for _, folder in pairs):
            if args.edition == "scored":
                raise ValueError(f"Missing original paired audio for {style}/{case}")
            continue
        tracks = []
        for arm, folder in pairs:
            phase = "stock" if arm == "stock" else "candidate"
            name = f"{style}_{arm}"
            capture = add(name, f"Native {style} strength {arm} PCM receipt", folder / f"{case}.json")
            settings = add(f"{name}_source", f"Pinned {style} strength {arm} capture source", folder / "source.json")
            expected_panel = group["sha256"] if arm in ("stock", "100") else group["level_sha256"]
            if (not capture["native_replay_exact"] or (capture["id"], capture["language"], capture["tagged_text"]) != (case, language, text)
                    or settings["panel_sha256"] != expected_panel or settings["seed"] != plan["seed"]
                    or settings["voice_sha256"] != fit["voice_sha256"] or settings["audit_sha256"] != fit["audit_sha256"]
                    or settings["sample_rate_hz"] != 24_000 or settings["decoder_steps"] != 2):
                raise ValueError(f"Exact original waveform provenance failed for {style}/{case}/{arm}")
            identity = (settings["model"], settings["upstream_commit"], settings["capture_code_sha256"])
            if renderer is not None and identity != renderer:
                raise ValueError("Matched playback requires the same native renderer for every arm")
            renderer = identity
            if (arm == "stock" and (settings["arm"] != "stock" or settings["overlay_sha256"] is not None)
                    or arm != "stock" and (settings["arm"] != f"{style}-{arm}"
                                           or settings["delivery_fit_sha256"] != source["fit"]["sha256"]
                                           or settings["overlay_sha256"] != fit["best"]["condition_sha256"])):
                raise ValueError(f"Playback belongs to a different condition for {style}/{arm}")
            wav = folder / f"{case}.wav"
            track = {"label": "Original Talker" if arm == "stock" else f"Strength {int(arm) / 100:g}",
                     "path": str(wav.relative_to(args.root)), "sha256": {"source": name, "pointer": "/waveform_sha256"}}
            if evaluation:
                offset, row = scores[phase][style, case, arm]
                if row["waveform_sha256"] != capture["waveform_sha256"]:
                    raise ValueError("Transcript is scored from a different native waveform")
                track.update(transcript={"source": f"{phase}_score", "pointer": f"/rows/{offset}/transcript"},
                             transcript_source="Automatic Whisper transcript")
            tracks.append(track)
        examples.append({"id": f"{style}-{case}", "reference": MARKUP.sub("", text), "tracks": tracks})

    def point(source_name, pointer, total=None):
        field = {"value": {"source": source_name, "pointer": pointer}}
        if total:
            field["denominator"] = {"source": source_name, "pointer": total}
        return field

    requirements = (
        ("Graded delivery ordering", "Adjacent levels toward recorded expression", "adjacent_levels_ordered",
         "adjacent_levels_total", ">=", .75, "At least 75%"),
        ("Zero-strength PCM", "Byte-identical neutral controls", "zero_pcm_matches", "zero_pcm_cases", "=", 1, "Every control"),
        ("Word-error increase upper bound", "Paired script-clustered 95% upper bound in percentage points",
         "word_error_delta_ci95_pp/1", None, "<=", 1, "At most +1 percentage point"),
    )
    metrics = [{"group": "Registered generated checks", "name": title, "detail": detail,
                "gate": {"operator": operator, "target": target, "display": display},
                **({"candidate": point("delivery", f"/overall/{metric}", f"/overall/{total}" if total else None)} if evaluation else {})}
               for title, detail, metric, total, operator, target, display in requirements]
    for field, title, unit in (("phrase_voiced_error", "Voiced fraction MAE", ""),
                               ("phrase_energy_error_db", "Energy spread MAE", "dB"),
                               ("pitch_mae_st", "Word-pitch MAE", "semitones")):
        if field not in fit["baseline"] or field not in fit["best"]["metrics"]:
            continue
        metrics.append({"group": "Held optimizer diagnostics", "name": title, "unit": unit,
                        "detail": "51 script-disjoint teacher-forced optimizer checks",
                        "baseline": point("fit", f"/baseline/{field}"),
                        "candidate": point("fit", f"/best/metrics/{field}")})
    if evaluation:
        overall = evaluation["overall"]
        if overall["cases"] != 181 or overall["adjacent_levels_total"] != 108 or overall["zero_pcm_cases"] != 36:
            raise ValueError("The full generated evaluation requires the registered denominators")
        metrics.extend([{"group": "Generated speech diagnostics", "name": "Word edits",
                         "detail": "Independent recognition at unit strength and stock",
                         "baseline": point("delivery", "/overall/stock_word_edits", "/overall/reference_words"),
                         "candidate": point("delivery", "/overall/candidate_word_edits", "/overall/reference_words")},
                        {"group": "Generated speech diagnostics", "name": "Clone cosine difference",
                         "detail": "Median paired CAM++ cosine difference at unit strength",
                         "candidate": point("delivery", "/overall/median_clone_cosine_delta")}])
    return {"schema": 1, "title": "Phosphor native delivery", "date": datetime.now(timezone.utc).date().isoformat(),
            "scope": "Fixed-text generation through original Sophon Talker with the pinned default clone and stock PCM level.",
            "summary": f"{len(examples)} of six registered style examples have complete paired audio. "
                       + ("Independent scores cover 181 development prompts." if evaluation else "Independent waveform scoring is pending."),
            "arms": {"baseline": "Original or warm start", "candidate": "Selected checkpoint"},
            "setup": [{"label": "Voice digest", "value": fit["voice_sha256"]},
                      {"label": "Condition digest", "value": fit["best"]["condition_sha256"]},
                      {"label": "Measured route", "value": "Brokered A100 original Talker, E2 and HiFT to 24 kHz PCM"}],
            "sources": source, "metrics": metrics,
            "audio": {"selection": "First registered graded prompt for each completed style, all five matched takes at original PCM level.",
                      "examples": examples},
            "method": ["Verify native capture and replay hashes with fixed prompt, seed and voice.",
                       "Measure stock and candidate on the complete frozen panel with independent recognition and clone scoring."],
            "qualifications": [{"name": "Blind listening", "detail": "The independent paired listener comparison remains open."},
                               {"name": "Physical conversation", "detail": "Microphone, speaker and interruption gates remain open for this checkpoint."}]}


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("run", "fit", "root", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--edition", choices=("preview", "scored"), required=True)
    args = parser.parse_args()
    manifest = build_manifest(args)
    with args.out.open("x") as stream:
        json.dump(manifest, stream, indent=2, allow_nan=False)
        stream.write("\n")
