"""Release and score an unchanged native affect condition on enrolled voices."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil

import numpy as np

from audit_opening_breath import digest, read_pinned, write_json
from fit_native_cadence_response import CLONE_MARGIN
from qualify_native_affect import evaluate, verify_development
from score_native_delivery import delivery_strength
from score_native_delivery import LEVELS


def sealed_json(path, evidence):
    expected = evidence.get(str(path))
    if expected is None:
        raise ValueError(f"Missing sealed receipt for {path.name}")
    return read_pinned(path, expected)


def evidence_files(path):
    entries = {}
    for line in path.read_text().splitlines():
        expected, name = line.split("  ", 1)
        if len(expected) != 64 or name in entries:
            raise ValueError(f"Invalid evidence inventory: {path}")
        entries[name] = expected
    return entries


def release(run, development, fit):
    registration_path = run / "registration.json"
    registration = sealed_json(registration_path, evidence_files(run / "registration.sha256"))
    fit_path = fit / "fit/summary.json"
    fit_seal = evidence_files(fit / "fit-evidence.sha256")
    trained = sealed_json(fit_path, fit_seal)
    weights = fit_path.with_name("conditions.safetensors")
    condition = trained["best"]["condition_sha256"]
    if (fit_seal.get(str(weights)) != condition or digest(weights) != condition
            or trained["audit_sha256"] != registration["base_audit_sha256"]
            or trained["voice_sha256"] != registration["voices"]["stock"]["voice_sha256"]
            or set(trained["styles"]) != set(registration["styles"])):
        raise ValueError("Only the unchanged selected default-voice condition may transfer")
    development_seal = evidence_files(development / "qualification.sha256")
    decision = sealed_json(development / "decision.json", development_seal)
    paired = sealed_json(development / "registration.json", development_seal)
    panel = run / "panel.json"
    panel_pin = registration["panel_sha256"]
    schedule_pin = paired.get("strength_schedule_sha256")
    verify_development(decision, registration["hold_sha256"], digest(fit_path), condition, schedule_pin)
    if (digest(panel) != panel_pin or digest(development / "panel.json") != panel_pin
            or any(spec["sha256"] != panel_pin or spec["level_sha256"] != panel_pin for spec in paired["by_style"].values())
            or paired["hold_sha256"] != registration["hold_sha256"]):
        raise ValueError("The transfer panel must exactly repeat the scored development scripts and strength order")
    corpus = development / "human-corpus.json"
    acoustic = development / "training-features.json"
    if digest(corpus) != paired["source_manifest_sha256"] or digest(acoustic) != paired["target_source_sha256"]:
        raise ValueError("The developmental references or training-only scales changed")
    receipts = {}
    for name, voice in registration["voices"].items():
        if name == "stock":
            continue
        out = run / name / "evaluation"
        out.mkdir(mode=0o700)
        folder = out / "transfer-fit/fit"
        folder.mkdir(mode=0o700, parents=True)
        weight_target = folder / "conditions.safetensors"
        shutil.copyfile(weights, weight_target)
        weight_target.chmod(0o600)
        if digest(weight_target) != condition:
            raise ValueError("Transfer copied a different condition tensor")
        summary = folder / "summary.json"
        write_json(summary, {**trained, "audit_sha256": voice["audit_sha256"], "voice_sha256": voice["voice_sha256"],
                   "voice_transfer": {"source_fit": str(fit_path), "source_fit_sha256": digest(fit_path),
                                      "source_condition_sha256": condition, "development_decision_sha256": digest(development / "decision.json"),
                                      "scope": "Apply selected condition bytes unchanged to the enrolled English voice"}})
        for source in (panel, corpus, acoustic, development / "human"):
            (out / source.name).symlink_to(source.resolve(strict=True), target_is_directory=source.is_dir())
        (out / "registration.json").symlink_to((development / "registration.json").resolve(strict=True))
        receipts[name] = {"fit_sha256": digest(summary), "condition_sha256": condition,
                          "registration_sha256": digest(out / "registration.json")}
    write_json(run / "access.json", {"scope": "Same frozen development scripts on the enrolled English voices",
              "parent_fit_sha256": digest(fit_path), "condition_sha256": condition,
              "development_decision_sha256": digest(development / "decision.json"),
              "strength_schedule_sha256": schedule_pin,
              "reserve_audio_read": False, "receipts": receipts})


def ctc_style_bound(rows, style):
    stock = {row["case"]: row for row in rows if row["style"] == style and row["arm"] == "stock"}
    unit = {row["case"]: row for row in rows if row["style"] == style and row["arm"] == "100"}
    if stock.keys() != unit.keys() or any(stock[key]["reference_words"] != unit[key]["reference_words"] for key in stock):
        raise ValueError("Independent CTC word counts changed across matched strengths")
    counts = np.array([[unit[key]["word_edits"] - stock[key]["word_edits"], unit[key]["reference_words"]]
                       for key in sorted(unit)])
    rng = np.random.default_rng(20261211)
    totals = counts[rng.integers(0, len(counts), size=(4000, len(counts)))].sum(axis=1)
    return float(100 * np.quantile(totals[:, 0] / totals[:, 1], .975))


def assess(hold, wave, ctc):
    overall, counts = evaluate(hold, wave, ctc)
    by_style = {}
    # Retain each control's full denominators and protect the enrollment independently.
    for style in hold["styles"]:
        item = wave["by_style"][style]
        n = hold["per_cohort"]["scripts"]
        if (item["cases"] != n or item["zero_pcm_cases"] != n or item["adjacent_levels_total"] != n * (len(LEVELS) - 1)
                or item["script_clusters"] != n):
            raise ValueError(f"The frozen style denominators changed for {style}")
        ctc_upper = ctc_style_bound(ctc["rows"], style)
        whisper_upper = item["word_error_delta_ci95_pp"][1]
        gate = hold["max_word_error_increase_pp"]
        clone = item["median_clone_cosine_delta"]
        gates = {"strength_order": item["adjacent_levels_ordered"] / item["adjacent_levels_total"] >=
                                   hold["minimum_adjacent_strength_order"],
                 "zero_pcm": item["zero_pcm_matches"] == item["zero_pcm_cases"],
                 "whisper_words": whisper_upper <= gate, "ctc_words": ctc_upper <= gate,
                 "clone": clone >= CLONE_MARGIN}
        by_style[style] = {"gates": gates, "word_counts_by_strength": counts[style],
                           "ordered": item["adjacent_levels_ordered"], "order_total": item["adjacent_levels_total"],
                           "zero_exact": item["zero_pcm_matches"], "zero_total": item["zero_pcm_cases"],
                           "whisper_word_increase_upper_pp": whisper_upper, "ctc_word_increase_upper_pp": ctc_upper,
                           "median_clone_cosine_delta": clone}
    return {"gates": overall, "by_style": by_style, "min_clone_cosine_delta": CLONE_MARGIN,
            "pass": all(overall.values()) and all(all(style["gates"].values()) for style in by_style.values())}


def decide(run, development):
    registration = sealed_json(run / "registration.json", evidence_files(run / "registration.sha256"))
    hold = read_pinned(Path(registration["hold"]), registration["hold_sha256"])
    access = sealed_json(run / "access.json", evidence_files(run / "access.sha256"))
    results, source_hashes, wave_by_voice = {}, {}, {}
    for name in registration["voices"]:
        out = development if name == "stock" else run / name / "evaluation"
        wave_path, ctc_path = out / "report.json", out / "ctc-score.json"
        sealed = evidence_files(out / "qualification.sha256")
        wave, ctc = sealed_json(wave_path, sealed), sealed_json(ctc_path, sealed)
        expected_fit = access["parent_fit_sha256"] if name == "stock" else access["receipts"][name]["fit_sha256"]
        panel = sealed_json(out / "registration.json", sealed)
        if (wave["fit_sha256"] != expected_fit or wave["registration_sha256"] != digest(out / "registration.json")
                or panel.get("strength_schedule_sha256") != access.get("strength_schedule_sha256")):
            raise ValueError(f"The acoustic score belongs to another voice transfer for {name}")
        source_hashes[name] = {"waveform": digest(wave_path), "ctc": digest(ctc_path)}
        results[name] = assess(hold, wave, ctc)
        wave_by_voice[name] = (out, wave)
    write_json(run / "decision.json", {"scope": "Per-voice, per-direction native component transfer",
               "condition_sha256": access["condition_sha256"], "hold_sha256": registration["hold_sha256"],
               "strength_schedule_sha256": access.get("strength_schedule_sha256"),
               "passed_voice_transfer": all(result["pass"] for result in results.values()),
               "voices": results, "score_sources": source_hashes, "reserve_audio_read": False})
    manifest(run, hold, wave_by_voice)


def manifest(run, hold, wave_by_voice):
    root = run.parent
    receipt = run / "decision.json"
    case = hold["cohorts"]["development"][0]
    metrics, examples = [], []
    sources = {"decision": {"label": "Sealed transfer decision", "path": receipt.relative_to(root).as_posix(),
                            "sha256": digest(receipt)}}
    for voice, (out, wave) in wave_by_voice.items():
        group = "Default voice" if voice == "stock" else f"Enrolled voice {voice}"
        panel = sealed_json(out / "registration.json", evidence_files(out / "qualification.sha256"))
        files = {f"{voice}_waveform": out / "report.json", f"{voice}_ctc": out / "ctc-score.json"}
        sources.update({key: {"label": key.replace("_", " "), "path": path.relative_to(root).as_posix(),
                              "sha256": digest(path)} for key, path in files.items()})
        for style in hold["styles"]:
            prefix = f"/voices/{voice}/by_style/{style}"
            for label, field, total, operator, threshold, detail in (
                ("ordered strengths", "ordered", "order_total", ">=", hold["minimum_adjacent_strength_order"],
                 "Adjacent steps toward the recorded same-reader expression."),
                ("exact neutral", "zero_exact", "zero_total", "=", 1, "Zero-strength native PCM compared with stock."),
                ("Whisper word-error upper bound", "whisper_word_increase_upper_pp", None, "<=",
                 hold["max_word_error_increase_pp"], "Paired script-bootstrap upper bound in percentage points."),
                ("CTC word-error upper bound", "ctc_word_increase_upper_pp", None, "<=",
                 hold["max_word_error_increase_pp"], "Independent CTC script-bootstrap upper bound in percentage points."),
                ("clone cosine delta", "median_clone_cosine_delta", None, ">=", CLONE_MARGIN,
                 "Median change relative to the same voice's original neutral audio."),
            ):
                metric = {"value": {"source": "decision", "pointer": f"{prefix}/{field}"}}
                if total:
                    metric["denominator"] = {"source": "decision", "pointer": f"{prefix}/{total}"}
                metrics.append({"group": group, "name": f"{style.title()} {label}", "detail": detail, "candidate": metric,
                                "gate": {"operator": operator, "target": threshold, "display": f"{operator} {threshold:g}"}})
            match, = (row for row in wave["rows"] if row["style"] == style and row["case"] == case["id"])
            tracks = []
            for arm in ("stock", *LEVELS):
                phase = "stock" if arm == "stock" else "candidate"
                path = out / phase / style / arm / f"{case['id']}.wav"
                take = match["lexical"][arm]
                label = "Original Talker" if arm == "stock" else f"Strength {int(arm) / 100:g}"
                if panel.get("strength_schedule_sha256") and arm != "stock":
                    label += f" (applied gain {delivery_strength(panel, style, arm):g})"
                tracks.append({"label": label,
                               "path": path.relative_to(root).as_posix(), "sha256": take["waveform_sha256"],
                               "transcript": take["transcript"], "transcript_source": "Automatic Whisper transcript"})
            examples.append({"id": f"{voice}-{style}-{case['id']}", "reference": case["text"],
                             "direction": f"{group}, {style}", "tracks": tracks})
    write_json(run / "report-manifest.json", {"schema": 1, "title": "Phosphor affect transfer across voices",
        "date": datetime.now(timezone.utc).date().isoformat(), "scope": "Matched original Talker component renders across three voices",
        "summary": "The same frozen direction and grade are measured independently on each enrolled voice.",
        "arms": {"baseline": "Original Talker", "candidate": "Unchanged learned conditions"},
        "setup": [{"label": "Route", "value": "Original Talker, E2 and HiFT on this workstation at 24 kHz"},
                  {"label": "Voice comparison", "value": "Default conditioned voice and two distinct English enrollments"}],
        "sources": sources, "metrics": metrics, "audio": {"selection": "First registered script in all grades and voices at original PCM level.",
                    "examples": examples},
        "method": ["Preserve the selected native condition bytes while changing the verified English speaker enrollment.",
                   "Evaluate strength, neutral replay, words and enrollment likeness per voice and direction."],
        "qualifications": [{"name": "Physical conversation", "detail": "Egg and workstation pronunciation and interruption still have live-route gates."},
                           {"name": "Independent preference", "detail": "Blind listener and provider comparisons remain separate."}]})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("release", "decide"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--fit", type=Path)
    args = parser.parse_args()
    if args.step == "release":
        if args.fit is None:
            parser.error("the transfer release requires the original fit directory")
        release(args.run, args.development, args.fit)
    else:
        decide(args.run, args.development)
