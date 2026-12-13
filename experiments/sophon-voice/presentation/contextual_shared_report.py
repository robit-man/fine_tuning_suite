"""Build a scored report and blind listening packet for the shared Talker comparison."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
from secrets import randbits
import sys
import wave

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_opening_breath import digest, read_pinned, write_json
from build_report import build
from score_contextual_shared_eval import comparison_runs, pinned
from training_suite.sophon_speech import MARKUP
from voice_parity_review import write_preference_packet


ARMS = ("stock", "candidate")
LEVELS = ("plain", "marked", "more-marked")
WORD_COHORTS = {"development_lexical_ids": "Narration", "fixed_word_playback_ids": "Fixed-word controls"}
DIRECTIONS = {"plain": "Keep the words and use neutral delivery.",
              "marked": "Keep the words and follow the marked delivery.",
              "more-marked": "Keep the words and make the marked delivery stronger."}


def listener_items(panel, cohorts):
    items = {key: {"text": MARKUP.sub("", text), "family": key, "slice": "narration",
                   "direction": "Read the script naturally and keep the words complete."}
             for key, _, text in panel}
    for family, entries in cohorts["delivery_controls"].items():
        if tuple(row["level"] for row in entries) != LEVELS:
            raise ValueError(f"Unexpected registered delivery levels for {family}")
        for row in entries:
            direction = DIRECTIONS[row["level"]]
            if row["level"] != "plain":
                direction = f'{direction} {cohorts["listener_cues"][family]}'
            items[row["id"]].update(family=family, slice="delivery",
                                    direction=direction)
    for key, row in cohorts["contextual_holdouts"].items():
        items[key].update(family=f'pronunciation-{row["focus"]}', slice="pronunciation", focus=row["focus"],
                          direction=f'Say the marked word as the {row["role"]} in this sentence and keep the adjacent words.')
    return items


def acoustic_evidence(work, panel, cohorts, runs, decision, scores, delivery):
    ids = [key for key, _, _ in panel]
    rows = scores["rows"]
    if ([row["id"] for row in rows] != ids or tuple(runs) != ARMS
            or delivery["delivery_controls"].keys() != cohorts["delivery_controls"].keys()):
        raise ValueError("The independent scores do not cover the full paired panel")
    takes = {name: {} for name in ARMS}
    for row in rows:
        key = row["id"]
        for arm in ARMS:
            audio = work / "comparison" / arm / f"{key}.wav"
            captured = runs[arm][1][key]
            checksum = captured["waveform_sha256"]
            if (row["arms"][arm]["waveform_sha256"] != checksum or digest(audio) != checksum
                    or not captured["native_replay_exact"]):
                raise ValueError(f"Listening audio differs from the scored native waveform for {key}/{arm}")
            with wave.open(str(audio), "rb") as pcm:
                if (pcm.getnchannels(), pcm.getsampwidth(), pcm.getframerate(), pcm.getnframes()) != (
                        1, 2, 24000, captured["replay_samples"]):
                    raise ValueError(f"Incorrect PCM sample geometry for {key}/{arm}")
            takes[arm][key] = {"path": audio, "sha256": checksum}
    for family, entries in cohorts["delivery_controls"].items():
        measured = delivery["delivery_controls"][family]
        if (measured.keys() != takes.keys() or any(
                measured[arm]["levels"][entry["level"]]["waveform_sha256"] != takes[arm][entry["id"]]["sha256"]
                for arm in ARMS for entry in entries)):
            raise ValueError(f"Delivery curve PCM differs from the scored pair for {family}")
    if (decision["broad_cohorts"] != scores["cohorts"] or len(ids) != len(set(ids))
            or any(set(decision["held_readings"][arm]) != set(cohorts["contextual_holdouts"]) for arm in ARMS)):
        raise ValueError("Decision and measurements do not describe the same cohorts")
    return takes


def measurements(decision, cohorts, delivery):
    checks = decision["checks"]
    if not checks or any(type(passed) is not bool for passed in checks.values()) or decision["passed"] is not all(checks.values()):
        raise ValueError("The sealed comparison verdict disagrees with its registered checks")
    pair_counts = {arm: len(decision["held_supported_pairs"][arm]) for arm in ARMS}
    held = decision["held_readings"]
    values = {"complete_pairs": pair_counts, "registered_pairs": len(cohorts["contextual_holdouts"]) // 2,
              "held_readings": len(cohorts["contextual_holdouts"]), "checks_passed": sum(checks.values()),
              "checks_total": len(checks)}
    for clock in ("ctc", "whisper"):
        values[f"{clock}_local"] = {arm: sum(case["lexical"][clock]["exact_local_words"] for case in held[arm].values())
                                    for arm in ARMS}

    def paired(name, detail, source, prefix, *, total=None, unit=""):
        row = {"group": "Frozen comparison", "name": name, "detail": detail, "unit": unit}
        for arm, field in zip(ARMS, ("baseline", "candidate"), strict=True):
            row[field] = {"value": {"source": source, "pointer": prefix.format(arm=arm)}}
            if total:
                row[field]["denominator"] = {"source": source, "pointer": total.format(arm=arm)}
        return row

    metrics = [{"group": "Frozen comparison", "name": "Registered automatic checks",
                "detail": "Checks from the sealed generated-speech decision",
                "candidate": {"value": {"source": "counts", "pointer": "/checks_passed"},
                              "denominator": {"source": "counts", "pointer": "/checks_total"}},
                "gate": {"operator": "=", "target": 1, "display": "All checks required"}},
               paired("Complete pronunciation contrasts", "Both readings supported", "counts",
                      "/complete_pairs/{arm}", total="/registered_pairs")]
    for clock in ("ctc", "whisper"):
        metrics.append(paired(f"{clock.upper()} exact local readings", "Focus word and its neighbors", "counts",
                              f"/{clock}_local/{{arm}}", total="/held_readings"))
    for group, label in WORD_COHORTS.items():
        prefix = f"/cohorts/{group}/{{arm}}"
        metrics.append(paired(f"{label} word edits", "Independent Whisper transcript", "scores",
                              prefix + "/word_edits", total=prefix + "/reference_words"))
        metrics.append(paired(f"{label} clone similarity", "Median independent CAM++ cosine to enrollment", "scores",
                              prefix + "/median_baked_voice_cosine"))
    metrics.append(paired("Terminal stalls", "Final native cursor dwell on the two retention cohorts", "decision",
                          "/terminal_stalls/{arm}"))
    for family, arms in delivery["delivery_controls"].items():
        for level in LEVELS[1:]:
            for metric, label, unit in (("duration_delta_s", "Duration", "s"), ("voiced_rms_delta_db", "Voiced RMS", "dB")):
                row = paired(f"{level.replace('-', ' ').capitalize()} {label}", "Change from plain delivery",
                             "delivery", f"/delivery_controls/{family}/{{arm}}/changes_from_plain/{level}/{metric}",
                             unit=unit)
                row["group"] = family.replace("-", " ").capitalize()
                for arm, field in zip(ARMS, ("baseline", "candidate"), strict=True):
                    if arms[arm]["changes_from_plain"][level][metric] is None:
                        row.pop(field)
                metrics.append(row)
    return values, metrics


def prepare(args):
    work, root, out = args.run.resolve(), args.root.resolve(), args.out.resolve()
    panel_path = work / "panel/panel.json"
    cohort_path = work / "panel/cohorts.json"
    panel = pinned(panel_path, work / "registration.sha256")
    cohorts = pinned(cohort_path, work / "registration.sha256")
    runs = comparison_runs(work, panel_path, cohorts)
    decision_path = work / "comparison-result.json"
    decision = pinned(decision_path, work / "comparison.sha256")
    score_path, delivery_path = work / "scores/summary.json", work / "delivery.json"
    scores = read_pinned(score_path, decision["broad_scores_sha256"])
    delivery = read_pinned(delivery_path, decision["delivery_sha256"])
    overlay = read_pinned(work / "overlay/overlay.json", runs["candidate"][0]["overlay_sha256"])
    fit = read_pinned(args.fit, overlay["fit_summary_sha256"])
    if (scores["panel_sha256"] != digest(panel_path) or delivery["cohorts_sha256"] != digest(cohort_path)
            or delivery["panel_sha256"] != scores["panel_sha256"]
            or any(doc["voice_sha256"] != fit["voice_sha256"] for doc in (scores, delivery, overlay))):
        raise ValueError("Report inputs must use the same frozen prompt, clone and fitted checkpoint")
    takes = acoustic_evidence(work, panel, cohorts, runs, decision, scores, delivery)
    candidate_label = "Paired-target checkpoint"
    if overlay.get("changed_tensor") == "fm.out.weight":
        candidate_label = "Paired-phonetic flow checkpoint" if fit.get("phone_contrast") else "Native flow checkpoint"
    items = listener_items(panel, cohorts)
    values, metrics = measurements(decision, cohorts, delivery)
    out.mkdir(mode=0o700)
    packet = out / "reviewers"
    seed = randbits(64) if args.seed is None else args.seed
    review_id, rows = write_preference_packet(packet, items, {"phosphor": takes["candidate"], "reference": takes["stock"]},
                                              seed, title="Native speech listening review")
    key = out / "organizer-key.json"
    write_json(key, {"scope": "Blind comparison within the original native Talker route", "route": "native-fixed-text",
                     "reference_model_id": "Original Sophon Talker", "review_id": review_id, "cases": rows,
                     "registration_sha256": digest(work / "panel/registration.json"),
                     "decision_sha256": digest(decision_path), "seed": seed})
    key.chmod(0o600)
    packet_file = out / "reviewer-receipt.json"
    write_json(packet_file, {"files": {str(path.relative_to(packet)): digest(path)
                                      for path in sorted(packet.rglob("*")) if path.is_file()}})
    values_path = out / "counts.json"
    write_json(values_path, values)
    sources = {name: {"label": label, "path": str(path.relative_to(root)), "sha256": digest(path)}
               for name, label, path in (("decision", "Frozen native decision", decision_path),
                                         ("scores", "Independent word and clone scores", score_path),
                                         ("delivery", "Matched native delivery curves", delivery_path),
                                         ("counts", "Held-reading denominators", values_path))}
    ids = [*cohorts["contextual_holdouts"], *cohorts["development_lexical_ids"][:2],
           *(row[1]["id"] for row in cohorts["delivery_controls"].values())]
    indexed = {row["id"]: (i, row) for i, row in enumerate(scores["rows"])}
    examples = []
    for case in ids:
        offset, row = indexed[case]
        tracks = [{"label": label, "path": str(takes[arm][case]["path"].relative_to(root)),
                   "sha256": takes[arm][case]["sha256"],
                   "transcript": {"source": "scores", "pointer": f"/rows/{offset}/arms/{arm}/transcript"},
                   "transcript_source": "Automatic Whisper transcript"}
                  for arm, label in zip(ARMS, ("Original Talker", candidate_label), strict=True)]
        examples.append({"id": case, "reference": row["reference"], "tracks": tracks})
    misses = [name.replace("_", " ") for name, passed in decision["checks"].items() if not passed]
    gates = [{"name": name.replace("_", " ").capitalize(), "detail": "Passed" if passed else "Missed"}
             for name, passed in decision["checks"].items()]
    scope = "Fixed-text generation through the original Sophon Talker with the pinned default clone and original-level PCM."
    manifest = {"schema": 1, "title": "Phosphor pronunciation and delivery", "date": datetime.now(timezone.utc).date().isoformat(),
                "scope": scope, "summary": f"Paired replay verified for all {len(panel)} registered prompts. "
                + ("The registered automatic comparison passed." if decision["passed"] else f"Missed gates include {', '.join(misses)}."),
                "arms": {"baseline": "Original Talker", "candidate": candidate_label},
                "setup": [{"label": "Default clone digest", "value": fit["voice_sha256"]},
                          {"label": "Candidate projection digest", "value": overlay["delta_sha256"]},
                          {"label": "Measured path", "value": "A100 original Talker, E2 and HiFT to 24 kHz PCM"}],
                "sources": sources, "metrics": metrics,
                "audio": {"selection": "Every held reading, the first two narration passages and the marked level of each delivery family. The blind packet covers all registered prompts.",
                          "examples": examples},
                "method": ["Match the original prompt, clone, seed and native rendering path. Verify all audio replays and independent score hashes.",
                           "Use two word clocks for the held readings. Keep the signed acoustic changes descriptive and collect independent listening preferences."],
                "qualifications": [*gates, {"name": "Blind listening", "detail": "Independent ratings are pending for the within-model comparison."},
                                   {"name": "Provider and physical qualification", "detail": "Record the ElevenLabs and deployed microphone-to-speaker comparisons separately."}]}
    manifest_path = out / "manifest.json"
    write_json(manifest_path, manifest)
    build(manifest_path, out / "report", root)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("run", "fit", "root", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--seed", type=int)
    prepare(parser.parse_args())
