"""Present a complete frozen pause panel with acoustics and individual word changes."""

import json
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

from build_report import build, pinned
from score_e2_content import compare

from training_suite.sophon_speech import MARKUP

ARMS = {"stock": "Original Talker", "low": "Lowest three bands", "wide": "Lowest eight bands"}


def verify_checks(detection, scores, *, broad=False):
    minimum = 0.5 if broad else 0.25
    checks = {
        "speech": detection["speech"]["hits"] / detection["speech"]["frames"] <= 0.001,
        "outside": detection["outside"]["hits"] / detection["outside"]["frames"] <= 0.005,
        "coverage": detection["found"] >= minimum * detection["sites"] > 0,
    }
    if broad:
        if scores["target_frames"] != detection["targets"]:
            raise ValueError("Changed frame denominator")
        checks["frame_coverage"] = detection["correct"] >= 0.25 * detection["targets"] > 0
    if detection["checks"] != checks:
        raise ValueError("Detector decision disagrees with counts")
    if scores["target_sites"] != detection["sites"] or scores["selected_targets"] != detection["correct"]:
        raise ValueError("Changed denominator")
    drop = scores["selection_drop_db"]
    checks.update(
        lower_low_band=drop is not None and drop >= 6,
        improved_sites=scores["improved_sites"] >= minimum * scores["target_sites"] > 0,
        speech_p99=scores["speech_absolute_p99_db"] <= 1,
        active_speech=scores["worst_active_loss_db"] <= 6,
    )
    if scores["checks"] != checks or scores["passes"] != all(checks.values()):
        raise ValueError("Acoustic checks disagree with measurements")
    return checks


def prepare(root, split, decision_pin, recognition_pin, pins, date, hardware):
    sources = {}

    def read(key, path, label, pin):
        sources[key] = {"path": path, "label": label, "sha256": pin}
        return json.loads(pinned(root / path, pin))

    score = read("score", split + "-decision.json", "Acoustic measurements", decision_pin)
    renders = read("audio", split + "/renders.json", "Scheduled replays", score["render_sha256"])
    plan = read("plan", "pause-plan.json", "Frozen comparison", score["plan_sha256"])
    fit = read("fit", "fit/fit.json", "Pause models", score["fit_sha256"])
    rec = read("schedule", split + "/recognition.json", "Word clock inputs", recognition_pin)
    if (
        plan["kind"] not in ("pause_spectrum_v1", "pause_spectrum_v2")
        or plan["primary"] != "low"
        or plan["arms"] != ["stock", "zero", "low", "wide"]
        or plan["arms"] != renders["arms"]
        or renders["plan_sha256"] != score["plan_sha256"]
        or fit["plan_sha256"] != score["plan_sha256"]
        or renders["fit_sha256"] != score["fit_sha256"]
        or score["split"] != split
        or renders["split"] != split
        or score["controls"] != len(renders["rows"])
        or score["controls"] != 32
        or score["untouched"] != sum(not row["selected"] for row in renders["rows"])
        or score["passes"] != score["arms"]["low"]["passes"]
        or rec != {**renders, "rows": [{**r, "width": 16} for r in renders["rows"]]}
    ):
        raise ValueError("Wrong schedule, panel or registered comparison")
    if split == "held":
        val = read(
            "validation", "validation-decision.json", "Validation before final replay", renders["validation_sha256"]
        )
        if not val["passes"] or val["split"] != "validation" or val["fit_sha256"] != score["fit_sha256"]:
            raise ValueError("Missing validation")

    broad = plan["kind"] == "pause_spectrum_v2"
    if broad:
        fitted = read("detector", "phase/fit.json", "Frozen weighted detector", plan["detector_fit"])
        registered = read("registration", "phase-plan.json", "Detector comparison", plan["detector_plan"])
        if (
            not fitted["passes"]
            or fitted["plan_sha256"] != plan["detector_plan"]
            or registered["primary"] != "distance"
        ):
            raise ValueError("Unqualified detector")
    words = {}
    for arm, label in ARMS.items():
        evidence = read(arm, f"{split}/native-{arm}/content-score.json", label + " word clocks", pins[arm])
        if evidence["source_sha256"] != recognition_pin or evidence["arm"] != arm:
            raise ValueError("Changed recognizer input")
        words[arm] = evidence
    examples = []
    for i, (row, result) in enumerate(zip(renders["rows"], score["results"], strict=True)):
        key = row["id"]
        if (
            row["selected"] != result["selected"]
            or key != result["id"]
            or row["language"] != "en"
            or row["arms"]["zero"]["sha256"] != row["stock_sha256"]
            or set(row["arms"]) != set(plan["arms"])
        ):
            raise ValueError("Broken schedule or control")
        tracks = []
        for arm, label in ARMS.items():
            take = row["arms"][arm]
            case = words[arm]["cases"][i]
            if (
                Path(key).name != key
                or take["file"] != f"{key}-{arm}.wav"
                or key != case["id"]
                or case["text"] != " ".join(MARKUP.sub("", row["text"]).split())
                or case["samples"] != row["samples"]
                or case["waveform_sha256"] != take["sha256"]
                or case["stock_sha256"] != row["stock_sha256"]
                or case["width"] != 16
                or case["language"] != "en"
                or set(case["results"]) != {"ctc", "whisper"}
                or ((arm == "stock" or not row["selected"]) and take["sha256"] != row["stock_sha256"])
            ):
                raise ValueError("Mismatched word clock or audio")
            text = case["results"]
            tracks.append(
                {
                    "path": split + "/" + take["file"],
                    "label": label,
                    "sha256": take["sha256"],
                    "transcript_source": "Automatic transcripts",
                    "transcript": "CTC · "
                    + text["ctc"]["transcript"]
                    + " / Whisper · "
                    + text["whisper"]["transcript"],
                }
            )
        marks = ", ".join(f"{(i + 0.5) * 0.02:.2f}" for i in row["selected"])
        direction = (
            f"Selected centers in seconds · {marks}. Check adjacent consonants."
            if marks
            else "No correction selected. Confirm the original timing and sound."
        )
        examples.append({"id": key, "reference": row["text"], "tracks": tracks, "direction": direction})

    setup = [
        {"label": "Hardware", "value": hardware},
        {
            "label": "Controls",
            "value": f"All 32 originals and zero-strength controls matched. {score['untouched']}/32 scripts received no correction.",
        },
    ]
    summary = {
        "decision_sha256": decision_pin,
        "recognition_sha256": recognition_pin,
        "word_pins": pins,
        "arms": {},
    }
    metrics = []
    for arm in ("low", "wide"):
        checks = verify_checks(score["detection"], score["arms"][arm], broad=broad)
        tables = compare(words["stock"], words[arm])
        if set(tables) != {"en-cues-ctc", "en-cues-whisper"} or any(r["takes"] != 32 for r in tables.values()):
            raise ValueError("Incomplete word panel")
        checks.update(
            aggregate=all(r["after"] <= r["before"] for r in tables.values()),
            individual=all(not r["worse"] for r in tables.values()),
        )
        summary["arms"][arm] = {
            "checks": checks,
            "passed": sum(checks.values()),
            "total": len(checks),
            "passes": all(checks.values()),
            "words": tables,
        }
        setup.append(
            {
                "label": ARMS[arm] + " missed checks",
                "value": ", ".join(k for k, v in checks.items() if not v) or "None",
            }
        )

        def measure(key, denom=None, source="score", arm=arm):
            def ptr(field):
                return {"source": source, "pointer": f"/arms/{arm}/{field}"}

            return {"value": ptr(key), **({"denominator": ptr(denom)} if denom else {})}

        main = {
            "group": ARMS[arm],
            "name": "Acoustics and word retention",
            "candidate": measure("passed", "total", "summary"),
            "detail": f"{len(checks) - 2} acoustic checks and two additional content checks.",
        }
        if arm == "low":
            main["gate"] = {"operator": "=", "target": 1, "display": f"All {len(checks)} checks"}
        metrics.append(main)
        for key, title, denom, detail in (
            (
                "improved_sites",
                "Improved pauses",
                "target_sites",
                "At least one selected target frame fell by 3 dB or more.",
            ),
            (
                "selected_targets",
                "Selected target frames",
                "target_frames",
                "All eligible target frames are counted.",
            ),
            ("selection_drop_db", "Reduction on selected targets", None, "Median change in 25–125 Hz energy."),
            ("all_targets_drop_db", "Reduction across all targets", None, "Includes every missed target."),
            (
                "low_increases_3db",
                "Louder pause frames",
                "core_frames",
                "At least 3 dB louder in any consensus gap interior.",
            ),
            ("speech_absolute_p99_db", "Speech change at p99", None, "Absolute change in 150–4,000 Hz energy."),
            ("worst_active_loss_db", "Largest speech loss", None, "Speech frames starting at or above −50 dBFS."),
        ):
            metrics.append(
                {
                    "group": ARMS[arm],
                    "name": title,
                    "detail": detail,
                    "unit": "" if denom else "dB",
                    "candidate": measure(key, denom) if score["arms"][arm][key] is not None else None,
                }
            )
        if "quieter_peaks" in score["arms"][arm]:
            for k, title, denominator, detail in (
                (
                    "quieter_peaks",
                    "Quieter peaks",
                    "target_sites",
                    "The maximum across all eligible frames in the pause fell at least 3 dB.",
                ),
                (
                    "louder_peaks",
                    "Louder peaks",
                    "target_sites",
                    "The maximum across all eligible frames rose at least 3 dB.",
                ),
                (
                    "power_drop_db",
                    "Total power reduction",
                    None,
                    "Ratio of summed linear power over all eligible target frames.",
                ),
            ):
                metrics.append(
                    {
                        "group": ARMS[arm],
                        "name": title,
                        "detail": detail,
                        "unit": "" if denominator else "dB",
                        "candidate": measure(k, denominator) if score["arms"][arm][k] is not None else None,
                    }
                )
        for clock, label in (("ctc", "CTC"), ("whisper", "Whisper")):
            key = "en-cues-" + clock
            prefix = "words/" + key + "/"
            table = tables[key]
            detail = (
                "More edits on "
                + (", ".join(table["worse"]) or "no scripts")
                + ". Fewer on "
                + (", ".join(table["better"]) or "no scripts")
                + "."
            )
            metrics.append(
                {
                    "group": ARMS[arm],
                    "name": label + " edits",
                    "detail": detail,
                    "baseline": measure(prefix + "before", prefix + "reference", "summary"),
                    "candidate": measure(prefix + "after", prefix + "reference", "summary"),
                }
            )
    d = score["detection"]
    if "paired_gaps" in plan:
        setup.append(
            {
                "label": "Training target",
                "value": f"Up to {fit['paired_reduction_db']:.2f} dB less low-frequency energy "
                f"from {plan['paired_gaps']['sites']} matched pauses relative to each speaker's speech.",
            }
        )
    for key in ("speech", "outside"):
        t = d[key]
        setup.append(
            {
                "label": "Speech flags" if key == "speech" else "Flags outside gaps",
                "value": f"{t['hits']}/{t['frames']} frames",
            }
        )
    path = split + "-summary.json"
    content = (json.dumps(summary, indent=2, ensure_ascii=False) + "\n").encode()
    with (root / path).open("xb") as stream:
        stream.write(content)
    sources["summary"] = {"label": "Combined component checks", "path": path, "sha256": sha256(content).hexdigest()}
    return {
        "schema": 1,
        "date": date,
        "title": "Phosphor · Pause spectrum · " + split,
        "scope": "Pinned default voice, original Talker frames through scheduled E2 and HiFT, 24 kHz mono PCM16.",
        "summary": f"The detector caught {d['found']} of {d['sites']} eligible pauses. Compare the original with the primary three-band model and the eight-band comparison.",
        "sources": sources,
        "registered_decision": {"source": "summary", "pointer": "/arms/low/passes"},
        "metrics": metrics,
        "setup": setup,
        "arms": {"baseline": ARMS["stock"], "candidate": "Experiment"},
        "audio": {
            "selection": "All 32 recordings per arm at their original level. The identical zero control is counted separately.",
            "examples": examples,
        },
        "method": [
            "Only the three-band model determines the component verdict. The wider model is diagnostic.",
            "Acoustic checks require limited speech and non-gap flags, coverage, lower noise on selected frames and sites, and speech preservation.",
            "Additional checks require no aggregate or per-script increase in edits on either CPU recognizer.",
        ],
        "qualifications": [
            {
                "name": "Listening scope",
                "detail": "Previously used English diagnostic scripts. Blind preference, other voices and live device behavior remain unverified.",
            }
        ],
    }


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--split", choices=("validation", "held"), required=True)
    for name in ["decision", "recognition", *ARMS]:
        cli.add_argument("--" + name + "-sha256", required=True)
    cli.add_argument("--date", required=True)
    cli.add_argument("--hardware", required=True)
    args = cli.parse_args()
    spec = prepare(
        args.root,
        args.split,
        args.decision_sha256,
        args.recognition_sha256,
        {k: getattr(args, k + "_sha256") for k in ARMS},
        args.date,
        args.hardware,
    )
    manifest = args.root / (args.split + "-manifest.json")
    with manifest.open("x") as stream:
        json.dump(spec, stream, indent=2, ensure_ascii=False)
    build(manifest, args.root / (args.split + "-report"), args.root)
