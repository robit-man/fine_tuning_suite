"""Build an engineering review of all original and experimental openings."""

import json
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path

from build_report import build

GATES = {
    "archived_pcm": "Original waveform match",
    "zero_pcm": "Exact zero strength",
    "marked_events": "Unchanged initial events",
    "lower_opening_level": "Opening at least 6 dB quieter",
    "lower_shared_signal": "Opening correlation at most half of stock",
    "no_added_first_word_misses": "No lost first-word timing anchors",
    "retain_word_accuracy": "No additional word edits in aggregate",
    "no_individual_word_regressions": "No individual word regressions",
    "no_new_trailing_activity": "No new 200 ms of trailing activity",
}
CODE_ARMS = {"stock": "Original Talker", "localized": "First 40 ms of conditioning", "vector": "Full vector offset"}


ACOUSTIC_ARMS = {"stock": "Original Talker", "joint": "Level and pitch", "level": "Level only"}


def prepare(root, pin, date, hardware):
    sources = {}

    def read(key, name, label, expected):
        content = (root / name).read_bytes()
        if sha256(content).hexdigest() != expected:
            raise ValueError(f"Changed {name}")
        sources[key] = {"label": label, "path": name, "sha256": expected}
        return json.loads(content)

    score = read("score", "decision.json", "Word clocks and opening profile", pin)
    renders = read("audio", "replay/renders.json", "Scheduled replay", score["render_sha256"])
    plan = read("plan", "plan.json", "Predeclared arms and thresholds", score["plan_sha256"])
    rise = plan.get("kind") in ("opening_rise_v1", "opening_distribution_v1", "opening_retention_v1", "opening_path_v1")
    acoustic = rise or plan.get("kind") == "opening_acoustics_v1"
    arms = ACOUSTIC_ARMS if acoustic else CODE_ARMS
    if rise:
        arms = {"stock": "Original Talker", "joint": "Energy and spectrum", "level": "Energy only"}
    if plan.get("kind") == "opening_distribution_v1":
        arms = {
            "stock": "Original Talker",
            "joint": "Timing and reference variation",
            "level": "Timing control",
        }
    if plan.get("kind") == "opening_retention_v1":
        arms = {
            "stock": "Original Talker",
            "joint": "First-word protection",
            "level": "Continued training control",
        }
    if plan.get("kind") == "opening_path_v1":
        arms = {"stock": "Original Talker", "joint": "Through the first vowel", "level": "Fixed 60 ms window"}
        if "band_weight" in plan:
            arms.update(joint="With speech band protection", level="Through the first vowel")
    names = dict(GATES)
    carry = "excitation" in score
    if (rise and not carry) or carry != ("excitation_plan_sha256" in renders):
        raise ValueError("Excitation observation missing")
    if carry:
        pin = score["excitation"]["pin"]
        protocol = read("excitation", "excitation-plan.json", "Original pitch control", pin)
        if not acoustic or renders["excitation_plan_sha256"] != pin or protocol["preserve_after_ms"] != 500:
            raise ValueError("Invalid excitation protocol")
        names.update(native_excitation="Original pitch and excitation", later_pcm="Original PCM after 500 ms")
    fit = read(
        "fit",
        "fit/fit.json",
        "Frozen acoustic models" if acoustic else "Frozen opening offset",
        renders["fit_sha256"],
    )
    if (
        score["primary"] != plan["primary"]
        or score["primary"] != ("joint" if acoustic else "localized")
        or renders["arms"] != plan["arms"]
        or plan["arms"] != ["stock", "zero", *reversed(list(arms)[1:])]
        or score["passes"] != score["decision"][score["primary"]]["passes"]
        or plan["minimum_level_drop_db"] != 6
        or plan["signal_ratio"] != 0.5
        or plan["active_increase_s"] != 0.2
        or renders["plan_sha256"] != fit["plan_sha256"]
        or fit["plan_sha256"] != score["plan_sha256"]
        or len(renders["rows"]) != score["count"]
        or set(score["arms"]) != set(arms)
        or set(plan["gates"]) != set(GATES)
    ):
        raise ValueError("Unexpected opening report configuration")

    def ptr(path):
        return {"source": "score", "pointer": "/" + path}

    def measurement(path, denom=None):
        return {"value": ptr(path), **({"denominator": ptr(denom)} if denom else {})}

    if plan.get("kind") in ("opening_retention_v1", "opening_path_v1"):
        refs = fit["reference_ids"]
        corpus = f"{len(refs['train']) + len(fit.get('extra_ids', []))} native training and {len(refs['validation'])} validation recordings"
    else:
        corpus = f"{fit['quiet_rows']} quiet targets from {fit['provider_rows']} training clips"
    metrics = []
    setup = [
        {"label": "Hardware", "value": hardware},
        {
            "label": "Corpus",
            "value": corpus,
        },
        {
            "label": "Controls",
            "value": f"{score['originals']}/{score['count']} stock matches and {score['zero']}/{score['count']} exact zero renders",
        },
    ]
    for name in list(arms)[1:]:
        if carry:
            setup.append(
                {
                    "label": arms[name] + " waveform control",
                    "value": f"{score['excitation']['later_identity'][name]}/{score['count']} identical after 500 ms. Pitch and excitation matched on {score['excitation']['source_identity']}/{score['count']}.",
                }
            )
        base = "decision/" + name + "/"
        decision = score["decision"][name]
        if (
            set(decision["gates"]) != set(names)
            or decision["passes"] != all(decision["gates"].values())
            or decision["passed"] != sum(decision["gates"].values())
            or decision["total"] != len(names)
        ):
            raise ValueError("Inconsistent gate results")
        item = {
            "group": arms[name],
            "name": "Registered checks",
            "detail": "Each check is required for the primary arm.",
            "candidate": measurement(base + "passed", base + "total"),
        }
        if name == score["primary"]:
            item["gate"] = {"operator": "=", "target": 1, "display": "All primary checks"}
        metrics.append(item)
        setup.append(
            {
                "label": arms[name] + " misses",
                "value": " · ".join(names[k] for k in names if not decision["gates"][k]) or "None",
            }
        )
        for field, title, denom, unit, detail in (
            (
                "level_dbfs",
                "Opening level",
                None,
                "dBFS",
                "Median RMS over the initial 40 ms on distinct plain texts.",
            ),
            (
                "correlation",
                "Shared opening waveform",
                None,
                "",
                "Median across pairs with different initial words.",
            ),
            ("first_support", "First words timed", "count", "", "Require overlapping CTC and Whisper support."),
            (
                "endpoints",
                "Both endpoints timed",
                "count",
                "",
                "Missing timing support excludes the trailing activity comparison.",
            ),
            ("ctc", "CTC edits", "words", "", "Count every recorded reading."),
            ("whisper", "Whisper edits", "words", "", "Count every recorded reading."),
        ):
            row = {"group": arms[name], "name": title, "unit": unit, "detail": detail}
            for side, arm in (("baseline", "stock"), ("candidate", name)):
                prefix = "arms/" + arm + "/"
                row[side] = measurement(prefix + field, prefix + "words" if denom == "words" else denom)
            metrics.append(row)
    examples = []
    for row in renders["rows"]:
        key = row["id"]
        tracks = []
        for name, label in arms.items():
            sound = row["arms"][name]
            if Path(sound["file"]).name != sound["file"]:
                raise ValueError("Invalid audio basename")
            words = score["arms"][name]["cases"][key]["results"]
            tracks.append(
                {
                    "path": "replay/" + sound["file"],
                    "label": label,
                    "sha256": sound["sha256"],
                    "transcript": "CTC · "
                    + words["ctc"]["transcript"]
                    + " / Whisper · "
                    + words["whisper"]["transcript"],
                    "transcript_source": "Automatic transcripts",
                }
            )
        examples.append(
            {
                "id": key,
                "reference": row["text"],
                "tracks": tracks,
                "direction": "Explicit opening event preserved"
                if row["protected"]
                else "Listen for a sound before the first word.",
            }
        )
    prof = score["arms"]["stock"]["profile"]
    intervention = (
        "The primary model adjusts the first two mel frames before vocoding. Listen for changes beyond that interval."
        if acoustic
        else "The primary comparison changes only the first two conditioning columns."
    )
    title = "Phosphor · Acoustic opening training" if acoustic else "Phosphor · The first 40 milliseconds"
    if carry:
        title = "Phosphor · Preserving the original pitch during opening correction"
        intervention = "The original mel input drives the pitch predictor. Only the decoder receives the learned opening. Compare the first consonant and any sound before it."
    method = (
        "Two models trained on the same separate scripts through frozen HiFT. Compare the joint pitch and level objective with the level objective alone."
        if acoustic
        else "One offset learned on separate native training scripts. Compare the localized input with the full first-vector offset."
    )
    if rise:
        title = "Phosphor · The transition into the first word"
        intervention = "The decoder receives three learned acoustic frames. The original pitch and excitation drive both candidates. Listen for an extra syllable, a click or a clipped consonant."
        method = "Both models learn the 5 ms energy curve from quiet training recordings. The primary model also learns six spectral bands. Training protects native audio from 20 ms before the first aligned word or 80 ms, whichever comes first."
    if plan.get("kind") == "opening_distribution_v1":
        title = "Phosphor · The sound before the first word"
        method = (
            "Both models learn the rise into speech from matching human readings and quiet synthetic examples. "
            "The primary model also learns how much the first 40 milliseconds vary across 16 quiet recordings "
            "from two reference voices. Each speaker and each script family within that speaker receive equal weight."
        )
    if plan.get("kind") == "opening_retention_v1":
        title = "Phosphor · Quiet openings and the first speech sound"
        method = (
            "Both models continue the same opening checkpoint on the same speech. "
            "The primary fit also protects three 20 ms intervals at the first word of each recording. "
            "Measurements from synthetic word starts determine how much extra weight quiet intervals receive."
        )
    if plan.get("kind") == "opening_path_v1":
        title = "Phosphor · Consonants through the first vowel"
        method = (
            "Both models see the same sound-balanced training examples. The control protects 60 ms from "
            "the first word clock. The primary model protects the entire initial consonant sequence "
            "through the first vowel. Only training uses these timing labels."
        )
        if "band_weight" in plan:
            title = "Phosphor · Preserving the lead into consonants"
            method = (
                "Both fits protect the full transition into the first vowel. The primary fit also "
                "preserves the energy in two frequency bands during three adjacent 20 ms intervals "
                "around the first phone peak. The original pitch and excitation are unchanged."
            )
    return {
        "schema": 1,
        "date": date,
        "title": title,
        "scope": "Original Talker frames through scheduled E2 and HiFT, pinned default voice, 24 kHz mono PCM16.",
        "summary": f"{len(examples)} scripts and variants. {prof['clips']} distinct plain readings contributed {prof['windows'][0]['pcm_40ms']['pairs']} different-first-word pairs. {intervention}",
        "sources": sources,
        "metrics": metrics,
        "registered_decision": ptr("passes"),
        "setup": setup,
        "arms": {"baseline": "Original Talker", "candidate": "Experiment"},
        "audio": {
            "selection": "Complete recordings in registered order, at original level. The exact zero control is counted separately.",
            "examples": examples,
        },
        "method": [
            method,
            "Review each word clock and listen for altered consonants and unintended sounds before or after speech.",
            "Only recordings with a supported first and final word can contribute to the trailing activity comparison.",
        ],
        "qualifications": [
            {
                "name": "Scope",
                "detail": "Previously opened diagnostic scripts. Live devices, independent voices and blind ratings remain unverified.",
            }
        ],
    }


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    for field in ("decision-sha256", "date", "hardware"):
        parser.add_argument("--" + field, required=True)
    args = parser.parse_args()
    manifest = args.root / "manifest.json"
    spec = prepare(args.root, args.decision_sha256, args.date, args.hardware)
    with manifest.open("x") as output:
        json.dump(spec, output, indent=2, ensure_ascii=False)
    build(manifest, args.root / "report", args.root)
