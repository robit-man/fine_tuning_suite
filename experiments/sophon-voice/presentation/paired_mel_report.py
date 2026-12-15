"""Verify registered acoustic and lexical measurements for a signed mel correction."""

from argparse import ArgumentParser
from pathlib import Path

import replay_paired_mel as replay
import score_paired_mel as score
from audit_opening_breath import digest, read_pinned, write_json
from build_report import build
from score_e2_content import compare

LABELS = {"stock": "Original Talker", "half": "Half strength", "full": "Full strength"}


def summarize(metrics, original, candidate):
    tables = compare(original, candidate)
    if set(tables) != {"en-cues-ctc", "en-cues-whisper"} or any(
        t["takes"] != 32 for t in tables.values()
    ):
        raise ValueError("Missing recognizer results")
    checks = {
        **metrics["checks"],
        "aggregate": all(t["after"] <= t["before"] for t in tables.values()),
        "individual": all(not t["worse"] for t in tables.values()),
    }
    return {
        "words": tables,
        "checks": checks,
        "passed": sum(checks.values()),
        "total": len(checks),
        "passes": all(checks.values()),
    }


def examples(renders, audit, clocks):
    output = []
    for i, (row, observed) in enumerate(
        zip(renders["rows"], audit["rows"], strict=True)
    ):
        key = row["id"]
        if (
            key != observed["id"]
            or Path(key).name != key
            or row["language"] != "en"
            or any(
                row["arms"][name]["sha256"] != row["stock_sha256"]
                for name in ("stock", "zero")
            )
            or any(
                len({item[k] for item in row["arms"].values()}) != 1
                for k in ("pitch", "excitation")
            )
        ):
            raise ValueError("Invalid speech control")
        tracks = []
        for arm, label in LABELS.items():
            case = clocks[arm]["cases"][i]
            src = row["arms"][arm]
            if (
                case["id"] != key
                or case["language"] != "en"
                or case["width"] != 16
                or case["text"] != row["text"]
                or case["stock_sha256"] != row["stock_sha256"]
                or case["samples"] != row["samples"]
                or case["waveform_sha256"] != src["sha256"]
                or src["file"] != f"{key}-{arm}.wav"
            ):
                raise ValueError("Mismatched transcript and recording")
            text = case["results"]
            tracks.append(
                {
                    "label": label,
                    "path": renders["split"] + "/" + src["file"],
                    "sha256": src["sha256"],
                    "transcript_source": "Automatic transcripts",
                    "transcript": "CTC · "
                    + text["ctc"]["transcript"]
                    + " / Whisper · "
                    + text["whisper"]["transcript"],
                }
            )
        marks = ", ".join(
            f"{p['word']} ({p['sample'] / 24000:.2f} s)"
            for p in observed["phones"]
            if p["class"] == "first"
        )
        hint = (
            "Vowel starts near " + marks + "."
            if marks
            else "No supported internal vowel start. Check middle vowels and consonants."
        )
        output.append(
            {"id": key, "reference": row["text"], "direction": hint, "tracks": tracks}
        )
    return output


def verify(args):
    root = args.root
    split = args.split
    sources = {}

    def load(key, path, title, pin):
        sources[key] = {"path": path, "label": title, "sha256": pin}
        return read_pinned(root / path, pin)

    data = load(
        "acoustic", split + "-acoustic.json", "Original-clock PCM", args.acoustic_sha256
    )
    plan = load("plan", "replay-plan.json", "Registered controls", data["plan_sha256"])
    identity = load(
        "identity",
        split + "-identity.json",
        "Enrollment and periodicity",
        args.identity_sha256,
    )
    if identity["renders_sha256"] != data["renders_sha256"] or [
        r["id"] for r in identity["rows"]
    ] != [r["id"] for r in data["rows"]]:
        raise ValueError("Wrong speaker panel")
    renders = load(
        "audio",
        split + "/renders.json",
        "Original Talker replays",
        data["renders_sha256"],
    )
    rec = load(
        "schedule",
        split + "/recognition.json",
        "Recognition panel",
        args.recognition_sha256,
    )
    result = load("transfer", "transfer.json", "Training transfer", plan["transfer"])
    origin = load(
        "transfer-plan",
        "transfer-plan.json",
        "Transfer protocol",
        result["plan_sha256"],
    )
    model = load(
        "fit", origin["model"] + "/fit.json", "Excluded script scores", origin["fit"]
    )
    if (
        data["split"] != split
        or renders["split"] != split
        or len(renders["rows"]) != 32
        or data["code_sha256"] != digest(Path(score.__file__))
        or renders["code_sha256"] != digest(Path(replay.__file__))
        or renders["plan_sha256"] != data["plan_sha256"]
        or not result["passes"]
        or not model["held_out"]["passes"]
        or rec != {**renders, "rows": [{**r, "width": 16} for r in renders["rows"]]}
        or data["arms"] != score.measurements(data["rows"])
    ):
        raise ValueError("Different registration, replay or acoustic verdict")
    if split == "held":
        val = load(
            "validation",
            "validation-summary.json",
            "Prior validation",
            renders["validation_sha256"],
        )
        if (
            not val["passes"]
            or val["split"] != "validation"
            or val["plan_sha256"] != data["plan_sha256"]
        ):
            raise ValueError("Missing validation")
    clocks = {}
    for name, label in LABELS.items():
        c = load(
            name,
            f"{split}/native-{name}/content-score.json",
            label + " word clocks",
            getattr(args, name + "_sha256"),
        )
        if c["arm"] != name or c["source_sha256"] != args.recognition_sha256:
            raise ValueError("Changed recognizer schedule")
        clocks[name] = c
    tracks = examples(renders, data, clocks)
    arms = {
        k: summarize(data["arms"][k], clocks["stock"], clocks[k])
        for k in ("half", "full")
    }
    summary = {
        "passes": all(v["passes"] for v in arms.values()),
        "arms": arms,
        "split": split,
        "plan_sha256": data["plan_sha256"],
        "replay_sha256": renders["code_sha256"],
        "pins": {k: s["sha256"] for k, s in sources.items()},
        "code_sha256": digest(Path(__file__)),
    }
    file = root / (split + "-summary.json")
    if file.exists():
        if read_pinned(file, digest(file)) != summary:
            raise ValueError("Conflicting previous result")
    else:
        write_json(file, summary)
    sources["summary"] = {
        "path": file.name,
        "label": "Combined checks",
        "sha256": digest(file),
    }
    return data, sources, summary, tracks


def manifest(args):
    data, sources, summary, tracks = verify(args)
    metrics = []
    mapped = data["alignment"].get("aligned", 0)
    setup = [
        {"label": "Hardware", "value": args.hardware},
        {
            "label": "Controls",
            "value": "All 32 original and disabled recordings matched byte for byte. All 128 runs retained pitch, excitation and duration.",
        },
        {
            "label": "Phone timing",
            "value": f"{mapped}/32 scripts aligned on stock audio. Both word recognizers cover every script.",
        },
    ]
    for name in ("full", "half"):
        checks = summary["arms"][name]
        missed = [k for k, v in checks["checks"].items() if not v]
        setup.append(
            {
                "label": LABELS[name] + " missed checks",
                "value": ", ".join(missed) or "None",
            }
        )

        def measurement(key, denominator=None, source="acoustic", arm=name):
            def ptr(component):
                return {"source": source, "pointer": f"/arms/{arm}/{component}"}

            return {
                "value": ptr(key),
                **({"denominator": ptr(denominator)} if denominator else {}),
            }

        metrics.append(
            {
                "group": LABELS[name],
                "name": "Acoustics and word retention",
                "detail": "Six acoustic checks and two word checks.",
                "candidate": measurement("passed", "total", "summary"),
                "gate": {"operator": "=", "target": 1, "display": "All eight checks"},
            }
        )
        for key, title in (
            ("first", "Initial vowel"),
            ("later", "Later vowel"),
            ("consonant", "Consonant"),
        ):
            n = data["arms"][name][key]
            value = "median_absolute_db" if key == "consonant" else "median_db"
            detail = (
                "Median absolute change" if key == "consonant" else "Median reduction"
            )
            metrics.append(
                {
                    "group": LABELS[name],
                    "name": title + " contrast",
                    "unit": "dB",
                    "detail": f"{detail} across {n['positions']} positions on {n['scripts']}/32 scripts.",
                    "candidate": measurement(key + "/" + value),
                }
            )
            metrics.append(
                {
                    "group": LABELS[name],
                    "name": title + " reductions",
                    "detail": f"At least 0.5 dB lower. {n['below_minus_half']} positions rose by at least 0.5 dB.",
                    "candidate": measurement(key + "/above_half", key + "/positions"),
                }
            )
        for key, count, title in (
            ("p99_db", "speech_frames", "Speech change at p99"),
            ("worst_loss_db", "active_frames", "Largest active loss"),
        ):
            metrics.append(
                {
                    "group": LABELS[name],
                    "name": title,
                    "unit": "dB",
                    "candidate": measurement(key),
                    "detail": f"150–4,000 Hz across {data['arms'][name][count]:,} frames.",
                }
            )
        for k, title, denominator, unit, description in (
            (
                "enrollment",
                "Default speaker similarity",
                None,
                "",
                "Median CAM++ cosine to the pinned English enrollment over 32 scripts.",
            ),
            (
                "stock_similarity",
                "Similarity to original speech",
                None,
                "",
                "Median CAM++ cosine on 32 corresponding recordings.",
            ),
            (
                "hnr_median_db",
                "Voiced harmonicity",
                None,
                "dB",
                "Median utterance harmonicity over 32 scripts. Higher values can also reflect less breath.",
            ),
            (
                "pitch_jumps_over_three_semitones",
                "Pitch tracker jumps",
                "pitch_jump_opportunities",
                "",
                "Adjacent voiced estimates changing by more than three semitones. The original synthesis pitch signal stayed identical.",
            ),
        ):
            metrics.append(
                {
                    "group": LABELS[name],
                    "name": title,
                    "detail": description,
                    "unit": unit,
                    "baseline": measurement(k, denominator, "identity", "stock"),
                    "candidate": measurement(k, denominator, "identity"),
                }
            )
        for clock in ("ctc", "whisper"):
            field = "en-cues-" + clock
            item = checks["words"][field]
            prefix = "words/" + field + "/"
            detail = (
                "More edits on "
                + (", ".join(item["worse"]) or "no scripts")
                + ". Fewer edits on "
                + (", ".join(item["better"]) or "no scripts")
                + "."
            )
            metrics.append(
                {
                    "group": LABELS[name],
                    "name": ("CTC" if clock == "ctc" else "Whisper") + " edits",
                    "baseline": measurement(
                        prefix + "before", prefix + "reference", "summary"
                    ),
                    "candidate": measurement(
                        prefix + "after", prefix + "reference", "summary"
                    ),
                    "detail": detail,
                }
            )
    return {
        "schema": 1,
        "date": args.date,
        "title": "Phosphor · Vowel contrast · " + args.split,
        "scope": "Pinned default voice. Scheduled replay of original Talker frames through E2 and HiFT at 24 kHz, mono PCM16.",
        "summary": "Compare the same 32 scripts at original, half and full strength. Listen for word-start roughness, changes to consonants and shifts in voice identity.",
        "sources": sources,
        "registered_decision": {"source": "summary", "pointer": "/passes"},
        "metrics": metrics,
        "setup": setup,
        "arms": {"baseline": "Original Talker", "candidate": "Correction"},
        "audio": {
            "selection": "All 96 original-level recordings. The identical disabled control is counted separately.",
            "examples": tracks,
        },
        "method": [
            "The model sees only current and prior mel frames. Pitch and excitation use the original features.",
            "Measure the 4.0–4.5 kHz region against adjacent filters using the original recording’s phone timings. Both vowel groups need at least 16 contributing scripts. Require median reductions of 0.5 dB at full and 0.25 dB at half strength with a larger initial vowel effect at full strength.",
            "Require median absolute consonant change below 0.5 dB, speech change at p99 no higher than 1 dB, and active speech loss no higher than 6 dB.",
            "Both strengths must retain or improve aggregate and per-script word errors on both recognizers.",
        ],
        "qualifications": [
            {
                "name": "Interpretation",
                "detail": "Previously examined English scripts. Spectral change does not establish an audible improvement. Independent listening, other voices, expressive controls and physical devices remain unverified.",
            }
        ],
    }


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--split", choices=("validation", "held"), required=True)
    for name in ("acoustic", "recognition", "identity", *LABELS):
        cli.add_argument("--" + name + "-sha256", required=True)
    cli.add_argument("--hardware", required=True)
    cli.add_argument("--date", required=True)
    args = cli.parse_args()
    spec = manifest(args)
    output = args.root / (args.split + "-manifest.json")
    write_json(output, spec)
    build(output, args.root / (args.split + "-report"), args.root)
