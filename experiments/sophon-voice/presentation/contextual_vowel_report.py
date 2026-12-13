"""Prepare the scored engineering report for independent-reader vowel replays."""

from argparse import ArgumentParser
from datetime import UTC, datetime
from pathlib import Path

from audit_opening_breath import digest, write_json
from score_contextual_phone_replay import ARMS
from score_contextual_shared_eval import pinned

LABELS = {"stock": "Original Talker", "word-aligned": "Word alignment", "phone-aligned": "Phone alignment"}


def metrics(decision):
    rows = []
    for arm in ARMS[1:]:
        fields = [("Supported readings", "Intended phone hypothesis on both word clocks", "supported_readings", "recordings"),
                  ("Families with both readings", "At least one supported recording of each role", "complete_families", "families")]
        for clock in ("ctc", "whisper"):
            fields.extend([(f"{clock.upper()} word edits", "Full transcript alignment", f"lexical/{clock}/word_edits", "reference_words"),
                           (f"{clock.upper()} exact nearby words", "Focus word and its neighbors",
                            f"lexical/{clock}/exact_local_words", "recordings")])
        for title, detail, numerator, denominator in fields:
            row = {"group": LABELS[arm], "name": title, "detail": detail}
            for column, name in (("baseline", "stock"), ("candidate", arm)):
                row[column] = {part: {"source": "decision", "pointer": f"/outcomes/{name}/{key}"}
                               for part, key in (("value", numerator), ("denominator", denominator))}
            rows.append(row)
    if any(set(decision["outcomes"][arm]) != set(decision["outcomes"]["stock"]) for arm in ARMS):
        raise ValueError("All replay arms need the same measured denominator fields")
    return rows


def prepare(replay, root, output):
    decision_path = replay / "comparison.json"
    render_path = replay / "render/manifest.json"
    decision = pinned(decision_path, replay / "comparison.sha256")
    renders = pinned(render_path, replay / "render.sha256")
    plan = pinned(replay / "plan.json", replay / "plan.sha256")
    catalog = replay / "catalog"
    registration = pinned(catalog / "registration.json", catalog / "acoustic-capture.sha256")
    whisper_path = catalog / "whisper.json"
    whisper = pinned(whisper_path, catalog / "acoustic-capture.sha256")
    if ("family_results" not in decision or len(renders["rows"]) != decision["outcomes"]["stock"]["recordings"]
            or renders["plan_sha256"] != digest(replay / "plan.json")
            or registration["manifest_sha256"] != digest(render_path)
            or decision["measurements_sha256"] != digest(replay / "acoustic-results.sha256")
            or [row["id"] for row in renders["rows"]] != [row["id"] for row in plan["rows"]]):
        raise ValueError("The report requires a sealed independent-reader score matching every rendered prompt")
    voices = pinned(replay.parent / "native/source.json", replay.parent / "native-capture.sha256")
    if digest(replay.parent / "native/source.json") != renders["source_sha256"]:
        raise ValueError("The compared waveforms use a different native voice or source")
    cases = {row["case"]: row for row in registration["cases"]}
    rows = {row["id"]: row for row in decision["rows"]}
    transcripts = {row["parent"]: (index, row) for index, row in enumerate(whisper["rows"])}
    expected = {f"{item['id']}-{arm}" for item in plan["rows"] for arm in ARMS}
    if any(index.keys() != expected or len(index) != len(sequence) for index, sequence in (
            (cases, registration["cases"]), (rows, decision["rows"]), (transcripts, whisper["rows"]))):
        raise ValueError("Every original and adjusted reading must appear in the report evidence")
    examples = []
    for item in renders["rows"]:
        key = item["id"]
        tracks = []
        for arm in ARMS:
            case = f"{key}-{arm}"
            result, clip, audio = rows[case], cases[case], item["arms"][arm]
            index, transcript = transcripts[case]
            path = (render_path.parent / audio["file"]).resolve(strict=True)
            checksum = audio["sha256"]
            if (not path.is_relative_to(render_path.parent) or digest(path) != checksum
                    or checksum != clip["sha256"] or checksum != transcript["waveform_sha256"]
                    or result["anchor_case"] != key or result["arm"] != arm):
                raise ValueError(f"Waveform or scoring lineage changed for {case}")
            tracks.append({"label": f"{LABELS[arm]} · {result['consensus'].replace('_', ' ')}",
                           "path": str(path.relative_to(root)), "sha256": checksum,
                           "transcript": {"source": "whisper", "pointer": f"/rows/{index}/transcript"},
                           "transcript_source": "Automatic Whisper transcript"})
        examples.append({"id": key, "reference": cases[f"{key}-stock"]["text_normalized"], "tracks": tracks})
    qualifications = [{"name": LABELS[arm], "detail": ", ".join(
        f"{name.replace('_', ' ')} {'passed' if passed else 'missed'}" for name, passed in decision["checks"][arm].items())}
        for arm in ARMS[1:]]
    sources = {key: {"label": label, "path": str(path.relative_to(root)), "sha256": digest(path)}
               for key, label, path in (("decision", "Paired waveform comparison", decision_path),
                                        ("whisper", "Independent word clock", whisper_path))}
    base, word, phone = (decision["outcomes"][arm]["supported_readings"] for arm in ARMS)
    total = len(examples)
    manifest = {"schema": 1, "title": "Contextual pronunciation replay",
                "date": datetime.now(UTC).date().isoformat(),
                "scope": "Training-only fixed-text decoder replay with the original default-clone Sophon Talker.",
                "summary": f"Both word clocks supported {base} of {total} original readings, {word} with word alignment, "
                           f"and {phone} with phone alignment. Every registered PCM is included.",
                "arms": {"baseline": "Original Talker", "candidate": "Alignment shown"},
                "setup": [{"label": "Default clone digest", "value": voices["voice_sha256"]},
                          {"label": "Original synthesis clock", "value": "24 kHz PCM with the same cadence and continuous decoder detail"},
                          {"label": "Registered cohort", "value": f"{total} original training contexts with three matched renders each"}],
                "sources": sources, "metrics": metrics(decision), "audio": {
                    "selection": "All registered original and adjusted PCM waveforms at their original level.", "examples": examples},
                "qualifications": qualifications,
                "method": ["CTC and Whisper provide separate word clocks for the same acoustic phone teacher.",
                           "Vowel codes were registered from human recordings. Learned generation and listener qualification are separate gates."]}
    write_json(output, manifest)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("replay", "root", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.replay.resolve(), args.root.resolve(), args.out.resolve())
