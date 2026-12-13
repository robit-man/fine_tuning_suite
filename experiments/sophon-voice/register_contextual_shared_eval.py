"""Freeze a shared Talker development comparison before checkpoint selection."""

from argparse import ArgumentParser
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from fit_shared_talker import read_rehearsal
from training_suite.sophon_speech import MARKUP
from training_suite.training.sophon_voice.data import transcript_digest
from training_suite.training.sophon_voice.latent_targets import read_panel


def identity(text):
    return transcript_digest(MARKUP.sub("", text))


def registered_source(entry):
    return read_pinned(Path(entry["path"]), entry["sha256"])


def contextual_inputs(registration):
    inputs = registration["inputs"]
    contextual = registered_source(inputs["contextual"])
    stock_path = Path(inputs["contextual"]["path"]).parent / "latent" / "summary.json"
    stock = read_pinned(stock_path, contextual["native_summary_sha256"])
    native = {row["id"]: row for row in stock["rows"]}
    cases = {case["id"]: case for case in contextual["cases"]}
    for identifier, case in cases.items():
        if case["transcript_sha256"] != identity(native[identifier]["tagged_text"]):
            raise ValueError(f"Contextual text changed for {identifier}")

    rehearsal = inputs["rehearsal"]
    captures = read_rehearsal(Path(rehearsal["path"]), rehearsal["sha256"],
                              registered_source(inputs["audit"]), registered_source(inputs["broad_split"]))
    covered = {identity(row["tagged_text"]) for pool in captures.values()
               for partition in pool["groups"].values() for row in partition}
    used = registration["partitions"]["train"] + registration["partitions"]["validation"]
    covered.update(cases[identifier]["transcript_sha256"] for identifier in used)
    held = registration["partitions"]["held-words"]
    if covered.intersection(cases[identifier]["transcript_sha256"] for identifier in held):
        raise ValueError("Held pronunciation transcripts overlap rehearsed or fitted speech")
    return covered, [(cases[identifier], native[identifier]) for identifier in held]


def add_retention_panel(path, panel_pin, cohorts_pin, prefix, used, rows, cohorts, sources, exclusions):
    source_panel = {row[0]: row[1:] for row in read_panel(path, panel_pin)}
    source_cohorts = read_pinned(path.with_name("cohorts.json"), cohorts_pin)
    if source_cohorts["panel_sha256"] != panel_pin:
        raise ValueError(f"Retention cohort points to a different panel: {path}")
    narration = source_cohorts["development_lexical_ids"]
    families = source_cohorts["delivery_controls"]
    controls = [entry["id"] for group in families.values() for entry in group]
    if (set(narration + controls) != source_panel.keys() or len(narration + controls) != len(source_panel)
            or set(controls) != set(source_cohorts["fixed_word_playback_ids"])):
        raise ValueError(f"Retention cohorts do not cover their source panel exactly once: {path}")

    def include(ids):
        identities = {identity(source_panel[identifier][1]) for identifier in ids}
        overlap = used.intersection(identities)
        keys = [f"{prefix}-{identifier}" for identifier in ids]
        if overlap:
            exclusions.append({"cases": keys, "overlapping_transcript_sha256": sorted(overlap)})
            return []
        used.update(identities)
        for key, identifier in zip(keys, ids, strict=True):
            rows.append([key, *source_panel[identifier]])
            sources[key] = {"panel": str(path), "id": identifier}
        return keys

    for identifier in narration:
        added = include([identifier])
        cohorts["development_lexical_ids"].extend(added)
        for key in added:
            cohorts["speaker_sources"][key] = source_cohorts["speaker_sources"][identifier]
    for family, group in families.items():
        ids = [entry["id"] for entry in group]
        added = include(ids)
        if added:
            name = f"{prefix}-{family}"
            cohorts["fixed_word_playback_ids"].extend(added)
            cohorts["delivery_controls"][name] = [
                {**entry, "id": key} for key, entry in zip(added, group, strict=True)]
            cohorts["listener_cues"][name] = source_cohorts["listener_cues"][family]


def register(args):
    registration = read_pinned(args.fit_registration, args.fit_registration_sha256)
    used, held = contextual_inputs(registration)
    rows, sources, exclusions = [], {}, []
    cohorts = {"arms": ["stock", "candidate"], "development_lexical_ids": [], "fixed_word_playback_ids": [],
               "delivery_controls": {}, "speaker_sources": {}, "listener_cues": {}, "contextual_holdouts": {}}
    for case, native in held:
        key = f"held-{case['id']}"
        rows.append([key, native["language"], native["tagged_text"]])
        cohorts["contextual_holdouts"][key] = {
            name: case[name] for name in ("id", "human_case", "reader", "focus", "role", "transcript_sha256")}
        used.add(case["transcript_sha256"])
    for name, spec in zip(("original", "extended"), args.retention, strict=True):
        path, panel_pin, cohorts_pin = spec
        add_retention_panel(Path(path).resolve(), panel_pin, cohorts_pin, name, used,
                            rows, cohorts, sources, exclusions)
    if not all(cohorts[key] for key in ("development_lexical_ids", "fixed_word_playback_ids", "contextual_holdouts")):
        raise ValueError("Frozen comparison requires retained clips for all three cohorts")
    args.out.mkdir(mode=0o700)
    panel = args.out / "panel.json"
    write_json(panel, rows)
    panel_pin = digest(panel)
    read_panel(panel, panel_pin)
    cohort_path = args.out / "cohorts.json"
    write_json(cohort_path, {**cohorts, "panel_sha256": panel_pin})
    write_json(args.out / "registration.json", {
        "scope": "Matched original Talker development comparison with a shared pronunciation projection",
        "fit_registration": {"path": str(args.fit_registration.resolve()), "sha256": args.fit_registration_sha256},
        "retention_inputs": [{"path": str(Path(path).resolve()), "panel_sha256": panel_pin, "cohorts_sha256": cohorts_pin}
                             for path, panel_pin, cohorts_pin in args.retention],
        "panel_sha256": panel_pin, "cohorts_sha256": digest(cohort_path), "script_sha256": digest(Path(__file__)),
        "sources": sources, "excluded": exclusions, "seed": 20261210,
        "counts": {"narration": len(cohorts["development_lexical_ids"]),
                   "delivery": len(cohorts["fixed_word_playback_ids"]),
                   "delivery_families": len(cohorts["delivery_controls"]), "held": len(held), "total": len(rows)},
        "checks": [
            "Capture both arms in the same order on the original native path and require every exact replay.",
            "Count full pronunciation pairs with the same CTC and Whisper word clocks and shared phone teacher.",
            "Preserve exact local words on held pronunciations and report each direction separately.",
            "Use the existing broad retention guard on both cohorts for word edits, baked-voice cosine and stalls.",
            "Report the full acoustic delivery curves for every registered family and retain audio for listening.",
        ],
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--fit-registration", type=Path, required=True)
    parser.add_argument("--fit-registration-sha256", required=True)
    parser.add_argument("--retention", action="append", nargs=3, required=True,
                        metavar=("PANEL", "PANEL_SHA256", "COHORTS_SHA256"))
    parser.add_argument("--out", type=Path, required=True)
    register(parser.parse_args())
