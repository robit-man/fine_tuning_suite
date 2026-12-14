"""Bind an independently admitted human panel to the frozen prompted Talker profiles."""

from argparse import ArgumentParser
from pathlib import Path

from audit_opening_breath import digest, read_pinned, write_json
from fit_paired_whisper_mel import verified_file
from fit_whisper_phone_aligned_mels import read_manifest
from training_suite.training.sophon_voice.data import transcript_digest
from training_suite.training.sophon_voice.latent_targets import read_panel


def prepare(source, development, fitting, out):
    seal = source / "clock-evidence.sha256"
    holdout = read_manifest(source / "fresh-registration.json", seal)
    admission_path = source / "admission.json"
    admission = read_manifest(admission_path, seal)
    registered = {row["script_sha256"]: row for row in holdout["selected"]}
    if len(registered) != holdout["preregistered_pairs"] or admission["split"] != "dev":
        raise ValueError("Use the complete independently reserved script inventory")
    capture_seal = source / "source-evidence.sha256"
    manifest_path, pairs_path = (source / "corpus" / filename for filename in ("manifest.json", "pairs.json"))
    manifest = read_manifest(manifest_path, capture_seal)
    pairs = read_manifest(pairs_path, capture_seal)
    if (manifest["registration_sha256"] != digest(source / "fresh-registration.json")
            or admission["manifest_sha256"] != digest(manifest_path)
            or admission["pairs_sha256"] != digest(pairs_path) or admission["candidates"] != len(pairs)):
        raise ValueError("Admission must be tied to the sealed source-screen denominator")
    if (admission["ctc_sha256"] != digest(source / "ctc/summary.json")
            or admission["whisper_sha256"] != digest(source / "whisper.json")):
        raise ValueError("Admission must use both frozen human source recognitions")
    profile_pin = holdout["profile"]
    profile = read_pinned(Path(profile_pin["path"]), profile_pin["sha256"])
    development_score = read_manifest(development / "prompted-decision.json", development / "score-evidence.sha256")
    if (holdout["development_decision_sha256"] != digest(development / "prompted-decision.json")
            or holdout["gates"] != profile["gates"]
            or not all(development_score["decisions"][arm]["development_pass"] for arm in ("existing", "student"))):
        raise ValueError("Both profiles must pass under the frozen development plan before opening the panel")
    student = holdout["student"]
    fit_path = fitting / "fit/fit.json"
    fit = read_manifest(fit_path, fitting / "fit-evidence.sha256")
    checkpoint = fit["folds"][student["fold"]]["checkpoint"]
    checkpoint_path = verified_file(fitting / "fit", checkpoint["file"], checkpoint["sha256"])
    if (checkpoint_path != Path(student["path"]).resolve() or checkpoint["sha256"] != student["sha256"]
            or student["fold"] != min(fit["folds"], key=lambda key: (-len(fit["folds"][key]["training"]), key))):
        raise ValueError("Use the same student selected before independent synthesis")

    cases = []
    seen = set()
    for row in sorted(admission["rows"], key=lambda entry: entry["id"]):
        script = transcript_digest(row["text"])
        if (script != row["text_sha256"] or script in seen or script not in registered
                or row["actor"] != registered[script]["actor"] or row["style"] != "whisper"):
            raise ValueError(f"Unexpected or duplicated independent script for {row['id']}")
        seen.add(script)
        reference = {}
        for role in ("neutral", "directed"):
            take = row[role]
            audio = verified_file(source / "corpus/audio", take["file"], take["sha256"])
            reference[role] = {"file": str(audio), "sha256": take["sha256"]}
        cases.append({"id": row["id"].replace("_", "-"), "source_case": row["id"], "text": row["text"], "actor": row["actor"],
                      "fold": student["fold"], "reference": reference})
    if {row["actor"] for row in cases} != set(holdout["held_readers"]) or len({row["id"] for row in cases}) != len(cases):
        raise ValueError("Both held readers and every admitted case must be retained")

    out.mkdir(mode=0o700, parents=True)
    panel = out / "panel.json"
    write_json(panel, [[row["id"], "en", row["text"]] for row in cases])
    read_panel(panel, digest(panel))
    write_json(out / "registration.json", {
        "cohort": "independent", "scope": "Original Talker prompted whisper on newly held readers and scripts",
        "source_registration_sha256": digest(source / "fresh-registration.json"), "admission_sha256": digest(admission_path),
        "development_score_sha256": holdout["development_decision_sha256"], "student_fit_sha256": digest(fit_path),
        "student_checkpoint_sha256": checkpoint["sha256"], "profile_sha256": profile_pin["sha256"],
        "panel_sha256": digest(panel), "source_pairs": len(pairs), "prescreen_registered_pairs": len(registered),
        "admitted_readers": admission["admitted_speakers"], "native_arms": holdout["native_arms"], "cases": cases,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("source", "development", "fitting", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    prepare(args.source, args.development, args.fitting, args.out)
