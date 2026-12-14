"""Bind an independently admitted human panel to the frozen prompted Talker profiles."""

from argparse import ArgumentParser
from pathlib import Path
from shutil import copyfile

from audit_opening_breath import digest, read_pinned, write_json
from fit_paired_whisper_mel import verified_file
from fit_whisper_phone_aligned_mels import read_manifest
from training_suite.training.sophon_voice.data import transcript_digest
from training_suite.training.sophon_voice.latent_targets import read_panel


def projection_candidate(source, development, holdout, registered):
    lock_path = source / "candidate-lock.json"
    lock = read_manifest(lock_path, source / "candidate-lock.sha256")
    prior = lock["previous_disjoint_panel"]
    prior_scripts = {row["script_sha256"] for row in read_pinned(Path(prior["path"]), prior["sha256"])["selected"]}
    if (lock["supplemental_source_registration"]["sha256"] != digest(source / "fresh-registration.json")
            or prior["sha256"] != holdout["prior_independent_registration_sha256"]
            or registered.keys() & prior_scripts):
        raise ValueError("Use the unopened source registration named in the candidate lock")

    def development_receipt(key, filename):
        pin = lock[key]
        path = development / filename
        if path.resolve() != Path(pin["path"]).resolve():
            raise ValueError(f"The candidate lock names a different {filename}")
        return read_pinned(path, pin["sha256"])

    plan = development_receipt("development_projection_registration", "projection-registration.json")
    score = development_receipt("development_waveform_score", "prompted-decision.json")
    identity = development_receipt("development_speaker_score", "identity-development.json")
    paired = development_receipt("development_paired_comparison", "paired-comparison.json")
    profile_pin = lock["spectral_profile"]
    profile = read_pinned(Path(profile_pin["path"]), profile_pin["sha256"])
    strengths = [profile["strengths"][name] for name in ("stock", "half", "unit")]
    preflight_path = development / "projection-preflight.json"
    preflight = read_pinned(preflight_path, plan["numerical_preflight_sha256"])
    if (lock["native_arms"] != ["stock", "existing_half", "existing_full", "projected_norm_half", "projected_norm_full"]
            or lock["basis"]["sha256"] != plan["speaker_axes_sha256"]
            or digest(Path(lock["basis"]["path"])) != plan["speaker_axes_sha256"]
            or plan["spectral_profile_sha256"] != profile_pin["sha256"]
            or plan["profile_strengths"] != strengths or lock["strengths"] != strengths
            or lock["cap"] != plan["norm_match_cap"] or lock["gates"] != profile["gates"]
            or score["gates"] != profile["gates"] or score["registration_sha256"] != plan["source_registration_sha256"]
            or score["cohort"] != "development" or not score["decisions"]["projected_norm"]["development_pass"]
            or identity["render_sha256"] != score["render_sha256"]
            or paired["waveform_decision_sha256"] != lock["development_waveform_score"]["sha256"]
            or paired["identity_sha256"] != lock["development_speaker_score"]["sha256"]
            or paired["comparison"]["projected_norm"]["full"]["clone_cosine_difference"]["median"] <= 0
            or preflight["checks"] != 4 * score["prompts"]):
        raise ValueError("The frozen projection must match the passing development fit, waveforms and speaker comparison")
    fitted_texts = {transcript_digest(row["text"]) for row in score["rows"]}
    if registered.keys() & fitted_texts:
        raise ValueError("Development scripts cannot enter supplemental qualification")
    registration = {
        "scope": lock["scope"], "candidate_lock_sha256": digest(lock_path),
        "development_score_sha256": lock["development_waveform_score"]["sha256"],
        "profile_sha256": profile_pin["sha256"], "native_arms": lock["native_arms"],
        "clone_delta_minimum": lock["paired_median_enrollment_delta_from_stock_minimum"],
    }
    return registration, profile_pin, lock_path


def prepare(source, development, fitting, out, *, projection=False):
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
    fold = None
    if projection:
        candidate, profile_pin, lock_path = projection_candidate(source, development, holdout, registered)
    else:
        profile_pin = holdout["profile"]
        profile = read_pinned(Path(profile_pin["path"]), profile_pin["sha256"])
        development_score = read_manifest(development / "prompted-decision.json", development / "score-evidence.sha256")
        if (holdout["development_decision_sha256"] != digest(development / "prompted-decision.json")
                or holdout["gates"] != profile["gates"]
                or not all(development_score["decisions"][arm]["development_pass"] for arm in ("existing", "student"))):
            raise ValueError("Both profiles must pass under the frozen development plan before opening the panel")
        student = holdout["student"]
        fold = student["fold"]
        fit_path = fitting / "fit/fit.json"
        fit = read_manifest(fit_path, fitting / "fit-evidence.sha256")
        checkpoint = fit["folds"][fold]["checkpoint"]
        checkpoint_path = verified_file(fitting / "fit", checkpoint["file"], checkpoint["sha256"])
        if (checkpoint_path != Path(student["path"]).resolve() or checkpoint["sha256"] != student["sha256"]
                or fold != min(fit["folds"], key=lambda key: (-len(fit["folds"][key]["training"]), key))):
            raise ValueError("Use the same student selected before independent synthesis")
        candidate = {
            "scope": "Original Talker prompted whisper on newly held readers and scripts",
            "development_score_sha256": holdout["development_decision_sha256"],
            "student_fit_sha256": digest(fit_path), "student_checkpoint_sha256": checkpoint["sha256"],
            "profile_sha256": profile_pin["sha256"], "native_arms": holdout["native_arms"],
        }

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
                      "fold": fold, "reference": reference})
    if {row["actor"] for row in cases} != set(holdout["held_readers"]) or len({row["id"] for row in cases}) != len(cases):
        raise ValueError("Both held readers and every admitted case must be retained")

    out.mkdir(mode=0o700, parents=True)
    panel = out / "panel.json"
    write_json(panel, [[row["id"], "en", row["text"]] for row in cases])
    read_panel(panel, digest(panel))
    write_json(out / "registration.json", {
        **candidate, "cohort": "independent",
        "source_registration_sha256": digest(source / "fresh-registration.json"), "admission_sha256": digest(admission_path),
        "panel_sha256": digest(panel), "source_pairs": len(pairs), "prescreen_registered_pairs": len(registered),
        "admitted_readers": admission["admitted_speakers"], "cases": cases,
    })
    (out / "profile.txt").write_text(profile_pin["path"] + "\n")
    if projection:
        copyfile(lock_path, out / "projection-registration.json")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("source", "development", "fitting", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--projection", action="store_true", help="Use the sealed norm-matched projection candidate")
    args = parser.parse_args()
    prepare(args.source, args.development, args.fitting, args.out, projection=args.projection)
