"""Prepare verified English voice inputs for a matched native affect transfer test."""

import argparse
from copy import deepcopy
from pathlib import Path

from safetensors.torch import load_file, save_file

from audit_opening_breath import digest, read_pinned, write_json
from qualify_native_affect import cohort
from training_suite.sophon_voice_profiles import VoicePrompt
from training_suite.training.sophon_voice.audit import tensor_inventory, verify_speech_assets
from training_suite.training.sophon_voice.data import transcript_digest


VOICE = Path("voices/chelsie.safetensors")
ENGLISH = ("prompt_mu.en", "prompt_mel.en", "spk.en")


def link_bootstrap_base(view, stock):
    # engine220 imports the original base configuration and tokenizer during startup.
    base = (stock / "base").resolve(strict=True)
    names = ("config.json", "tokenizer.json", "tokenizer_config.json")
    pins = {name: digest(base / name) for name in names}
    (view / "base").symlink_to(base, target_is_directory=True)
    return pins


def eligibility(hold, manifest, profiles):
    development = cohort(hold)
    frozen = [row for rows in hold["cohorts"].values() for row in rows]
    held_scripts = {row["script_sha256"] for row in frozen}
    enrollment_ids = {row["source"]["source_id"] for row in profiles.values()}
    matches = [row for row in manifest["samples"] if row["id"] in enrollment_ids]
    sources = {row["id"]: row for row in matches}
    if (len(profiles) < 2 or len(profiles) != len(enrollment_ids) or len(matches) != len(enrollment_ids)
            or len({row["speaker_id"] for row in sources.values()}) != len(profiles)):
        raise ValueError("Transfer requires distinct enrolled speakers and original source receipts")
    scripts = set()
    for profile in profiles.values():
        original = profile["source"]
        source = sources[original["source_id"]]
        script = transcript_digest(source["text_verbatim"])
        if (script in held_scripts or script in scripts or source["audio"]["sha256"] != original["sha256"]
                or profile["profile_sha256"] != profile["previous_profile_sha256"] or not profile["exact_enrollment_replay"]):
            raise ValueError("The frozen transfer cohort requires exact, nonoverlapping enrollments")
        scripts.add(script)
    return development, sources


def voice_view(folder, model, base_audit, base_pin, profile_path, profile_sha):
    raw = profile_path.read_bytes()
    if digest(profile_path) != profile_sha:
        raise ValueError("The reproduced voice profile changed")
    voice = VoicePrompt.from_baked_payload(raw)
    main = folder / "model"
    main.mkdir(parents=True)
    bootstrap = link_bootstrap_base(main, model)
    for name in base_audit["assets"]:
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Audited model assets must be relative to the model view")
        destination = main / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if relative != VOICE:
            destination.symlink_to((model / relative).resolve(strict=True))
    baked = main / VOICE
    tensors = load_file(model / VOICE)
    changed = dict(zip(ENGLISH, (voice.mu, voice.mel, voice.speaker), strict=True))
    if any(name not in tensors or tensors[name].shape != value.shape or tensors[name].dtype != value.dtype
           for name, value in changed.items()):
        raise ValueError("The original English conditioning ABI does not match the enrolled voice")
    save_file({**tensors, **changed}, baked)
    baked.chmod(0o600)
    baked_sha = digest(baked)
    audit = deepcopy(base_audit)
    inventory = tensor_inventory(baked)
    audit["assets"][VOICE.as_posix()].update(sha256=baked_sha, size=baked.stat().st_size, tensors=inventory)
    audit["conditioning"] = {"sha256": baked_sha, "tensors": inventory}
    audit["scope"] = "Original native model with a verified English enrollment applied to its acoustic conditioning."
    audit["voice_transfer"] = {"parent_audit_sha256": base_pin, "enrolled_profile_sha256": profile_sha,
                               "english_tensors": list(ENGLISH), "bootstrap_base_sha256": bootstrap}
    verify_speech_assets(main, audit)
    audit_path = folder / "audit.json"
    write_json(audit_path, audit)
    return {"model": str(main), "audit": str(audit_path), "audit_sha256": digest(audit_path), "voice_sha256": baked_sha}


def prepare(args):
    hold = read_pinned(args.hold, args.hold_sha256)
    inventory = read_pinned(args.corpus, args.corpus_sha256)
    enrollment = read_pinned(args.enrollment, args.enrollment_sha256)
    base = read_pinned(args.audit, args.audit_sha256)
    profiles = enrollment["voices"]
    held, sources = eligibility(hold, inventory, profiles)
    verify_speech_assets(args.model, base)
    write_json(args.out / "panel.json", [[identity, "en", row["text"]] for identity, row in held.items()])
    write_json(args.out / "registration.json", {
        "scope": "Matched original Talker component transfer on the frozen development scripts",
        "access_requires": "A sealed passing native development decision for the identical condition",
        "hold": str(args.hold), "hold_sha256": args.hold_sha256, "enrollment_sha256": args.enrollment_sha256,
        "corpus_sha256": args.corpus_sha256, "styles": hold["styles"], "levels_percent": hold["levels_percent"],
        "seed": hold["seed"], "panel_sha256": digest(args.out / "panel.json"), "per_voice": hold["per_cohort"],
        "base_audit_sha256": args.audit_sha256, "minimum_adjacent_strength_order": hold["minimum_adjacent_strength_order"],
        "max_word_error_increase_pp": hold["max_word_error_increase_pp"],
        "voices": {"stock": {"model": str(args.model), "audit": str(args.audit), "audit_sha256": args.audit_sha256,
                            "voice_sha256": base["conditioning"]["sha256"]},
                   **{key: {**voice_view(args.out / key, args.model, base, args.audit_sha256,
                                         Path(profile["profile"]), profile["profile_sha256"]),
                            "speaker": sources[profile["source"]["source_id"]]["speaker_id"],
                            "enrollment_source_sha256": profile["source"]["sha256"]}
                      for key, profile in profiles.items()}},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "model", "audit", "enrollment", "hold", "corpus"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("audit", "enrollment", "hold", "corpus"):
        parser.add_argument(f"--{name}-sha256", required=True)
    args = parser.parse_args()
    prepare(args)
