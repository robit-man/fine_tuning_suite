"""Bind a confirmed whisper packet comparison to one verified alternate enrollment."""

from argparse import ArgumentParser
from pathlib import Path
import shutil

from audit_opening_breath import digest, read_pinned, write_json
from prepare_native_voice_transfer import link_bootstrap_base
from training_suite.training.sophon_voice.audit import verify_speech_assets
from training_suite.training.sophon_voice.data import transcript_digest


def prepare(args):
    prior, out = args.previous, args.out
    comparison = read_pinned(prior / "pilot-decision.json", args.comparison_sha256)
    enrollment = read_pinned(args.enrollment / "registration.json", args.enrollment_sha256)
    source = read_pinned(args.enrollment / "enrollment.json", enrollment["enrollment_sha256"])["voices"][args.voice]
    corpus = read_pinned(args.enrollment_corpus, enrollment["corpus_sha256"])
    alternate = enrollment["voices"][args.voice]
    recorded, = (row for row in corpus["samples"] if row["id"] == source["source"]["source_id"])
    if (not comparison["decisions"]["expanded"]["pilot_pass"] or args.voice == "stock"
            or not source["exact_enrollment_replay"] or source["profile_sha256"] != source["previous_profile_sha256"]
            or recorded["speaker_id"] != alternate["speaker"]
            or recorded["audio"]["sha256"] != alternate["enrollment_source_sha256"]):
        raise ValueError("Voice transfer requires the passing packet fit and a disjoint reproduced enrollment")
    audit_path = Path(alternate["audit"])
    audit = read_pinned(audit_path, alternate["audit_sha256"])
    if (audit["voice_transfer"]["parent_audit_sha256"] != enrollment["base_audit_sha256"]
            or audit["voice_transfer"]["enrolled_profile_sha256"] != source["profile_sha256"]
            or audit["conditioning"]["sha256"] != alternate["voice_sha256"]):
        raise ValueError("The alternate native model must preserve the parent Talker and bind the enrolled prompt")
    enrolled_model = Path(alternate["model"])
    model_view = out / "model"
    model_view.mkdir()
    bootstrap = link_bootstrap_base(model_view, Path(enrollment["voices"]["stock"]["model"]))
    for key in ("e2", "talker220", "voices"):
        (model_view / key).symlink_to((enrolled_model / key).resolve(strict=True), target_is_directory=True)
    verify_speech_assets(model_view, audit)

    pin = digest(prior / "panel.json")
    identity = {"enrollment_registration_sha256": args.enrollment_sha256, "source_comparison_sha256": args.comparison_sha256,
                "voice": args.voice, "enrollment_text_sha256": transcript_digest(recorded["text_verbatim"])}
    for name in ("panel.json", "source.json", "human-voicing.json"):
        shutil.copyfile(prior / name, out / name)
    for arm in ("previous", "expanded"):
        path = prior / f"{arm}-registration.json"
        saved = read_pinned(path, digest(path))
        if (saved["panel_sha256"] != pin or saved["native_audit"]["sha256"] != enrollment["base_audit_sha256"]
                or len(saved["cases"]) != comparison["cases"]
                or any(row["text_sha256"] == identity["enrollment_text_sha256"] for row in saved["cases"])):
            raise ValueError("The recorded script panel, model or enrollment independence changed")
        write_json(out / path.name, {**saved,
                   "native_audit": {"path": str(audit_path), "sha256": alternate["audit_sha256"]},
                   "source_inventory": {"path": str(out / "source.json"), "sha256": digest(out / "source.json")},
                   "scope": "Matched whisper packet checkpoint comparison on a separate reproduced English enrollment",
                   "voice_transfer": identity})
    write_json(out / "voice.json", {**alternate, **identity, "model": str(model_view),
                                    "bootstrap_base_sha256": bootstrap})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("previous", "enrollment", "enrollment-corpus", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("enrollment-sha256", "comparison-sha256", "voice"):
        parser.add_argument(f"--{name}", required=True)
    prepare(parser.parse_args())
