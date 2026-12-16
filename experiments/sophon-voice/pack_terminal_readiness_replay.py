"""Bind a terminal readiness fit to the assets for an isolated streaming replay."""

from argparse import ArgumentParser
from pathlib import Path

from audit_opening_breath import read_pinned, write_json


def pack(args):
    fit = read_pinned(args.fit, args.fit_sha256)
    audit = read_pinned(args.audit, args.audit_sha256)
    outcome = read_pinned(args.score / "qualification.json", args.qualification_sha256)
    panel = read_pinned(args.score / "paired-input.json", outcome["source_sha256"]["pairs"])
    tokenizer = audit["assets"]["talker220/tokenizer.json"]["sha256"]
    if (fit["kind"] != "terminal_readiness_v1" or not fit["qualifies_for_native_replay"]
            or fit["voice_sha256"] != audit["conditioning"]["sha256"]
            or fit["tokenizer_sha256"] != tokenizer
            or fit["model"]["width"] != audit["representation"]["native_latent_width"]
            or not outcome["passes_diagnostic"]
            or panel["fit_sha256"] != args.fit_sha256):
        raise ValueError("Use a trained terminal fit, its exact independent replay, and the same original Talker assets")
    write_json(args.out, {
        "schema": "phosphor.talker.terminal-readiness.v1",
        "kind": fit["kind"],
        "scope": "Pinned speech component for local streaming evaluation",
        "base_talker_sha256": audit["assets"]["talker220/model.safetensors"]["sha256"],
        "native_source_revision": audit["source_revision"],
        "voice_sha256": fit["voice_sha256"],
        "tokenizer_sha256": tokenizer,
        "cue_token": fit["cue_token"],
        "model": fit["model"],
        "evidence": {
            "fit_sha256": args.fit_sha256, "audit_sha256": args.audit_sha256,
            "qualification_sha256": args.qualification_sha256, "native_diagnostic_passed": outcome["passes_diagnostic"],
        },
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("fit", "audit", "score", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("fit-sha256", "audit-sha256", "qualification-sha256"):
        cli.add_argument(f"--{name}", required=True)
    pack(cli.parse_args())
