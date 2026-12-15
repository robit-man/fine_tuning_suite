"""Render independent free-speech panels with a pinned punctuation advance fit."""

from argparse import ArgumentParser
from pathlib import Path

from audit_opening_breath import read_pinned
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import capture_targets, read_panel


ARMS = {"stock": 0., "zero": 0., "candidate": 1.}


def main(args):
    audit = read_pinned(args.audit, args.audit_sha256)
    fit = read_pinned(args.fit, args.fit_sha256)
    if (_verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]
            or fit["voice_sha256"] != audit["conditioning"]["sha256"]):
        raise ValueError("The free speech screen requires the pinned original Talker and voice")
    verify_speech_assets(args.model, audit)
    strength = ARMS[args.arm]
    identity = {"arm": args.arm, "strength": strength, "model": audit["model"],
                "voice_sha256": fit["voice_sha256"], "upstream_commit": audit["source_revision"],
                "panel_sha256": args.panel_sha256, "punctuation_fit_sha256": args.fit_sha256}
    panel = read_panel(args.panel, args.panel_sha256)
    capture_targets(upstream=args.upstream, model_dir=args.model, output=args.out, panel=panel,
                    seed=20261215, lease_gpu=args.gpu, memory_mib=args.memory_mib, identity=identity,
                    max_audio_hours=1., resume=args.resume, track_cursors=True, track_advance=True,
                    independent_render_phase=True, punctuation_fit=fit if args.arm != "stock" else None,
                    punctuation_strength=strength)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("audit", "fit", "model", "upstream", "panel", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("audit-sha256", "fit-sha256", "panel-sha256", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--resume", action="store_true")
    main(parser.parse_args())
