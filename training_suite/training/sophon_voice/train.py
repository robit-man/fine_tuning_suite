"""Entrypoint for the versioned Sophon voice qualification pipeline."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from training_suite.training.sophon_voice.audit import audit_speech, sha256, write_audit


def _resolved(config_path: Path, value: str) -> Path:
    return (config_path.parent / value).resolve(strict=True)


def _read_config(path: Path) -> tuple[Path, dict]:
    import yaml

    path = path.resolve(strict=True)
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("schema") != "robit.sophon-voice-run.v1":
        raise ValueError("expected a Sophon voice run configuration")
    return path, config


def _audit(config_path, config):
    source = config["audit"]
    return audit_speech(
        upstream=_resolved(config_path, source["upstream"]), revision=source["revision"],
        snapshot=_resolved(config_path, source["snapshot"]),
        source_manifest=_resolved(config_path, source["source_manifest"]),
        source_manifest_sha256=source["source_manifest_sha256"],
        voice=_resolved(config_path, source["voice"]), voice_sha256=source["voice_sha256"],
    )


def _audit_from_args(args) -> None:
    report = _audit(*_read_config(args.config))
    if args.dry_run:
        print(f"Verified {len(report['assets'])} assets at {report['model']['revision']}")
    else:
        write_audit(args.output, report)


def _targets_from_args(args) -> None:
    from training_suite.training.sophon_voice.latent_targets import capture_targets, read_panel

    path, config = _read_config(args.config)
    report = _audit(path, config)
    settings = config["native_targets"]
    options = config["audit"]
    model_dir = _resolved(path, settings["model_dir"])
    model_files = {name: entry["sha256"] for name, entry in report["assets"].items()}
    model_files["voices/chelsie.safetensors"] = report["conditioning"]["sha256"]
    if any(sha256(model_dir / name) != digest for name, digest in model_files.items()):
        raise ValueError("native target capture layout differs from the source audit")
    panel = read_panel(args.manifest, settings["panel_sha256"])
    if not math.isfinite(args.max_audio_hours) or not 0 < args.max_audio_hours <= 20:
        raise ValueError("the native target bootstrap requires a positive audio budget of at most 20 hours")
    if args.dry_run:
        print(f"Verified {len(panel)} capture cases and their original Talker, decoder, and voice")
        return
    capture_targets(
        upstream=_resolved(path, options["upstream"]), model_dir=model_dir,
        output=args.output, panel=panel, seed=args.seed, lease_gpu=settings["gpu_uuid"],
        memory_mib=settings["memory_mib"], max_audio_hours=args.max_audio_hours, resume=args.resume,
        track_cursors=args.track_cursors, track_text_memory=args.track_text_memory,
        identity={"config_sha256": sha256(path), "manifest_sha256": settings["panel_sha256"],
                  "model": report["model"], "upstream_commit": report["source_revision"],
                  "voice_sha256": model_files["voices/chelsie.safetensors"]},
    )


def _baseline_from_args(args) -> None:
    from training_suite.evals.sophon_voice import capture_worker
    from training_suite.training.sophon_voice.latent_targets import read_panel

    _, config = _read_config(args.config)
    panel = read_panel(args.manifest, config["baseline"]["panel_sha256"])
    if args.dry_run:
        print(f"Verified {len(panel)} matched native speech baseline cases")
    else:
        capture_worker(args.worker, panel, args.output, args.arm)


def _evaluate_from_args(args) -> None:
    from training_suite.evals.sophon_voice import build_listening_packet, read_captures
    from training_suite.training.sophon_voice.latent_targets import read_panel

    _, config = _read_config(args.config)
    panel = read_panel(args.manifest, config["baseline"]["panel_sha256"])
    if args.dry_run:
        for arm in (args.reference, args.candidate):
            if set(read_captures(arm)) != {row[0] for row in panel}:
                raise ValueError("speech capture ledger differs from the matched panel")
        print(f"Verified both listening arms for {len(panel)} cases")
    else:
        build_listening_packet(args.reference, args.candidate, panel, args.output, args.seed)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="command", required=True)
    audit = stages.add_parser("audit", help="Verify source, weights, and the speech tensor layout")
    audit.add_argument("--config", type=Path, required=True)
    audit.add_argument("--output", type=Path)
    audit.add_argument("--dry-run", action="store_true")
    audit.set_defaults(run=_audit_from_args)
    targets = stages.add_parser("targets", help="Capture or resume native-generated latent and waveform pairs")
    targets.add_argument("--config", type=Path, required=True)
    targets.add_argument("--manifest", type=Path, required=True)
    targets.add_argument("--output", type=Path)
    targets.add_argument("--seed", type=int, default=42)
    targets.add_argument("--max-audio-hours", type=float, default=1)
    targets.add_argument("--dry-run", action="store_true")
    targets.add_argument("--resume", action="store_true")
    targets.add_argument("--track-cursors", action="store_true", help="Record native token IDs, register and pre-step text cursors")
    targets.add_argument("--track-text-memory", action="store_true", help="Also retain native text and cue conditioning for rehearsal")
    targets.set_defaults(run=_targets_from_args)
    baseline = stages.add_parser("baseline", help="Capture a pinned panel from a scoped original Talker worker")
    baseline.add_argument("--worker", required=True)
    baseline.add_argument("--arm", required=True)
    baseline.set_defaults(run=_baseline_from_args)
    evaluate = stages.add_parser("evaluate", help="Verify matched captures and build the blind listening packet")
    evaluate.add_argument("--reference", type=Path, required=True)
    evaluate.add_argument("--candidate", type=Path, required=True)
    evaluate.add_argument("--seed", type=int, default=42)
    evaluate.set_defaults(run=_evaluate_from_args)
    for stage in (baseline, evaluate):
        stage.add_argument("--config", type=Path, required=True)
        stage.add_argument("--manifest", type=Path, required=True)
        stage.add_argument("--output", type=Path)
        stage.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.output is None and not args.dry_run:
        parser.error(f"{args.command} requires --output or --dry-run")
    try:
        args.run(args)
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Sophon voice {args.command}: {error}\n")


if __name__ == "__main__":
    main()
