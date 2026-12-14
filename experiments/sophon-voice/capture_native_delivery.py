"""Render frozen native Talker speech with a learned whole-utterance condition."""

import argparse
from hashlib import sha256 as digest
import json
import math
from pathlib import Path

from safetensors.torch import load_file
import torch

from hift_reference_oracle import verify
from training_suite.training.sophon_voice.affect_strength import apply_strength
from training_suite.training.sophon_voice.audit import _verified_sources, verify_speech_assets
from training_suite.training.sophon_voice.latent_targets import capture_targets, read_panel


def run(args):
    verify(args.audit, args.audit_sha256)
    audit = json.loads(args.audit.read_bytes())
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("voice capture must use the original audited Talker source")
    verify_speech_assets(args.model, audit)
    voice = audit["conditioning"]["sha256"]
    panel = read_panel(args.panel, args.panel_sha256)
    identity = {"audit_sha256": args.audit_sha256, "panel_sha256": args.panel_sha256,
                "model": audit["model"], "upstream_commit": audit["source_revision"], "voice_sha256": voice,
                "arm": "stock", "overlay_sha256": None}
    condition = None
    if args.summary is not None:
        verify(args.summary, args.summary_sha256)
        fit = json.loads(args.summary.read_bytes())
        best = fit["best"]
        if (fit["audit_sha256"] != args.audit_sha256 or fit["voice_sha256"] != voice or best is None
                or args.style not in fit["styles"]):
            raise ValueError("the learned condition does not match the audited voice or selected style")
        checkpoint = args.summary.parent / "conditions.safetensors"
        verify(checkpoint, best["condition_sha256"])
        tensors = load_file(checkpoint)
        vectors = tensors["global_condition"]
        curvature = tensors.get("strength_curvature")
        width = audit["representation"]["talker_hidden_width"]
        if vectors.shape != (len(fit["styles"]), width) or not torch.isfinite(vectors).all():
            raise ValueError("unexpected native delivery condition shape or values")
        if bool(fit.get("graded_latent_strengths")) != (curvature is not None):
            raise ValueError("the fitted strength representation differs from the condition tensors")
        if curvature is not None and (curvature.shape != vectors.shape or not torch.isfinite(curvature).all()):
            raise ValueError("unexpected strength curvature shape or values")
        index = fit["styles"].index(args.style)
        condition = apply_strength(vectors[index].float().contiguous(), args.strength,
                                   curvature[index].float().contiguous() if curvature is not None else None)
        identity.update(arm=f"{args.style}-{round(args.strength * 100)}", delivery_style=args.style,
                        delivery_strength=args.strength, overlay_sha256=best["condition_sha256"],
                        delivery_fit_sha256=args.summary_sha256,
                        delivery_condition_sha256=digest(condition.numpy().tobytes()).hexdigest())
    return capture_targets(upstream=args.upstream, model_dir=args.model, output=args.out, panel=panel,
                           seed=args.seed, lease_gpu=args.gpu, memory_mib=args.memory_mib,
                           identity=identity, max_audio_hours=.25, resume=args.resume, track_cursors=True,
                           track_text_memory=True, delivery_condition=condition)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "model", "upstream", "panel", "out"):
        cli.add_argument(f"--{name}", required=True, type=Path)
    for name in ("audit-sha256", "panel-sha256", "gpu"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--memory-mib", required=True, type=int)
    cli.add_argument("--seed", type=int, default=20261206)
    cli.add_argument("--summary", type=Path)
    cli.add_argument("--summary-sha256")
    cli.add_argument("--style")
    cli.add_argument("--strength", type=float, default=1.0)
    cli.add_argument("--resume", action="store_true")
    options = cli.parse_args()
    if bool(options.summary) != bool(options.summary_sha256) or bool(options.summary) != bool(options.style):
        cli.error("supply the fit summary, its digest, and a learned style together")
    if not math.isfinite(options.strength) or not 0 <= options.strength <= 2:
        cli.error("delivery strength must be between zero and two")
    result = run(options)
    if result["completed"] != result["planned"] or result["replay_exact"] != result["planned"]:
        raise SystemExit("native delivery capture or exact replay did not complete")
