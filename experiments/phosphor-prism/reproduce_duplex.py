"""Verify a clean, relocatable duplex bundle and rebuild the 9B projector.

The original data and checkpoints are separate inputs. Nothing is downloaded,
trained or played by this verifier. Use the scoped reference runners for replay.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / "DUPLEX_GRAFT_LOCK.json").read_text())
PRISM = "Phosphor-Prism"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(path, expected):
    if digest(path) != expected:
        raise ValueError(f"Unregistered bytes in {path}")


def check_panel(path):
    evidence = LOCK["evaluation"]
    verify(path, evidence["panel_sha256"])
    rows = json.loads(path.read_text())
    if len({row["id"] for row in rows}) != evidence["cases"]:
        raise ValueError("Wrong case count")
    for row in rows:
        for clip in [row.get("initial", row), *([row["followup"]] if "followup" in row else [])]:
            verify(path.parent / clip["pcm"], clip["sha256"])


def check_bundle(root, variant):
    model = LOCK[variant]
    for name, sha in model["files"].items():
        verify(root / name, sha)
    for name, sha in LOCK["speech"].items():
        verify(root / name, sha)
    if variant == "Phosphor":
        verify(root / "backplane/model-q4_k_m.gguf", model["trunk_sha256"])
        return
    verify(root / "qwen4/model.safetensors.index.json", model["model_index_sha256"])
    for name, sha in model["model_shards"].items():
        verify(root / "qwen4" / name, sha)
    verify(root / "omni/model-00001-of-00015.safetensors", model["donor_sha256"])
    profile = json.loads((root / "profile.json").read_text())
    if profile != model["profile"]:
        raise ValueError("Prism profile differs from the registered portable template")


def export_9b(root, vision, donor, output):
    from training_suite.models.audio_bridge_projector import build_audio_bridge_projector

    model = LOCK["Phosphor"]
    verify(vision, model["vision_sha256"])
    verify(donor, model["donor_sha256"])
    checkpoint = root / "training/duplex"
    for name in ("bridge.safetensors", "bridge_config.json"):
        verify(checkpoint / name, model["files"][f"training/duplex/{name}"])
    report = build_audio_bridge_projector(
        base_projector_gguf=vision, omni_projector_gguf=donor,
        bridge_checkpoint=checkpoint, out_gguf=output, target_name=model["export_name"])
    if report["sha256"] != model["files"]["backplane/mmproj-bf16.gguf"]:
        raise ValueError("Rebuilt GGUF differs from the measured projector")
    print("Rebuilt 9B projector", report["sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("phosphor", "prism", "voice", "panel", "paired", "manifest", "vision", "donor", "rebuild"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if not any(vars(args).values()):
        parser.error("Supply a bundle, input or replay receipt to verify")
    for root, variant in ((args.phosphor, "Phosphor"), (args.prism, PRISM)):
        if root:
            check_bundle(root, variant)
            print("Verified", variant)
    if args.voice:
        for name in ("model.safetensors", "config.json"):
            verify(args.voice / name, LOCK["speech"]["speech/e2/" + name])
        print("Verified Phosphor Voice")
    if args.panel:
        check_panel(args.panel)
        print("Verified all 18 registrations and their follow-ups")
    if args.paired:
        verify(args.paired, LOCK["evaluation"]["paired_sha256"])
        print("Verified the six-arm receipt")
    if args.manifest:
        verify(args.manifest, LOCK["training"]["manifest_sha256"])
        print("Verified the screened training manifest")
    if args.rebuild:
        if not (args.phosphor and args.vision and args.donor):
            parser.error("Rebuilding requires --phosphor, --vision and --donor")
        export_9b(args.phosphor, args.vision, args.donor, args.rebuild)


if __name__ == "__main__":
    main()
