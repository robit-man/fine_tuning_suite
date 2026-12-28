"""Run one pinned 9B or 35B control on the registered duplex panel."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from qualify_native_acoustic_checkpoint import SUITE, digest, run_scoped

PANEL = "553ec41969683addc857c87ad0f0db5153466aee4de584b14ee94f8cd7c2c97a"
VOICE = "dca0af81d8862fe22b42f110341666bd029079446cbf3a1b76e0bdc9b3d40de1"
IDENTITY = {
    "parent-9b": "7e2d6fe7e80c4538e961e592d954d1c47d64e087139db03043741a0238af2c1c",
    "private-9b": "8f9f48787e777265aa2b5a7ccdd4debd01613a8f3517da1a1bce9630ec0dc568",
    "parent-35b": "57091150b608f9af997070417eaa887143619524bd24479c96fe501932b5bec2",
    "private-35b": "76842b772edbb936bea6b68fc056ebe167e96fdb3081fd897648b2e7fd1a5012",
}


def command(args):
    parent = args.arm.startswith("parent")
    prism = args.arm.endswith("35b")
    root = args.runtime
    if parent:
        identity = root / ("prism-managed-backend/profile.json" if prism else "weights/backplane/mmproj-bf16.gguf")
        args.harness = None
    else:
        identity = args.checkpoint
        if not args.harness or not identity:
            raise ValueError("private controls need the exact harness and checkpoint")
        revision = subprocess.check_output(["git", "-C", str(args.harness), "rev-parse", "HEAD"], text=True).strip()
        if revision != "d60337f137b97be5f0002c1888ee4b503e7b764b":
            raise ValueError("unregistered private harness")
    if getattr(args, "portable", False):
        from reproduce_duplex import check_bundle, check_panel
        if args.arm != "private-35b" or identity.name != "profile.json":
            raise ValueError("Portable replay requires the published Prism profile")
        check_bundle(identity.parent, "Phosphor-Prism")
        check_panel(args.panel)
    elif digest(identity) != IDENTITY[args.arm] or digest(args.panel) != PANEL:
        raise ValueError("registered control or panel changed")
    variant = "Phosphor-Prism" if prism else "Phosphor"
    if digest(root / "weights/voice-components" / variant / "speech/voices/chelsie.safetensors") != VOICE:
        raise ValueError("registered voice changed")
    if (root / "current").resolve().name != "0.4.129":
        raise ValueError("installed release changed")
    script = "replay_prism_native_overlap.py" if prism else "replay_streaming_overlap.py"
    cmd = [sys.executable, "-u", str(Path(__file__).with_name(script)), "--runtime", str(root),
           "--panel", str(args.panel), "--out", str(args.out), "--gpu", "{gpu}"]
    if prism:
        source = root / "current" if parent else args.harness
        cmd.extend(["--profile", str(identity), "--harness-source", str(source),
                    "--suite-source", str(SUITE), "--scope-mib", "75000"])
        if not parent:
            cmd.extend(["--native-direct-stream", "--stable-native-prefix", "--reference-recurrent-kernels",
                        "--fused-bf16-experts", "--model-floor", "--resident-experts"])
            if getattr(args, "portable", False):
                cmd.append("--portable")
            for path in args.decoder_kernel_path:
                cmd.extend(["--decoder-kernel-path", str(path.resolve(strict=True))])
    else:
        cmd.extend(["--context", "8192", "--talker-memory-mib", "7600"])
        if parent:
            cmd.append("--released-parent")
        else:
            cmd.extend(["--candidate-projector", str(identity), "--response-version", "native",
                        "--harness-source", str(args.harness), "--suite-source", str(SUITE),
                        "--stream-private-direct", "--model-floor", "--playback-prebuffer-ms", "200"])
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=IDENTITY, required=True)
    parser.add_argument("--check", action="store_true", help="Verify the frozen inputs and print the worker command")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--start-case", help="Restart the replay session at this registered case")
    selection.add_argument("--case", action="append", default=[], help="Retry a registered Prism input")
    parser.add_argument("--stage", required=True)
    parser.add_argument("--workflow", required=True)
    parser.add_argument("--gpus", choices=("1",), default="1")
    for name in ("runtime", "panel", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--harness", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--portable", action="store_true", help="Verify a published Prism snapshot by component")
    parser.add_argument("--decoder-kernel-path", type=Path, action="append", default=[])
    args = parser.parse_args()
    cmd = command(args)
    panel = json.loads(args.panel.read_text())
    if args.start_case:
        index = next(i for i, row in enumerate(panel) if row["id"] == args.start_case)
        panel = panel[index:]
        cmd.extend(["--start-case", args.start_case])
    if args.case:
        if not args.arm.endswith("35b"):
            parser.error("single-case replay requires the Prism runner")
        panel = [row for row in panel if row["id"] in args.case]
        if len(panel) != len(args.case):
            parser.error("unknown or duplicated case")
        for row in panel:
            cmd.extend(["--case", row["id"]])
    if args.check:
        print(json.dumps(cmd))
        return
    prism = args.arm.endswith("35b")
    memory = 75000 if prism else 21000
    ok = run_scoped(args, args.workflow, args.out, cmd, args.out / "run.log", args.out / "ready",
                    wanted=memory, floor=memory, total=len(panel), require="case",
                    title=f"Matched native Phosphor replay for {args.arm}",
                    expected_duration=1800 if prism else 1300, ready_timeout=600)
    raise SystemExit(not ok)


if __name__ == "__main__":
    main()
