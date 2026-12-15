"""Replay trained E2 corrections on the frozen native KV and HiFT schedules."""

import os
import sys
from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace

import torch
from audit_opening_breath import digest, read_pinned, write_json
from fit_e2_trajectory import CorrectionStream, HistoryTrajectory, Trajectory
from native_delivery_pitch import load_engine
from safetensors.torch import load_file

from training_suite.training.sophon_voice.audit import (
    _verified_sources,
    verify_speech_assets,
)
from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents


def corrected(engine, candidate):
    """Keep correction local to one renderer, leaving the upstream module untouched."""

    class Render(engine.Render):
        def __init__(self, core, language):
            super().__init__(core, language)
            self.correction = CorrectionStream(candidate, self.v2.ch)

        def after_mel(self, mel, fin):
            return super().after_mel(self.correction.push(mel, final=fin), fin)

    return SimpleNamespace(Render=Render, ad_batch=engine.ad_batch, EN=engine.EN, e2b_all=engine.e2b_all)


def run(args):
    plan = read_pinned(args.plan, args.plan_sha256)
    audit = read_pinned(args.audit, args.audit_sha256)
    if (
        os.environ.get("CUDA_VISIBLE_DEVICES") != args.gpu
        or not args.gpu.startswith("GPU-")
        or "," in args.gpu
        or torch.cuda.device_count() != 1
    ):
        raise ValueError("Replay requires the exact GPU reservation")
    if _verified_sources(args.upstream, audit["source_revision"]) != audit["upstream_sources"]:
        raise ValueError("Native source changed")
    verify_speech_assets(args.model, audit)
    initializer = read_pinned(args.student / "student/fit.json", plan["initializer"])
    refinement = read_pinned(args.student / "fit-out/fit.json", plan["refinement"])
    if (
        initializer["weights_sha256"] != plan["spectral"]
        or refinement["weights_sha256"] != plan["waveform"]
        or refinement["initializer_sha256"] != plan["initializer"]
        or initializer["panel_sha256"] != plan["excluded_panel_sha256"]
    ):
        raise ValueError("Student lineage mismatch")
    captures = []
    for item in plan["captures"]:
        root = Path(item["path"])
        source = read_pinned(root / "source.json", item["source"])
        capture = read_pinned(root / "summary.json", item["summary"])
        if (
            source["voice_sha256"] != audit["conditioning"]["sha256"]
            or source["decoder_steps"] != 2
            or source["upstream_commit"] != audit["source_revision"]
            or source["sample_rate_hz"] != 24000
            or not len(capture["rows"]) == capture["replay_exact"] == capture["completed"] == item["count"]
        ):
            raise ValueError("Require complete original conditioning and archived PCM")
        captures.extend((root, row) for row in capture["rows"])
    if not captures or len({row["id"] for _, row in captures}) != len(captures):
        raise ValueError("Missing or repeated captured utterance")
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(
        args.memory_mib * 1024**2 / torch.cuda.get_device_properties(0).total_memory
    )
    sys.path.insert(0, str(args.upstream / "sophon_expressive"))
    os.environ.update(
        E2V2_OUT_GAIN="0.5", S220_EVTOK="1", S220_EVCAP_AT="20", S220_EVCAP_NEXT="20", S220_EVCAP_END="10"
    )
    engine, core = load_engine(args.model, replay=True)
    arms = {"stock": engine}
    for name, parent in (("spectral", "student"), ("waveform", "fit-out")):
        path = args.student / parent / f"{name}.safetensors"
        if digest(path) != plan[name]:
            raise ValueError("Changed E2 weights")
        candidate = (HistoryTrajectory() if initializer.get("history") else Trajectory()).cuda().eval()
        candidate.load_state_dict(load_file(path, device="cuda"))
        arms[name] = corrected(engine, candidate)
    args.out.mkdir(mode=0o700)
    (args.out / "ready").touch()
    rows = []
    for root, row in captures:
        key = row["id"]
        latent = root / f"{key}.safetensors"
        if (
            Path(key).name != key
            or digest(latent) != row["latent_sha256"]
            or digest(root / f"{key}-replay.wav") != row["replay_sha256"]
        ):
            raise ValueError("Capture file mismatch")
        frames = load_file(latent, device="cuda")["frames"]
        outputs = {}
        for name, renderer in arms.items():
            torch.manual_seed(20261215)
            pcm = replay_latents(
                core, renderer, row["language"], frames, row["native_adapter_plans"], row["native_decoder_batches"]
            )
            dest = args.out / f"{key}-{name}.wav"
            _wav(dest, pcm)
            checksum = digest(dest)
            if len(pcm) != 2 * row["replay_samples"] or (name == "stock" and checksum != row["replay_sha256"]):
                raise ValueError(f"Clock or archived control mismatch for {key} {name}")
            outputs[name] = {"file": dest.name, "sha256": checksum}
            print(f"{len(rows) * len(arms) + len(outputs)}/{len(arms) * len(captures)} {key} {name}", flush=True)
        rows.append(
            {
                "id": key,
                "width": 16,
                "text": row["tagged_text"],
                "language": row["language"],
                "samples": row["replay_samples"],
                "arms": outputs,
                "stock_sha256": row["replay_sha256"],
            }
        )
    write_json(
        args.out / "renders.json",
        {
            "arms": list(arms),
            "rows": rows,
            "plan_sha256": args.plan_sha256,
            "audit_sha256": args.audit_sha256,
            "scope": "Archived Talker frames, native E2 KV replay and scheduled HiFT.",
        },
    )


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("student", "model", "upstream", "plan", "out", "audit"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("gpu", "audit-sha256", "plan-sha256"):
        cli.add_argument(f"--{name}", required=True)
    cli.add_argument("--memory-mib", type=int, required=True)
    run(cli.parse_args())
