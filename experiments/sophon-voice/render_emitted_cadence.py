"""Replay a bidirectional duration grid through the continuous original HiFT clock."""

from argparse import ArgumentParser
from pathlib import Path
import shutil

from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from render_native_cadence_mask import HOP, timing_renderer
from training_suite.training.sophon_voice.data import transcript_digest
from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents


GRID = {
    "fast": (.94, .88, .82, .76, .70),
    "slow": (1.08, 1.16, 1.24, 1.32, 1.40),
}


def render(args):
    capture = read_pinned(args.capture / "summary.json", args.capture_sha256)
    identity = read_pinned(args.capture / "source.json", args.source_sha256)
    support = read_pinned(args.mask, args.mask_sha256)
    targets = read_pinned(args.targets, args.targets_sha256)
    if (not support["passed"] or support["profile"] is None or not all(fold["passed"] for fold in support["folds"].values())
            or not capture["completed"] == capture["planned"] == capture["replay_exact"] == len(capture["rows"])):
        raise ValueError("Use a passing speech mask and complete exact native replay")
    transitions = None
    if args.transition is not None:
        boundary_fit = read_pinned(args.transition, args.transition_sha256)
        if (not boundary_fit["passed"] or boundary_fit["mask_fit_sha256"] != args.mask_sha256
                or boundary_fit["voice_sha256"] != identity["voice_sha256"]):
            raise ValueError("Voicing boundary protection must use the same speech mask and original voice")
        transitions = boundary_fit["profile"]
    fitting = {row["text_sha256"] for row in targets["rows"]}
    basis = {transcript_digest(row["tagged_text"]) for row in capture["rows"]}
    if args.calibration is None:
        if args.capture_sha256 != targets["native_capture_sha256"] or basis != fitting:
            raise ValueError("Use only the original fitting scripts for emitted calibration")
        ratios = {f"{pace}-{i}": ratio for pace, values in GRID.items() for i, ratio in enumerate(values, 1)}
        purpose = "fitting"
    else:
        fit = read_pinned(args.calibration, args.calibration_sha256)
        if (not fit["eligible"] or fit["targets_sha256"] != args.targets_sha256 or fit["mask_sha256"] != args.mask_sha256
                or fit.get("transition_sha256") != args.transition_sha256
                or fit.get("recovery_frames", 0) != args.recovery_frames
                or fit["voice_sha256"] != identity["voice_sha256"] or basis.intersection(fitting)):
            raise ValueError("Held replay requires the sealed fitting decision and different scripts")
        ratios = fit["selected_ratios"]
        purpose = "protected"
    engine, core = load_audited_engine(args, identity)
    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    output = []
    for index, take in enumerate(capture["rows"]):
        name = take["id"]
        latent = args.capture / f"{name}.safetensors"
        original = args.capture / f"{name}.wav"
        if digest(latent) != take["latent_sha256"] or digest(original) != take["waveform_sha256"]:
            raise ValueError(f"An original native latency anchor changed for {name}")
        frames = load_file(latent, device="cuda")["frames"]
        seed = identity["seed"] + index
        arm_files = {}
        stock = args.out / f"{name}-stock.wav"
        shutil.copyfile(original, stock)
        arm_files["stock"] = {"file": stock.name, "sha256": digest(stock), "samples": take["replay_samples"]}
        for arm, ratio in {"zero": 1., **ratios}.items():
            renderer = timing_renderer(engine, support["profile"], ratio, transitions, recovery_frames=args.recovery_frames)

            def replay():
                torch.manual_seed(seed)
                return replay_latents(core, renderer, take["language"], frames, take["native_adapter_plans"],
                                      take["native_decoder_batches"])

            pcm = replay()
            if not pcm or pcm != replay() or len(pcm) % (HOP * 2):
                raise ValueError(f"The continuous native PCM clock did not replay exactly for {name}/{arm}")
            wav = args.out / f"{name}-{arm}.wav"
            _wav(wav, pcm)
            if arm == "zero" and digest(wav) != take["waveform_sha256"]:
                raise ValueError(f"Zero strength changed the original waveform for {name}")
            arm_files[arm] = {"file": wav.name, "sha256": digest(wav), "samples": len(pcm) // 2}
        output.append({"id": name, "text": take["tagged_text"], "text_sha256": transcript_digest(take["tagged_text"]),
                       "arms": arm_files})
        print(f"complete {index + 1}/{len(capture['rows'])} {name}", flush=True)
    write_json(args.out / "summary.json", {"scope": "Native scheduled decoder on exact saved Talker frames before the vocoder.",
               "purpose": purpose, "source_sha256": args.source_sha256, "capture_sha256": args.capture_sha256,
               "voice_sha256": identity["voice_sha256"], "mask_sha256": args.mask_sha256,
               "transition_sha256": args.transition_sha256,
               "recovery_frames": args.recovery_frames,
               "targets_sha256": args.targets_sha256, "calibration_sha256": args.calibration_sha256,
               "ratios": ratios, "exact_zero": len(output), "peak_mib": torch.cuda.max_memory_reserved() / 1024**2,
               "rows": output})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("capture", "audit", "model", "upstream", "mask", "targets", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("capture", "source", "mask", "targets"):
        parser.add_argument(f"--{name}-sha256", required=True)
    parser.add_argument("--calibration", type=Path)
    parser.add_argument("--calibration-sha256")
    parser.add_argument("--transition", type=Path)
    parser.add_argument("--transition-sha256")
    parser.add_argument("--recovery-frames", type=int, choices=range(9), default=0)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    args = parser.parse_args()
    if bool(args.calibration) != bool(args.calibration_sha256) or bool(args.transition) != bool(args.transition_sha256):
        parser.error("Supply each optional calibration or transition profile with its digest")
    if args.recovery_frames and args.transition is None:
        parser.error("Continuous recovery requires the pinned transition profile")
    render(args)
