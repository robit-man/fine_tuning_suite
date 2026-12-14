"""Check causal Whisper mel replay at arbitrary native packet boundaries."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
import torch

from audit_opening_breath import digest, read_pinned, write_json
from compare_expanded_whisper_spectrum import smooth_spectral_weights
from fit_native_whisper_spectrum import SpectralStreamState, WhisperVoicingGuard, apply_adapter, input_file


PACKET_FRAMES = (1, 3, 12, 25)


def transform_packets(mel, packet_frames, weights, plan, guard, strength):
    state = SpectralStreamState()
    return torch.cat([
        apply_adapter(
            packet, weights, plan["max_log_mel_delta"], plan["inactive_log_mel_margin"],
            strength=strength, causal_floor=plan["activity_floor_log_mel"], state=state, guard=guard,
        )
        for packet in mel.split(packet_frames, dim=-1)
    ], dim=-1)


def verify(args):
    inputs = read_pinned(args.inputs, args.inputs_sha256)
    replay = read_pinned(args.replay, args.replay_sha256)
    candidate = read_pinned(args.guard, args.guard_sha256)
    plan = input_file(replay["spectral_plan"])
    fit = input_file(replay["expanded_fit"])
    assets = Path(replay["expanded_fit"]["path"]).with_name("spectral-residual.npz")
    if fit["plan_sha256"] != replay["spectral_plan"]["sha256"] or digest(assets) != fit["weights_sha256"]:
        raise ValueError("Packet verification requires the registered native residual weights")
    with np.load(assets, allow_pickle=False) as arrays:
        weights = smooth_spectral_weights(dict(arrays), plan["smoothing_mel_bins"])

    guards = {"registered": WhisperVoicingGuard(input_file(replay["voicing_guard"])),
              "candidate": WhisperVoicingGuard(candidate)}
    strengths = sorted(set(replay["strengths"].values()))
    if len(strengths) < 2 or strengths[0] != 0:
        raise ValueError("Verification needs neutral and directed strengths")

    proofs, frames, compared = {}, 0, 0
    for bank in inputs["conditioning_banks"]:
        name = bank["name"]
        mels = input_file(bank["mels"])
        expected = {"voice_sha256": bank["voice_sha256"], "stock_sha256": bank["stock"]["sha256"],
                    "mels_sha256": bank["mels"]["sha256"]}
        if (candidate["conditioning_voices"].get(name) != expected
                or mels["stock_sha256"] != expected["stock_sha256"]
                or len(mels["rows"]) != inputs["scripts"]):
            raise ValueError(f"The native mel bank differs from the guard fit for {name}")
        for row in mels["rows"]:
            path = Path(bank["mels"]["path"]).parent / row["file"]
            if digest(path) != row["sha256"]:
                raise ValueError(f"Native mel was modified for {name}/{row['id']}")
            mel = torch.from_numpy(np.load(path, allow_pickle=False))
            if mel.shape != (80, row["mel_frames"]) or mel.dtype != torch.float32 or not mel.isfinite().all():
                raise ValueError(f"Invalid native mel for {name}/{row['id']}")
            for arm, guard in guards.items():
                for strength in strengths:
                    whole = transform_packets(mel, mel.shape[-1], weights, plan, guard, strength)
                    if strength == 0 and not torch.equal(whole.view(torch.int32), mel.view(torch.int32)):
                        raise ValueError(f"Neutral mel changed for {name}/{row['id']}/{arm}")
                    for width in PACKET_FRAMES:
                        split = transform_packets(mel, width, weights, plan, guard, strength)
                        if not torch.equal(whole.view(torch.int32), split.view(torch.int32)):
                            raise ValueError(f"Packet output changed for {name}/{row['id']}/{arm}/{strength}/{width}")
                        compared += 1
            frames += mel.shape[-1]
        proofs[name] = len(mels["rows"])
        print(f"{name} verified {proofs[name]} original native mel arrays", flush=True)
    if not compared:
        raise ValueError("No packet comparisons were performed")
    write_json(args.out, {
        "scope": "Bit equality of original Talker mel transforms across packet boundaries. Native waveform scores are separate.",
        "input_sha256": args.inputs_sha256, "replay_sha256": args.replay_sha256, "guard_sha256": args.guard_sha256,
        "mels_by_voice": proofs, "frames": frames, "packet_frames": PACKET_FRAMES,
        "strengths": strengths, "guards": {name: value.feature for name, value in guards.items()},
        "packet_comparisons": compared, "neutral_bit_exact": True,
    })


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    for name in ("inputs", "replay", "guard", "out"):
        cli.add_argument(f"--{name}", type=Path, required=True)
    for name in ("inputs", "replay", "guard"):
        cli.add_argument(f"--{name}-sha256", required=True)
    verify(cli.parse_args())
