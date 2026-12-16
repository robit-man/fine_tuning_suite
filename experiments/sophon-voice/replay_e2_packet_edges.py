"""Blend extra E2 context at the emitted packet edges and measure original PCM."""

from argparse import ArgumentParser
from pathlib import Path
import shutil
import wave

from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from fit_paired_whisper_mel import verified_file
from native_hift_replay import pcm16_bytes, preserve_phase_windows, render_with_excitation
from render_e2_packet_lookahead import low_band_residual
from training_suite.training.sophon_voice.latent_targets import _wav


def blend_packet_edges(stock, preview, edge_frames):
    """Use the alternate E2 estimate only within a bounded distance of a packet edge."""
    if stock.shape != preview.shape or not 0 < edge_frames < 8:
        raise ValueError("Match the exact stock mel clock and use an edge shorter than half a packet")
    index = torch.arange(stock.shape[-1], dtype=stock.dtype, device=stock.device)
    phase = index.remainder(16) + .5
    distance = torch.minimum(phase, 16. - phase)
    weight = .5 + .5 * torch.cos(torch.pi * (distance / edge_frames).clamp_max(1.))
    # The opening has no prior packet and the true end has no next packet.
    near_internal_edge = (index >= edge_frames) & (index < len(index) - edge_frames)
    return torch.lerp(stock, preview, weight * near_internal_edge)


@torch.inference_mode()
def run(args):
    target = read_pinned(args.root / "context/summary.json", args.target_sha256)
    panel = read_pinned(args.root / "panel.json", target["panel_sha256"])
    if target["split"] != "fit" or target["right_context_frames"] != 8:
        raise ValueError("Use the frozen 160 ms preview capture on development speech")
    cohort = {item["id"]: item for item in panel if item["split"] == "fit" and item["partition"] == "calibration"}
    if not cohort or cohort.keys() - {row["id"] for row in target["rows"]}:
        raise ValueError("Replay the complete original calibration portion")
    identity = read_pinned(args.root / "render/source.json", target["source_sha256"])
    capture = read_pinned(args.root / "render/summary.json", target["capture_sha256"])
    captures = {item["id"]: item for item in capture["rows"]}
    engine, core = load_audited_engine(args, identity)
    args.out.mkdir(mode=0o700)
    audio = args.out / "audio"
    audio.mkdir()
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    settings = [
        {"id": "edges-low", "model": "edge context in low mel bands", "strength": 1., "mel_bands": 8},
        {"id": "edges-full", "model": "edge context over full mel spectrum", "strength": 1., "mel_bands": 80},
    ]
    rows = []
    count = 0
    for row in target["rows"]:
        name = row["id"]
        if name not in cohort:
            continue
        reference = cohort[name]
        original = args.root / "render" / f"{name}.wav"
        if digest(original) != row["waveform_sha256"] or captures[name]["tagged_text"] != reference["tagged"]:
            raise ValueError("The calibration reference changed")
        data = load_file(verified_file(args.root / "context", row["file"], row["sha256"]), device=engine.dev)
        stock, preview = data["stock"][None], data["preview"][None]
        blended = blend_packet_edges(stock, preview, args.edge_frames)
        with wave.open(str(original), "rb") as stream:
            expected = stream.readframes(stream.getnframes())
        windows, _ = preserve_phase_windows(engine, core.hift, stock, row["schedule"], expected)
        outputs = {"zero": stock, "edges-low": low_band_residual(stock, blended, 8), "edges-full": blended}
        shutil.copyfile(original, audio / f"{name}-stock.wav")
        for arm, mel in outputs.items():
            pcm = pcm16_bytes(render_with_excitation(core.hift, mel, windows))
            if len(pcm) != len(expected) or (arm == "zero" and pcm != expected):
                raise ValueError("The new E2 edge schedule changed the protected original PCM clock")
            _wav(audio / f"{name}-{arm}.wav", pcm)
        for arm in ("stock", *outputs):
            path = audio / f"{name}-{arm}.wav"
            rows.append({
                "id": path.stem, "script": name, "cue": reference["cue"], "arm": arm,
                "text": reference["text"], "file": str(path.relative_to(args.out)),
                "waveform_sha256": digest(path), "samples": len(expected) // 2,
            })
        count += 1
        print(f"complete {count}/{len(cohort)}", flush=True)
    write_json(args.out / "summary.json", {
        "scope": "Right-context blend at interior E2 edges with exact stock HiFT excitation",
        "split": "calibration", "panel_sha256": target["panel_sha256"], "capture_sha256": target["capture_sha256"],
        "target_sha256": args.target_sha256, "edge_frames": args.edge_frames,
        "right_context_frames": target["right_context_frames"], "hift_excitation": "exact-stock",
        "residual_arms": settings, "rows": rows,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "model", "audit", "upstream", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("gpu", "target-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", required=True, type=int)
    parser.add_argument("--edge-frames", type=int, default=4)
    run(parser.parse_args())
