"""Verify a learned E2 residual on the registered calibration portion of speech."""

from argparse import ArgumentParser
from pathlib import Path
import shutil
import wave

from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from capture_strength_mels import replay_observed_mel
from fit_e2_packet_residual import BANDS, apply_residual, load_residual
from fit_paired_whisper_mel import CONTEXT, verified_file
from native_hift_replay import pcm16_bytes, preserve_phase_windows, render_with_excitation
from render_e2_packet_lookahead import hift_pcm
from training_suite.training.sophon_voice.latent_targets import _wav


def replay_packetwise(model, mel, strength, packet=16):
    pieces = []
    context_frames = getattr(model, "context_frames", CONTEXT)
    for left in range(0, mel.shape[-1], packet):
        right = min(left + packet, mel.shape[-1])
        start = max(0, left - context_frames + 1)
        piece = apply_residual(model, mel[..., start:right], strength, start)
        pieces.append(piece[..., left - start:])
    expected = apply_residual(model, mel, strength)
    corrected = torch.cat(pieces, dim=-1)
    torch.testing.assert_close(corrected, expected, atol=5e-6, rtol=1e-6)
    if not torch.equal(corrected[:, BANDS:], mel[:, BANDS:]) or not torch.isfinite(corrected).all():
        raise ValueError("Packet correction changed protected mel channels or yielded a nonfinite feature")
    return corrected


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    fit = read_pinned(args.fit / "fit.json", args.fit_sha256)
    panel = read_pinned(args.root / "panel.json", fit["panel_sha256"])
    target = read_pinned(args.root / "context/summary.json", fit["target_sha256"])
    arms = [
        {"id": f"{label}-{round(strength * 100)}", "model": label, "strength": strength}
        for strength in sorted(fit["strengths"])
        for label in fit["models"]
    ]
    if args.held_capture is None:
        split = "calibration"
        capture_dir = args.root / "render"
        capture_pin, source_pin = target["capture_sha256"], target["source_sha256"]
        cohort = {row["id"]: row for row in panel if row["split"] == "fit" and row["partition"] == split}
        if not cohort or cohort.keys() != set(fit["calibration_ids"]):
            raise ValueError("Replay requires the separately registered calibration portion")
        takes = target["rows"]
    else:
        split = "held"
        capture_dir = args.held_capture
        capture_pin, source_pin = args.held_capture_sha256, args.held_source_sha256
        cohort = {row["id"]: row for row in panel if row["split"] == split}
        decision = read_pinned(args.selection, args.selection_sha256)
        calibration = read_pinned(args.calibration, decision["render_sha256"])
        if (not args.freeze_excitation or not decision["eligible"] or decision["split"] != "calibration"
                or decision["panel_sha256"] != fit["panel_sha256"] or calibration["fit_sha256"] != args.fit_sha256
                or calibration["hift_excitation"] != "exact-stock"):
            raise ValueError("Held replay requires a qualifying sealed fit with stock excitation")
        arms = [arm for arm in arms if arm["id"] == decision["candidate"]]
        if len(arms) != 1 or arms[0] not in calibration["residual_arms"]:
            raise ValueError("Replay only the calibrated model and strength on held speech")
    identity = read_pinned(capture_dir / "source.json", source_pin)
    capture = read_pinned(capture_dir / "summary.json", capture_pin)
    stock_by_id = {row["id"]: row for row in capture["rows"]}
    if split == "held":
        if cohort.keys() != stock_by_id.keys() or capture["replay_exact"] != len(cohort):
            raise ValueError("Replay every independently held script using the original exact capture")
        takes = capture["rows"]
    if identity["panel_sha256"] != fit["panel_sha256"]:
        raise ValueError("The registered capture panel changed")
    engine, core = load_audited_engine(args, identity)
    models = {label: load_residual(verified_file(args.fit, model["file"], model["sha256"]))
              for label, model in fit["models"].items() if any(arm["model"] == label for arm in arms)}
    args.out.mkdir(mode=0o700)
    audio = args.out / "audio"
    audio.mkdir()
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    results = []
    count = 0
    for row in takes:
        name = row["id"]
        if name not in cohort:
            continue
        reference = cohort[name]
        original = capture_dir / f"{name}.wav"
        if digest(original) != row["waveform_sha256"] or stock_by_id[name]["tagged_text"] != reference["tagged"]:
            raise ValueError("The calibration reference changed")
        if split == "held":
            schedule = []
            mel = replay_observed_mel(engine, core, row, original, vocoder_batches=schedule)
            stock = torch.from_numpy(mel)[None]
        else:
            data = load_file(verified_file(args.root / "context", row["file"], row["sha256"]))
            stock = data["stock"][None]
            schedule = row["schedule"]
        shutil.copyfile(original, audio / f"{name}-stock.wav")
        if args.freeze_excitation:
            with wave.open(str(original), "rb") as stream:
                expected = stream.readframes(stream.getnframes())
            windows, _ = preserve_phase_windows(engine, core.hift, stock.to(engine.dev), schedule, expected)
            exact = pcm16_bytes(render_with_excitation(core.hift, stock.to(engine.dev), windows))
        else:
            exact = hift_pcm(engine, core.hift, stock.to(engine.dev), schedule)
        zero = audio / f"{name}-zero.wav"
        _wav(zero, exact)
        if digest(zero) != row["waveform_sha256"]:
            raise ValueError("Replaying the original mel with zero correction changed PCM")
        for arm in arms:
            candidate = replay_packetwise(models[arm["model"]], stock, arm["strength"])
            if args.freeze_excitation:
                pcm = pcm16_bytes(render_with_excitation(core.hift, candidate.to(engine.dev), windows))
            else:
                pcm = hift_pcm(engine, core.hift, candidate.to(engine.dev), schedule)
            if len(pcm) != len(exact):
                raise ValueError("The residual changed the continuous output clock")
            _wav(audio / f"{name}-{arm['id']}.wav", pcm)
        for label in ("stock", "zero", *(arm["id"] for arm in arms)):
            path = audio / f"{name}-{label}.wav"
            results.append({
                "id": path.stem, "script": name, "cue": reference["cue"], "arm": label,
                "text": reference["text"], "file": str(path.relative_to(args.out)),
                "waveform_sha256": digest(path), "samples": len(exact) // 2,
            })
        count += 1
        print(f"complete {count}/{len(cohort)}", flush=True)
    write_json(args.out / "summary.json", {
        "scope": "Causal residual replay on original continuous PCM with exact HiFT schedules",
        "split": split, "panel_sha256": fit["panel_sha256"], "fit_sha256": args.fit_sha256,
        "source_sha256": source_pin, "capture_sha256": capture_pin,
        "residual_device": "cpu-fp32",
        "hift_excitation": "exact-stock" if args.freeze_excitation else "candidate",
        "mel_residual_bands": BANDS, "residual_arms": arms, "rows": results,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("root", "fit", "model", "audit", "upstream", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("gpu", "fit-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    parser.add_argument("--freeze-excitation", action="store_true")
    for name in ("held-capture", "selection", "calibration"):
        parser.add_argument(f"--{name}", type=Path)
    for name in ("held-capture-sha256", "held-source-sha256", "selection-sha256"):
        parser.add_argument(f"--{name}")
    run(parser.parse_args())
