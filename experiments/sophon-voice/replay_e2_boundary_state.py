"""Separate E2's current right context from the acoustic state inherited from it."""

from argparse import ArgumentParser
from pathlib import Path
import shutil
import wave

from safetensors.torch import save_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from capture_strength_mels import replay_observed_mel
from render_e2_packet_lookahead import hift_pcm, projected_features
from training_suite.training.sophon_voice.latent_targets import _wav


ARMS = (
    ("current-context", "Preview in the current packet"),
    ("carried-state", "Preview in prior packets"),
    ("combined", "Preview in current and prior packets"),
)


def solve_packet(kvc, stream, features, commit):
    packet = kvc.start(stream, features)
    states = packet["states"]
    for step in range(stream.nt):
        signal, mu, cond, speaker, cache, width = kvc.inputs(stream, packet, step)
        velocity, keys = kvc.est_new(
            stream.est, signal, mu, cond, speaker, stream.ts[step:step + 1], packet["L"], cache, width,
        )
        dt = stream.ts[step + 1] - stream.ts[step]
        packet["x"] = packet["x"] + dt * kvc.comb(stream, velocity)
        states.append(packet["x"])
        states.kv.append(keys[:, :, :, :commit].contiguous())
    if commit < features.shape[-1]:
        states[:] = [state[..., :commit].contiguous() for state in states]
        packet["mu"] = packet["mu"][..., :commit].contiguous()
        packet["x"] = states[-1]
    return kvc.finish(stream, packet)


def paired_mels(kvc, make_stream, features, preview):
    control, current, carried, combined = [make_stream() for _ in range(4)]
    width = control.ch
    total = features.shape[-1]
    if not 0 < preview < width or total + width + preview >= control.noise.shape[-1] - control.P:
        raise ValueError("Use an interior preview with an unwrapped original noise sequence")
    parts = {label: [] for label in ("eager", *(arm for arm, _ in ARMS))}
    for start in range(0, total, width):
        stop = min(start + width, total)
        original = features[..., start:stop]
        extended = features[..., start:min(stop + preview, total)]
        # Transfer only completed packets. Each branch consumes the same absolute
        # noise, prompt and committed features. Its new cache cannot leak backwards.
        current.chunks = control.chunks.copy()
        carried.chunks = combined.chunks.copy()
        for label, stream, source in (
            ("eager", control, original), ("current-context", current, extended),
            ("carried-state", carried, original), ("combined", combined, extended),
        ):
            parts[label].append(solve_packet(kvc, stream, source, stop - start))
    return {label: torch.cat(values, dim=-1) for label, values in parts.items()}


@torch.inference_mode()
def run(args):
    panel = read_pinned(args.panel, args.panel_sha256)
    reference = read_pinned(args.capture / "source.json", args.source_sha256)
    original = read_pinned(args.capture / "summary.json", args.capture_sha256)
    cohort = {row["id"]: row for row in panel if row.get("partition") == "calibration"}
    if (reference["panel_sha256"] != args.panel_sha256 or not cohort
            or not cohort.keys() <= {row["id"] for row in original["rows"]}):
        raise ValueError("The original archive must cover the entire fixed calibration split")
    engine, core = load_audited_engine(args, reference)
    import e2v2_kvc as kvc

    args.out.mkdir(mode=0o700)
    audio = args.out / "audio"
    mel_dir = args.out / "mels"
    audio.mkdir()
    mel_dir.mkdir()
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    rows, mel_rows = [], []
    for row in original["rows"]:
        name = row["id"]
        if name not in cohort:
            continue
        item = cohort[name]
        if row["tagged_text"] != item["tagged"] or Path(name).name != name:
            raise ValueError("The registered calibration text or ID changed")
        waveform = args.capture / f"{name}.wav"
        schedule = []
        stock = torch.from_numpy(replay_observed_mel(engine, core, row, waveform, vocoder_batches=schedule))
        stock = stock.unsqueeze(0).to(engine.dev)
        features = projected_features(engine, core, waveform, row)
        language = row["language"]

        def make_stream():
            return engine.Render(core, language).v2

        paired = paired_mels(kvc, make_stream, features, args.preview_frames)
        if any(value.shape != stock.shape or not value.isfinite().all() for value in paired.values()):
            raise ValueError("Each E2 branch must preserve the original acoustic clock")
        with wave.open(str(waveform), "rb") as reader:
            expected = reader.readframes(reader.getnframes())
        shutil.copyfile(waveform, audio / f"{name}-stock.wav")
        control = paired.pop("eager")
        # Anchor the paired eager difference in the exact scheduled stock mel.
        # Each arm then generates its own HiFT source on the original clock.
        mels = {"zero": stock, **{arm: stock + (values - control) for arm, values in paired.items()}}
        for arm, mel in mels.items():
            pcm = hift_pcm(engine, core.hift, mel, schedule)
            if len(pcm) != len(expected) or (arm == "zero" and pcm != expected):
                raise ValueError("The original HiFT output sample clock or bit-exact zero changed")
            _wav(audio / f"{name}-{arm}.wav", pcm)
        archive = mel_dir / f"{name}.safetensors"
        save_file({arm: mel.squeeze(0).cpu().contiguous() for arm, mel in mels.items()}, archive)
        mel_rows.append({"id": name, "file": str(archive.relative_to(args.out)), "sha256": digest(archive),
                         "eager_stock_mae": float((stock - control).abs().mean())})
        for arm in ("stock", *mels):
            path = audio / f"{name}-{arm}.wav"
            rows.append({"id": path.stem, "script": name, "cue": item["cue"], "arm": arm,
                         "text": item["text"], "file": str(path.relative_to(args.out)),
                         "waveform_sha256": digest(path), "samples": len(expected) // 2})
        print(f"complete {len(mel_rows)}/{len(cohort)}", flush=True)
    write_json(args.out / "summary.json", {
        "scope": "Paired E2 current context and carried state on the original scheduled PCM clock",
        "split": "calibration", "panel_sha256": args.panel_sha256, "capture_sha256": args.capture_sha256,
        "source_sha256": args.source_sha256, "preview_frames": args.preview_frames, "hift_excitation": "candidate",
        "residual_arms": [{"id": arm, "model": label, "strength": 1.} for arm, label in ARMS],
        "mel_rows": mel_rows, "rows": rows,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("capture", "panel", "model", "audit", "upstream", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("gpu", "capture-sha256", "source-sha256", "panel-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", required=True, type=int)
    parser.add_argument("--preview-frames", required=True, choices=(4, 8), type=int)
    run(parser.parse_args())
