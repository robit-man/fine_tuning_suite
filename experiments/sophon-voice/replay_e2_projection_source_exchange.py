"""Cross the measured features and HiFT excitation of a sealed projection replay."""

from argparse import ArgumentParser
from pathlib import Path
import wave

from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from capture_strength_mels import observe_mel
from e2_projection import ProjectionCorrection
from fit_paired_whisper_mel import verified_file
from native_emitted_join_loss import emitted_joins
from native_hift_replay import pcm16_bytes, preserve_phase_windows, render_with_excitation
from replay_e2_packet_projection import install_projection
from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents


def read_pcm(path, pin):
    with wave.open(str(verified_file(path.parent, path.name, pin)), "rb") as stream:
        if (stream.getnchannels(), stream.getsampwidth(), stream.getframerate()) != (1, 2, 24000):
            raise ValueError("The source exchange requires original 24 kHz mono PCM16")
        return stream.readframes(stream.getnframes())


@torch.inference_mode()
def run(args):
    fit = read_pinned(args.fit / "fit.json", args.fit_sha256)
    registered = read_pinned(args.calibration / "context/summary.json", args.render_sha256)
    if (registered["split"], registered["fit_sha256"], registered["hift_excitation"]) != (
        "calibration", args.fit_sha256, "candidate"
    ):
        raise ValueError("Exchange only the two inputs measured in a completed native-source calibration")
    (arm,) = [row for row in registered["residual_arms"] if row["id"] == args.arm]
    track_rows = {(row["script"], row["arm"]): row for row in registered["rows"]}
    target = read_pinned(args.root / "context/summary.json", fit["target_sha256"])
    capture_dir = args.root / "render"
    identity = read_pinned(capture_dir / "source.json", target["source_sha256"])
    capture = read_pinned(capture_dir / "summary.json", target["capture_sha256"])
    calibration_ids = set(fit["calibration_ids"])
    examples = [row for row in capture["rows"] if row["id"] in calibration_ids]
    if (not calibration_ids or {row["id"] for row in examples} != calibration_ids
            or {script for script, label in track_rows if label == args.arm} != calibration_ids):
        raise ValueError("Source exchange requires the entire sealed calibration cohort")
    engine, core = load_audited_engine(args, identity)
    import e2v2_kvc as kvc
    import e2v2_stream as stream

    projection = core.dec.estimator.proj_out
    original_weight, original_bias = projection.weight.clone(), projection.bias.clone()
    model = fit["model"]
    delta = load_file(verified_file(args.fit, model["file"], model["sha256"]), device=engine.dev)
    args.out.mkdir(mode=0o700)
    (args.out / "audio").mkdir()
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    inputs = {}
    for label, strength in (("stock", 0.), (args.arm, arm["strength"])):
        edge = model.get("edge_frames", 0)
        if edge:
            core.dec.estimator.proj_out = (
                ProjectionCorrection(projection, delta, strength, edge_frames=edge) if strength else projection
            )
        else:
            install_projection(projection, original_weight, original_bias, delta, strength)
        stream._PS.clear()
        kvc._PKV.clear()
        core.eb.G.clear()
        core.eb.pool = torch.cuda.graph_pool_handle()
        for index, row in enumerate(examples, 1):
            name = row["id"]
            archived = track_rows[name, label]
            expected = read_pcm(args.calibration / "context" / archived["file"], archived["waveform_sha256"])
            latent_path = verified_file(capture_dir, f"{name}.safetensors", row["latent_sha256"])
            frames = load_file(latent_path, device=engine.dev)["frames"]
            mels, schedule = [], []
            rendered = replay_latents(core, engine, row["language"], frames, row["native_adapter_plans"],
                                     row["native_decoder_batches"],
                                     vocode=observe_mel(engine.EN._hift_batch, mels, vocoder_batches=schedule))
            if rendered != expected:
                raise ValueError(f"The scheduled {label} control changed for {name}")
            (mel,) = mels
            mel = torch.from_numpy(mel)[None].to(engine.dev)
            windows, _ = preserve_phase_windows(engine, core.hift, mel, schedule, expected)
            if (emitted_joins(windows, len(expected) // 2) != archived["vocoder_joins"]
                    or pcm16_bytes(render_with_excitation(core.hift, mel, windows)) != expected):
                raise ValueError(f"The captured inputs did not reproduce {label} for {name}")
            inputs[name, label] = mel, windows, expected
            print(f"arm {label} complete {index}/{len(examples)}", flush=True)

    candidates = [
        {"id": "native-combined", "model": "Full E2 features and regenerated HiFT excitation", "strength": arm["strength"]},
        {"id": "mel-only", "model": "Learned E2 features and original HiFT excitation", "strength": arm["strength"]},
        {"id": "excitation-only", "model": "Original E2 features and regenerated HiFT excitation", "strength": arm["strength"]},
    ]
    rows = []
    for row in examples:
        name = row["id"]
        mel, source, stock = inputs[name, "stock"]
        changed_mel, changed_source, combined = inputs[name, args.arm]
        archived = track_rows[name, "stock"]
        if (mel.shape != changed_mel.shape or len(stock) != len(combined)
                or archived["vocoder_joins"] != track_rows[name, args.arm]["vocoder_joins"]):
            raise ValueError(f"Both inputs must share the complete native PCM clock for {name}")
        for label, data in (
            ("stock", stock),
            ("native-combined", combined),
            ("mel-only", pcm16_bytes(render_with_excitation(core.hift, changed_mel, source))),
            ("excitation-only", pcm16_bytes(render_with_excitation(core.hift, mel, changed_source))),
        ):
            path = args.out / "audio" / f"{name}-{label}.wav"
            _wav(path, data)
            rows.append({**archived, "id": path.stem, "arm": label, "file": str(path.relative_to(args.out)),
                         "waveform_sha256": digest(path)})
    write_json(args.out / "summary.json", {
        "scope": "Diagnostic exchange of exact native HiFT inputs on the original calibration cohort",
        "split": "calibration", "promotion_use": False, "panel_sha256": registered["panel_sha256"],
        "parent_render_sha256": args.render_sha256, "fit_sha256": args.fit_sha256, "parent_arm": args.arm,
        "projection_bands": model["mel_bands"], "hift_excitation": "source-exchange",
        "residual_arms": candidates, "rows": rows,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("fit", "root", "calibration", "audit", "model", "upstream", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("fit-sha256", "render-sha256", "arm", "gpu"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    run(parser.parse_args())
