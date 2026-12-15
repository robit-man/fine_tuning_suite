"""Replay held laughter clips with a learned spectral residual and native pitch."""

from argparse import ArgumentParser
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

import numpy as np
from safetensors.torch import load_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from fit_word_laugh_spectrum import residual_bins
from replay_pause_spectrum import preserve_pitch
from training_suite.training.sophon_voice.latent_targets import _wav, replay_latents


def replay(engine, core, row, frames, mel, weights, strength):
    pitch_hash = sha256()
    source_hash = sha256()

    def track_pitch(module, inputs, output):
        pitch_hash.update(output.contiguous().cpu().numpy().tobytes())

    def track_excitation(module, inputs, output):
        source_hash.update(output[0].contiguous().cpu().numpy().tobytes())

    final = False

    def vocode(hift, windows):
        nonlocal final
        render = windows[0][0]
        original = render.mel_cum
        prefix = original[0].float().cpu().numpy()
        if any(current is not render for current, _, _ in windows) or not np.array_equal(
            prefix, mel[:, :prefix.shape[1]]
        ):
            raise ValueError("Current native render changed relative to the pinned mel input")
        final = any(done for _, _, done in windows)
        native = engine.EN._hift_batch
        if strength == 0:
            return native(hift, windows)
        delta = residual_bins(prefix, weights, strength)
        render.mel_cum = original + torch.from_numpy(delta).to(original)[None]
        try:
            return preserve_pitch(hift, windows, original, native)
        finally:
            render.mel_cum = original

    with ExitStack() as hooks:
        hooks.enter_context(core.hift.f0_predictor.register_forward_hook(track_pitch))
        hooks.enter_context(core.hift.m_source.register_forward_hook(track_excitation))
        pcm = replay_latents(
            core, engine, row["language"], frames, row["native_adapter_plans"],
            row["native_decoder_batches"], vocode=vocode,
        )
    empty = sha256().digest()
    if not final or pitch_hash.digest() == empty or source_hash.digest() == empty:
        raise ValueError("Incomplete native renderer observation")
    return pcm, (pitch_hash.hexdigest(), source_hash.hexdigest())


def run(args):
    pins = read_pinned(args.root / "fit-pins.json", args.pins_sha256)
    plan = read_pinned(args.root / "plan.json", pins["plan"])
    weights = read_pinned(args.root / "fit/weights.json", args.weights_sha256)
    if weights["pins_sha256"] != args.pins_sha256 or weights["schema"] != "phosphor-laugh-word-mel-ridge-v1":
        raise ValueError("Unexpected spectral fit or training pins")
    mels = read_pinned(args.root / "mels/summary.json", pins["mels"])
    mel_rows = {row["id"]: row for row in mels["rows"]}
    capture = args.root / "capture"
    summary = read_pinned(capture / "summary.json", mels["capture_summary_sha256"])
    identity = read_pinned(capture / "source.json", mels["capture_source_sha256"])
    ordered = {row["id"]: (i, row) for i, row in enumerate(summary["rows"])}
    cases = [pair for pair in plan["rows"] if pair["split"] == "dev"]
    args.out.mkdir(mode=0o700)
    audio = args.out / "audio"
    audio.mkdir()
    engine, core = load_audited_engine(args, identity)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    results = []
    for pair in cases:
        take_id = pair["native"]["directed"]
        index, row = ordered[take_id]
        mel_path = args.root / "mels" / f"{take_id}.npy"
        latent = capture / f"{take_id}.safetensors"
        if digest(mel_path) != mel_rows[take_id]["mel_sha256"] or digest(latent) != row["latent_sha256"]:
            raise ValueError("Changed native frames or mel input")
        frames = load_file(latent, device="cuda")["frames"]
        mel = np.load(mel_path, allow_pickle=False)
        full = residual_bins(mel, weights, 1.)
        for batch in mel_rows[take_id]["vocoder_batches"]:
            end = batch[0]["prefix_frames"]
            if not np.allclose(residual_bins(mel[:, :end], weights, 1.), full[:, :end], atol=1e-7, rtol=0):
                raise ValueError("Residual consumed future native mel frames")
        for label, strength in (("zero", 0.), ("half", .5), ("full", 1.)):
            torch.manual_seed(identity["seed"] + index)
            pcm, source = replay(engine, core, row, frames, mel, weights, strength)
            path = audio / f'{pair["id"]}-{label}.wav'
            _wav(path, pcm)
            checksum = digest(path)
            if len(pcm) != row["replay_samples"] * 2:
                raise ValueError("The acoustic residual changed the continuous PCM duration")
            if label == "zero":
                original = source
                if checksum != row["waveform_sha256"]:
                    raise ValueError("Zero strength did not match the original PCM byte for byte")
            elif source != original:
                raise ValueError("The acoustic residual changed the native pitch or excitation")
            results.append({
                "id": path.stem, "script": pair["id"], "arm": label, "text": pair["text"],
                "file": str(path.relative_to(args.out)), "waveform_sha256": checksum,
                "samples": len(pcm) // 2, "pitch_sha256": source[0], "excitation_sha256": source[1],
            })
            print(f"{len(results)}/{3 * len(cases)} {path.stem} verified", flush=True)
    write_json(args.out / "summary.json", {
        "scope": "Held-out native Talker replay with fixed frames and original HiFT pitch and excitation",
        "weights_sha256": args.weights_sha256, "pins_sha256": args.pins_sha256,
        "source_sha256": digest(Path(__file__)), "rows": results,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("audit", "model", "out", "root", "upstream"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("gpu", "pins-sha256", "weights-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--memory-mib", type=int, required=True)
    run(parser.parse_args())
