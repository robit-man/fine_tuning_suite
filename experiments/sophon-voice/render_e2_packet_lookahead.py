"""Replay E2 with bounded right context and the original committed packet clock."""

from argparse import ArgumentParser
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
from safetensors.torch import load_file, save_file
import torch

from audit_opening_breath import digest, read_pinned, write_json
from capture_native_word_mels import load_audited_engine
from capture_strength_mels import replay_observed_mel
from training_suite.training.sophon_voice.latent_targets import _wav


def lookahead_mel(kvc, stream, features, lookahead):
    """Commit only the original packet's frames, history and rotary positions."""
    width = stream.ch
    total = features.shape[-1]
    if total + width + lookahead >= stream.noise.shape[-1] - stream.P:
        raise ValueError("This replay needs an unwrapped, shared noise sequence")
    parts = []
    for start in range(0, total, width):
        stop = min(start + width, total)
        count = stop - start
        current = kvc.start(stream, features[..., start:min(stop + lookahead, total)])
        for step in range(stream.nt):
            signal, mu, cond, spk, history, frames = kvc.inputs(stream, current, step)
            velocity, keys = kvc.est_new(
                stream.est, signal, mu, cond, spk, stream.ts[step:step + 1], current["L"], history, frames,
            )
            dt = stream.ts[step + 1] - stream.ts[step]
            current["x"] = current["x"] + dt * kvc.comb(stream, velocity)
            current["states"].append(current["x"])
            current["states"].kv.append(keys[:, :, :, :count].contiguous())
        current["states"][:] = [signal[..., :count].contiguous() for signal in current["states"]]
        current["mu"] = current["mu"][..., :count].contiguous()
        current["x"] = current["states"][-1]
        parts.append(kvc.finish(stream, current))
    return torch.cat(parts, dim=-1)


def hift_pcm(engine, hift, mel, schedule):
    """Use the unchanged HiFT overlap and finalization schedule."""
    render = SimpleNamespace(mel_cum=None, off=0)
    parts = []
    for batch in schedule:
        prefix = batch[0]["prefix_frames"]
        if any(window["prefix_frames"] != prefix for window in batch):
            raise ValueError("Original vocoder batch has inconsistent mel prefixes")
        render.mel_cum = mel[..., :prefix]
        requests = [(render, row["start_frame"], row["final"]) for row in batch]
        waves = engine.EN._hift_batch(hift, requests)
        for wave, (_, offset, _) in zip(waves, requests, strict=True):
            samples = np.clip(engine.Render.after_wav(render, wave, offset), -1, 1)
            parts.append((samples * 32767).astype("<i2").tobytes())
    return b"".join(parts)


def projected_features(engine, core, waveform, row):
    frames = load_file(waveform.with_suffix(".safetensors"), device=engine.dev)["frames"]
    frontend = engine.Render(core, row["language"])
    for plan in row["native_adapter_plans"]:
        start, stop, _, _ = plan
        projected = engine.ad_batch(core, [frames[None, start:stop].float()])[0]
        frontend.ad_apply(projected, plan)
    if frontend.v2.ch != 16:
        raise ValueError("Replay requires the original 16-frame E2 packet clock")
    return frontend.pend


def low_band_residual(stock, candidate, bands):
    """Restrict the decoder change to the low mel bands where the pulse was measured."""
    if not 1 < bands < stock.shape[-2] or stock.shape != candidate.shape:
        raise ValueError("The residual needs matching features and a bounded frequency span")
    cutoff = bands // 2
    index = torch.arange(bands, device=stock.device, dtype=stock.dtype)
    phase = ((index - cutoff).clamp_min(0) / (bands - cutoff)).reshape(1, -1, 1)
    weight = .5 + .5 * torch.cos(torch.pi * phase)
    low = torch.lerp(stock[..., :bands, :], candidate[..., :bands, :], weight)
    return torch.cat((low, stock[..., bands:, :]), dim=-2)


@torch.inference_mode()
def collect_targets(args, rows, engine, core, panel):
    """Keep paired original and preview E2 features only for the development split."""
    import e2v2_kvc as kvc

    if len(args.lookahead) != 1 or args.split != "fit":
        raise ValueError("Collect development targets at one registered right-context setting")
    right_context = args.lookahead[0]
    entries = []
    for index, row in enumerate(rows, 1):
        name = row["id"]
        item = panel[name]
        if row["tagged_text"] != item["tagged"] or Path(name).name != name:
            raise ValueError("The captured script or ID changed")
        original = args.capture / f"{name}.wav"
        schedule = []
        stock = replay_observed_mel(engine, core, row, original, vocoder_batches=schedule)
        features = projected_features(engine, core, original, row)
        acoustic = engine.Render(core, row["language"]).v2
        preview = lookahead_mel(kvc, acoustic, features, right_context)[0]
        if tuple(preview.shape) != stock.shape or not preview.isfinite().all():
            raise ValueError("The paired acoustic targets must remain on the original E2 clock")
        path = args.out / f"{name}.safetensors"
        save_file({"stock": torch.from_numpy(stock), "preview": preview.float().cpu().contiguous()}, path)
        entries.append({
            "id": name, "file": path.name, "sha256": digest(path), "frames": stock.shape[-1],
            "waveform_sha256": row["waveform_sha256"], "schedule": schedule,
        })
        print(f"complete {index}/{len(rows)}", flush=True)
    write_json(args.out / "summary.json", {
        "scope": "Exact native mel observations paired with right-context targets on development speech",
        "split": args.split, "panel_sha256": args.panel_sha256, "capture_sha256": args.capture_sha256,
        "source_sha256": args.source_sha256, "right_context_frames": right_context, "rows": entries,
    })


@torch.inference_mode()
def run(args):
    capture = read_pinned(args.capture / "summary.json", args.capture_sha256)
    source = read_pinned(args.capture / "source.json", args.source_sha256)
    frozen = read_pinned(args.panel, args.panel_sha256)
    panel = {item["id"]: item for item in frozen if item["split"] == args.split}
    rows = capture["rows"]
    if (source["panel_sha256"] != args.panel_sha256
            or set(panel) != {row["id"] for row in rows}
            or not len(panel) == capture["completed"] == capture["planned"] == capture["replay_exact"] == len(rows)):
        raise ValueError("Use one complete, byte-exact split of the pinned Talker capture")
    if args.split == "held":
        decision = read_pinned(args.selection, args.selection_sha256)
        if (not decision["eligible"] or decision["lookahead"] not in args.lookahead
                or decision["panel_sha256"] != args.panel_sha256
                or decision["mel_residual_bands"] != args.mel_residual_bands):
            raise ValueError("Held replay requires an eligible, pinned fitting decision")
        sizes = (0, decision["lookahead"])
    else:
        sizes = (0, *args.lookahead)
    engine, core = load_audited_engine(args, source)
    import e2v2_kvc as kvc

    args.out.mkdir(mode=0o700)
    write_json(args.out / "ready.json", {"gpu": args.gpu, "memory_mib": args.memory_mib})
    if args.targets_only:
        return collect_targets(args, rows, engine, core, panel)
    audio = args.out / "audio"
    audio.mkdir()
    results = []
    for index, row in enumerate(rows, 1):
        name = row["id"]
        item = panel[name]
        if row["tagged_text"] != item["tagged"] or Path(name).name != name:
            raise ValueError("The original captured script or ID changed")
        original = args.capture / f"{name}.wav"
        original_path = audio / f"{name}-stock.wav"
        schedule = []
        stock = replay_observed_mel(engine, core, row, original, vocoder_batches=schedule)
        shutil.copyfile(original, original_path)
        stock_mel = torch.from_numpy(stock).unsqueeze(0).to(engine.dev)
        pcm = hift_pcm(engine, core.hift, stock_mel, schedule)
        _wav(audio / f"{name}-zero.wav", pcm)
        if digest(audio / f"{name}-zero.wav") != row["waveform_sha256"]:
            raise ValueError(f"The original E2 and HiFT zero control changed for {name}")
        features = projected_features(engine, core, original, row)
        if features.shape != stock_mel.shape:
            raise ValueError("Replay requires the original E2 mel clock")
        for size in sizes:
            stream = engine.Render(core, row["language"]).v2
            candidate = lookahead_mel(kvc, stream, features, size)
            if candidate.shape != stock_mel.shape or not candidate.isfinite().all():
                raise ValueError("E2 context correction must preserve finite, clock-aligned features")
            if args.mel_residual_bands:
                candidate = low_band_residual(stock_mel, candidate, args.mel_residual_bands)
            output = hift_pcm(engine, core.hift, candidate, schedule)
            if len(output) != len(pcm):
                raise ValueError(f"Original continuous PCM duration changed for {name}")
            _wav(audio / f"{name}-context-{size}.wav", output)
        for arm in ("stock", "zero", *(f"context-{size}" for size in sizes)):
            path = audio / f"{name}-{arm}.wav"
            results.append({"id": path.stem, "script": name, "cue": item["cue"], "arm": arm,
                            "text": item["text"], "file": str(path.relative_to(args.out)),
                            "waveform_sha256": digest(path), "samples": row["replay_samples"]})
        print(f"complete {index}/{len(rows)}", flush=True)

    write_json(args.out / "summary.json", {
        "scope": "E2 with right context and the recorded HiFT clock in native Talker replay",
        "split": args.split, "panel_sha256": args.panel_sha256, "source_sha256": args.source_sha256,
        "capture_sha256": args.capture_sha256, "right_context_frames": sizes,
        "mel_residual_bands": args.mel_residual_bands, "rows": results,
    })


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    for name in ("capture", "panel", "model", "audit", "upstream", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("gpu", "panel-sha256", "capture-sha256", "source-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--split", choices=("fit", "held"), default="fit")
    parser.add_argument("--lookahead", type=int, choices=(4, 8), nargs="+", default=[4, 8])
    parser.add_argument("--mel-residual-bands", type=int, default=0)
    parser.add_argument("--targets-only", action="store_true")
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--selection-sha256")
    parser.add_argument("--memory-mib", required=True, type=int)
    run(parser.parse_args())
